#include <cuda_runtime.h>
#include <getopt.h>
#include <omp.h>
#include <zlib.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

static void say(const char* format, ...) {
	va_list arguments;

	va_start(arguments, format);
	fputs("conifer: ", stderr);
	vfprintf(stderr, format, arguments);
	fputc('\n', stderr);
	va_end(arguments);
}

[[noreturn]] static void die(const char* format, ...) {
	va_list arguments;

	va_start(arguments, format);
	fputs("conifer: ", stderr);
	vfprintf(stderr, format, arguments);
	fputc('\n', stderr);
	va_end(arguments);
	exit(1);
}

static void cuda(cudaError_t error) {
	if (error != cudaSuccess)
		die("CUDA: %s", cudaGetErrorString(error));
}

static double now() {
	auto t = std::chrono::steady_clock::now().time_since_epoch();

	return std::chrono::duration<double>(t).count();
}

struct Treeplex {
	std::vector<int> parent;
	std::vector<int> infoset;
};

struct Matrix {
	std::vector<int64_t> start;
	std::vector<int> index;
	std::vector<double> value;
	std::vector<double> table;
	int shift = 24;
};

struct Game {
	Treeplex treeplex[2];
	Matrix A;
};

static uint64_t little(const unsigned char* bytes, int k) {
	uint64_t x = 0;

	while (k--)
		x = x << 8 | bytes[k];

	return x;
}

struct Zip {
	struct Member {
		uint64_t offset;
		uint64_t size;
		int method;
	};

	std::string path;
	std::map<std::string, Member> members;

	explicit Zip(const char* path) : path(path) {
		FILE* file = fopen(path, "rb");

		if (!file)
			die("cannot open %s", path);

		auto read = [&](void* out, size_t n) {
			if (fread(out, 1, n, file) != n)
				die("cannot read %s", path);
		};

		fseeko(file, 0, SEEK_END);

		uint64_t end = ftello(file);
		uint64_t k = std::min<uint64_t>(end, 65557);
		std::vector<unsigned char> tail(k);

		fseeko(file, end - k, SEEK_SET);
		read(tail.data(), k);

		int64_t e = k - 22;

		while (e >= 0 && little(&tail[e], 4) != 0x06054b50)
			--e;

		if (e < 0)
			die("%s: not a zip file", path);

		uint64_t count = little(&tail[e + 10], 2);
		uint64_t directory = little(&tail[e + 16], 4);

		if (e >= 20 && little(&tail[e - 20], 4) == 0x07064b50) {
			unsigned char z[56];

			fseeko(file, little(&tail[e - 12], 8), SEEK_SET);
			read(z, 56);

			if (little(z, 4) != 0x06064b50)
				die("%s: bad zip64 record", path);

			count = little(z + 32, 8);
			directory = little(z + 48, 8);
		}

		fseeko(file, directory, SEEK_SET);

		for (uint64_t i = 0; i < count; ++i) {
			unsigned char h[46];

			read(h, 46);

			if (little(h, 4) != 0x02014b50)
				die("%s: bad central directory", path);

			std::string name(little(h + 28, 2), 0);
			std::vector<unsigned char> extra(little(h + 30, 2));
			std::vector<unsigned char> comment(little(h + 32, 2));
			uint64_t size = little(h + 20, 4);
			uint64_t offset = little(h + 42, 4);
			size_t p = 0;

			read(name.data(), name.size());
			read(extra.data(), extra.size());
			read(comment.data(), comment.size());

			while (p + 4 <= extra.size()) {
				int id = little(&extra[p], 2);
				const unsigned char* q = extra.data() + p + 4;

				p += 4 + little(&extra[p + 2], 2);

				if (id != 1)
					continue;

				if (little(h + 24, 4) == 0xffffffff)
					q += 8;

				if (size == 0xffffffff) {
					size = little(q, 8);
					q += 8;
				}

				if (offset == 0xffffffff)
					offset = little(q, 8);
			}

			members[name] = {offset, size, (int)little(h + 10, 2)};
		}

		for (auto& [name, member] : members) {
			unsigned char h[30];

			fseeko(file, member.offset, SEEK_SET);
			read(h, 30);

			if (little(h, 4) != 0x04034b50)
				die("%s: bad local header", path);

			int name_size = little(h + 26, 2);
			int extra_size = little(h + 28, 2);

			member.offset += 30 + name_size + extra_size;

			if (member.method != 0 && member.method != 8)
				die("%s: unsupported compression", path);
		}

		fclose(file);
	}
};

struct Npy {
	FILE* file;
	Zip::Member member;
	z_stream z{};
	std::vector<unsigned char> buffer = std::vector<unsigned char>(1 << 22);
	uint64_t left;
	char kind;
	int size;
	int64_t count = 1;

	Npy(const Zip& zip, const std::string& name) {
		auto it = zip.members.find(name);

		if (it == zip.members.end())
			die("%s: no %s", zip.path.c_str(), name.c_str());

		file = fopen(zip.path.c_str(), "rb");
		member = it->second;
		left = member.size;
		fseeko(file, member.offset, SEEK_SET);

		if (member.method == 8 && inflateInit2(&z, -MAX_WBITS) != Z_OK)
			die("zlib failure");

		unsigned char magic[10];

		read(magic, 10);

		if (memcmp(magic, "\x93NUMPY", 6))
			die("%s: not npy", name.c_str());

		uint64_t length = little(magic + 8, 2);

		if (magic[6] > 1) {
			unsigned char more[2];

			read(more, 2);
			length |= little(more, 2) << 16;
		}

		std::string header(length, 0);

		read(header.data(), length);

		size_t d = header.find(':', header.find("descr"));

		d = header.find('\'', d) + 1;

		if (header[d] == '>')
			die("%s: big-endian data", name.c_str());

		kind = header[d + 1];
		size = atoi(&header[d + 2]);

		size_t s = header.find('(', header.find("shape")) + 1;
		std::string shape = header.substr(s, header.find(')', s) - s);

		for (const char* p = shape.c_str(); *p;) {
			char* end;
			long long k = strtoll(p, &end, 10);

			if (end == p)
				break;

			count *= k;
			p = end + strspn(end, ", ");
		}
	}

	~Npy() {
		if (member.method == 8)
			inflateEnd(&z);

		fclose(file);
	}

	void read(void* out, size_t n) {
		if (member.method == 0) {
			if (n > left || fread(out, 1, n, file) != n)
				die("truncated npz member");

			left -= n;

			return;
		}

		for (auto* p = (unsigned char*)out; n;) {
			size_t k = std::min<size_t>(n, 1 << 30);

			z.next_out = p;
			z.avail_out = k;

			while (z.avail_out) {
				if (!z.avail_in)
					refill();

				int r = inflate(&z, Z_NO_FLUSH);

				if (r == Z_STREAM_END && z.avail_out)
					die("truncated npz member");

				if (r != Z_OK && r != Z_STREAM_END)
					die("corrupt npz member");
			}

			p += k;
			n -= k;
		}
	}

	void refill() {
		size_t m = std::min<uint64_t>(left, buffer.size());

		if (fread(buffer.data(), 1, m, file) != m)
			die("truncated npz member");

		left -= m;
		z.next_in = buffer.data();
		z.avail_in = m;
	}

	template<typename S, typename T>
	void convert(T* out, int64_t n) {
		std::vector<S> in(std::min<int64_t>(n, 1 << 20));

		for (int64_t i = 0; i < n; i += in.size()) {
			int64_t k = std::min<int64_t>(n - i, in.size());

			read(in.data(), k * sizeof(S));
			std::copy(in.begin(), in.begin() + k, out + i);
		}
	}

	template<typename T>
	void get(T* out, int64_t n) {
		char want = std::is_floating_point_v<T> ? 'f' : 'i';

		if (kind == want && size == sizeof(T))
			return read(out, n * sizeof(T));

		switch (kind * 16 + size) {
		case 'i' * 16 + 1:
			return convert<int8_t>(out, n);
		case 'i' * 16 + 2:
			return convert<int16_t>(out, n);
		case 'i' * 16 + 4:
			return convert<int32_t>(out, n);
		case 'i' * 16 + 8:
			return convert<int64_t>(out, n);
		case 'u' * 16 + 1:
			return convert<uint8_t>(out, n);
		case 'u' * 16 + 2:
			return convert<uint16_t>(out, n);
		case 'u' * 16 + 4:
			return convert<uint32_t>(out, n);
		case 'f' * 16 + 4:
			return convert<float>(out, n);
		case 'f' * 16 + 8:
			return convert<double>(out, n);
		default:
			die("unsupported dtype %c%d", kind, size);
		}
	}

	template<typename T>
	std::vector<T> all() {
		std::vector<T> out(count);

		get(out.data(), count);

		return out;
	}
};

static void tidy(Matrix& m) {
	int64_t rows = m.start.size() - 1;
	std::vector<int64_t> length(rows);

#pragma omp parallel
	{
		std::vector<std::pair<int, double>> row;

#pragma omp for schedule(dynamic, 1024)
		for (int64_t r = 0; r < rows; ++r) {
			int64_t b = m.start[r];
			int64_t e = m.start[r + 1];
			bool sorted = true;
			size_t n = 0;

			row.clear();

			for (int64_t k = b; k < e; ++k) {
				row.emplace_back(m.index[k], m.value[k]);

				if (k > b && m.index[k - 1] >= m.index[k])
					sorted = false;
			}

			if (!sorted)
				std::stable_sort(
					row.begin(),
					row.end(),
					[](auto& x, auto& y) {
						return x.first < y.first;
					}
				);

			for (auto& x : row) {
				if (n && row[n - 1].first == x.first) {
					row[n - 1].second += x.second;
					continue;
				}

				if (n && row[n - 1].second == 0)
					--n;

				row[n++] = x;
			}

			if (n && row[n - 1].second == 0)
				--n;

			length[r] = n;

			if (sorted && n == row.size())
				continue;

			for (size_t i = 0; i < n; ++i) {
				m.index[b + i] = row[i].first;
				m.value[b + i] = row[i].second;
			}
		}
	}

	int64_t n = 0;
	auto index = m.index.begin();
	auto value = m.value.begin();

	for (int64_t r = 0; r < rows; ++r) {
		int64_t b = m.start[r];

		if (n != b) {
			std::copy_n(index + b, length[r], index + n);
			std::copy_n(value + b, length[r], value + n);
		}

		m.start[r] = n;
		n += length[r];
	}

	m.start[rows] = n;
	m.index.resize(n);
	m.index.shrink_to_fit();
	m.value.resize(n);
	m.value.shrink_to_fit();
}

static void encode(Matrix& m, int64_t columns) {
	std::vector<double>& table = m.table;
	int64_t n = m.value.size();
	int shift = 24;
	bool ok = true;

	while (columns > (int64_t)1 << shift)
		++shift;

	size_t cap = (size_t)1 << (32 - shift);

#pragma omp parallel reduction(&& : ok)
	{
		std::vector<double> seen;

#pragma omp for
		for (int64_t e = 0; e < n; ++e) {
			if (!ok)
				continue;

			double v = m.value[e];
			auto i = std::lower_bound(seen.begin(), seen.end(), v);

			if (i == seen.end() || *i != v) {
				ok = seen.size() < cap && !std::isnan(v);
				seen.insert(i, v);
			}
		}

#pragma omp critical
		table.insert(table.end(), seen.begin(), seen.end());
	}

	std::sort(table.begin(), table.end());
	table.erase(std::unique(table.begin(), table.end()), table.end());

	if (!ok || table.size() > cap || !n) {
		table.clear();

		return;
	}

	m.shift = shift;

#pragma omp parallel for
	for (int64_t e = 0; e < n; ++e) {
		double v = m.value[e];
		auto i = std::lower_bound(table.begin(), table.end(), v);
		unsigned code = i - table.begin();

		m.index[e] |= code << shift;
	}

	std::vector<double>().swap(m.value);
}

static Game load(const char* sfps_path, const char* us_path) {
	Game g;
	Zip sfps(sfps_path);

	auto array = [&](int i) {
		std::string name = "arr_" + std::to_string(i) + ".npy";

		return Npy(sfps, name).all<int>();
	};

	for (int p = 0; p < 2; ++p) {
		Treeplex& T = g.treeplex[p];

		T.parent = array(2 * p);
		T.infoset = array(2 * p + 1);

		int J = T.parent.size() - 1;
		int S = T.infoset.size() - 1;

		if (J < 0 || S < 0)
			die("player %d: no treeplex", p + 1);

		for (int j = 1; j <= J; ++j)
			if (T.parent[j] < 0 || T.parent[j] > S)
				die("player %d: bad treeplex", p + 1);

		for (int s = 1; s <= S; ++s)
			if (T.infoset[s] < 0 || T.infoset[s] > J)
				die("player %d: bad treeplex", p + 1);
	}

	Zip us(us_path);
	std::vector<int64_t> shape = Npy(us, "shape.npy").all<int64_t>();
	int64_t rows = g.treeplex[0].infoset.size();
	int64_t columns = g.treeplex[1].infoset.size();

	if (shape.size() != 2 || shape[0] != rows || shape[1] != columns)
		die("payoff matrix shape does not match the sequence counts");

	int64_t n = Npy(us, "row.npy").count;
	int64_t chunk = std::min<int64_t>(n, 1 << 22);
	int threads = std::max(omp_get_max_threads() - 3, 1);
	Matrix& A = g.A;
	bool bad = false;
	std::vector<int> row[2];
	std::vector<int> column[2];
	std::vector<double> value[2];
	std::vector<int64_t> next;
	std::thread allocate([&] {
		A.index.resize(n);
		A.value.resize(n);
	});

	for (int b = 0; b < 2; ++b) {
		row[b].resize(chunk);
		column[b].resize(chunk);
		value[b].resize(chunk);
	}

	A.start.assign(rows + 1, 0);

	for (int pass = 0; pass < 2; ++pass) {
		Npy rs(us, "row.npy");
		Npy cs(us, "col.npy");
		Npy vs(us, "data.npy");
		auto fetch = [&](int64_t e, int b) {
			int64_t k = std::min(chunk, n - e);

			if (k <= 0)
				return;

			if (!pass)
				return rs.get(row[b].data(), k);

			std::thread c([&] { cs.get(column[b].data(), k); });
			std::thread v([&] { vs.get(value[b].data(), k); });

			rs.get(row[b].data(), k);
			c.join();
			v.join();
		};

		if (cs.count != n || vs.count != n)
			die("inconsistent payoff matrix arrays");

		std::thread prefetch(fetch, 0, 0);

		if (pass) {
			for (int64_t r = 0; r < rows; ++r)
				A.start[r + 1] += A.start[r];

			next.assign(A.start.begin(), A.start.end() - 1);
			allocate.join();
		}

		for (int64_t e = 0, b = 0; e < n; e += chunk, b ^= 1) {
			int64_t k = std::min(chunk, n - e);
			const int* r = row[b].data();
			const int* c = column[b].data();
			const double* v = value[b].data();

			prefetch.join();
			prefetch = std::thread(fetch, e + chunk, !b);

			if (!pass) {
#pragma omp parallel for num_threads(threads) reduction(|| : bad)
				for (int64_t i = 0; i < k; ++i) {
					if (r[i] < 0 || r[i] >= rows) {
						bad = true;
						continue;
					}

#pragma omp atomic
					++A.start[r[i] + 1];
				}
			} else {
#pragma omp parallel num_threads(threads) reduction(|| : bad)
				{
					int t = omp_get_thread_num();
					int T = omp_get_num_threads();
					int64_t lo = rows * t / T;
					int64_t hi = rows * (t + 1) / T;

					for (int64_t i = 0; i < k; ++i) {
						if (r[i] < lo || r[i] >= hi)
							continue;

						int64_t p = next[r[i]]++;

						if (c[i] < 0 || c[i] >= columns)
							bad = true;

						A.index[p] = c[i];
						A.value[p] = v[i];
					}
				}
			}

			if (bad)
				die("payoff entry out of range");
		}

		prefetch.join();
	}

	return g;
}

struct Parameters {
	double prediction;
	double alpha[2];
	double beta[2];
	double gamma[2];
	double n = 0;
};

struct Clock {
	double t;
	double weights;
	double fraction;
	double positive;
	double negative;
};

struct Player {
	int n;
	int sequences;
	int infosets;
	const int* first;
	const int* child;
	const int* parent;
	const int* id;
	double* g;
	double* x;
	double* average;
	double* b;
	double* R;
	double* Q;
	double* V;
	double* M;
	double* W;
	Clock* clock;
};

struct Context {
	Player player[2];
	const int64_t* start;
	const int* index;
	const double* value;
	const double* table;
	int shift;
	int lanes;
	Parameters parameters;
};

enum { PRODUCT, UPDATE, STRATEGY, CLEAR, SEND, RECEIVE };

struct Step {
	int kind;
	int player;
	int lo = 0;
	int hi = 0;
	int mode = 0;
	int lanes = 0;
	int gpu = 0;
};

__device__ double discount(double t, double a) {
	return isinf(a) ? a > 0 : 1 / (1 + pow(t, -a));
}

__device__ double schedule(const double* p, double fraction) {
	return p[0] == p[1] ? p[0] : p[0] + (p[1] - p[0]) * fraction;
}

__device__ void advance(const Context& c, int p) {
	Clock& k = *c.player[p].clock;
	const Parameters& q = c.parameters;
	double t = k.t += 1;
	double f = q.n > 0 ? t / q.n : 0;

	k.weights = k.weights * pow((t - 1) / t, schedule(q.gamma, f)) + 1;
	k.fraction = 1 / k.weights;
	k.positive = discount(t, schedule(q.alpha, f));
	k.negative = discount(t, schedule(q.beta, f));
}

__device__ double value(const Context& c, int64_t e) {
	return c.table ? c.table[(unsigned)c.index[e] >> c.shift] : c.value[e];
}

__device__ int column(const Context& c, int64_t e) {
	return c.table ? c.index[e] & ((1u << c.shift) - 1) : c.index[e];
}

__device__ void product(const Context& c, const Step& s, int tid, int threads) {
	int p = s.player;
	const Player& P = c.player[p];
	const Player& O = c.player[!p];
	const double* in = s.mode == 1 ? O.average : O.x;
	int G = c.lanes;
	int l = tid % G;
	int per = 32 / G;
	int64_t warp = tid >> 5;
	int64_t warps = threads >> 5;

	for (int64_t r0 = s.lo + warp * per; r0 < s.hi; r0 += warps * per) {
		int64_t r = r0 + (tid & 31) / G;

		if (p) {
			double x = r < s.hi ? -in[r] : 0;

			if (x == 0)
				continue;

			int64_t end = c.start[r + 1];

			for (int64_t e = c.start[r] + l; e < end; e += G)
				atomicAdd(&P.g[column(c, e)], value(c, e) * x);

			continue;
		}

		double sum = 0;

		if (r < s.hi) {
			int64_t end = c.start[r + 1];

			for (int64_t e = c.start[r] + l; e < end; e += G)
				sum += value(c, e) * in[column(c, e)];
		}

		for (int o = G / 2; o; o /= 2)
			sum += __shfl_down_sync(~0u, sum, o, G);

		if (r < s.hi && l == 0)
			P.g[r] = sum;
	}

	if (tid == 0 && !s.mode && !s.lo)
		advance(c, p);
}

__device__ double reduce(double x, int G, bool maximum) {
	for (int o = G / 2; o; o /= 2) {
		double y = __shfl_xor_sync(~0u, x, o, G);

		x = maximum ? fmax(x, y) : x + y;
	}

	return x;
}

__device__ void update(const Context& c, const Step& s, int tid, int threads) {
	const Player& P = c.player[s.player];
	const Clock& k = *P.clock;
	double fraction = k.fraction;
	double positive = k.positive;
	double negative = k.negative;
	double lambda = c.parameters.prediction;
	int G = s.lanes;
	int l = tid % G;
	int per = 32 / G;
	int warp = tid >> 5;
	int warps = threads >> 5;
	bool best = s.mode;
	bool predict = lambda != 0 && !best;

	for (int j0 = s.lo + warp * per; j0 < s.hi; j0 += warps * per) {
		int j = j0 + (tid & 31) / G;
		int a0 = 0;
		int a1 = 0;
		double v = best ? -INFINITY : 0;
		double vm = 0;
		double sum = 0;

		if (j < s.hi) {
			a0 = P.first[j];
			a1 = P.first[j + 1];
		}

		for (int a = a0 + l; a < a1; a += G) {
			double u = P.g[P.id[a]];
			double m = u;

			for (int i = P.child[a]; i < P.child[a + 1]; ++i) {
				u += P.V[i];

				if (predict)
					m += P.W[i];
			}

			P.Q[a] = u;
			v = best ? fmax(v, u) : v + P.b[a] * u;

			if (predict) {
				P.M[a] = m;
				vm += P.b[a] * m;
			}
		}

		v = reduce(v, G, best);

		if (l == 0 && j < s.hi)
			P.V[j] = v;

		if (best)
			continue;

		if (predict)
			vm = reduce(vm, G, false);

		for (int a = a0 + l; a < a1; a += G) {
			int i = P.id[a];
			double u = P.Q[a];
			double m = predict ? P.M[a] : 0;
			double r = u - v;
			double d = m - vm;

			P.average[i] += fraction * (P.x[i] - P.average[i]);

			if (fabs(r) <= 0x1p-45 * fabs(u))
				r = 0;

			if (fabs(d) <= 0x1p-45 * fabs(m))
				d = 0;

			double z = P.R[a] + r;

			z *= z > 0 ? positive : negative;
			P.R[a] = z;
			z = fmax(z + lambda * d, 0.0);
			sum += z;
			P.Q[a] = z;
		}

		sum = reduce(sum, G, false);
		vm = 0;

		for (int a = a0 + l; a < a1; a += G) {
			P.b[a] = sum > 0 ? P.Q[a] / sum : 1.0 / (a1 - a0);

			if (predict)
				vm += P.b[a] * P.M[a];
		}

		if (predict) {
			vm = reduce(vm, G, false);

			if (l == 0 && j < s.hi)
				P.W[j] = vm;
		}
	}
}

__device__ void strategy(const Context& c, int p, int tid, int threads) {
	const Player& P = c.player[p];

	for (int k = 1 + tid; k < P.sequences; k += threads) {
		double x = 1;

		for (int s = k; s; s = P.parent[s])
			x *= P.b[s];

		P.x[P.id[k]] = x;
	}
}

__device__ void execute(const Context& c, const Step& s, int tid, int threads) {
	const Player& P = c.player[s.player];

	switch (s.kind) {
	case PRODUCT:
		product(c, s, tid, threads);
		break;
	case UPDATE:
		update(c, s, tid, threads);
		break;
	case STRATEGY:
		strategy(c, s.player, tid, threads);
		break;
	case CLEAR:
		for (int i = tid; i < P.n; i += threads)
			P.g[i] = 0;
	}
}

__global__ void run_step(Context c, Step s) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;

	execute(c, s, tid, gridDim.x * blockDim.x);
}

__global__ void __launch_bounds__(1024) run_steps(
		Context c,
		const Step* steps,
		int count,
		int times
) {
	for (; times > 0; --times) {
		for (int i = 0; i < count; ++i) {
			execute(c, steps[i], threadIdx.x, blockDim.x);
			__syncthreads();
		}
	}
}

__global__ void restart_player(Player P, bool current) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int threads = gridDim.x * blockDim.x;

	if (tid == 0)
		*P.clock = {};

	for (int j = tid; j < P.infosets; j += threads) {
		int a0 = P.first[j];
		int a1 = P.first[j + 1];
		double reach = P.average[P.id[P.parent[a0]]];
		double positive = 0;

		for (int a = a0; a < a1; ++a)
			positive += fmax(P.R[a], 0.0);

		for (int a = a0; a < a1; ++a) {
			double b = P.b[a];

			if (!current && reach > 0)
				b = P.average[P.id[a]] / reach;

			P.R[a] = positive * b;
			P.b[a] = b;
		}
	}
}

__global__ void add(double* g, const double* h, int n) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int threads = gridDim.x * blockDim.x;

	for (int i = tid; i < n; i += threads)
		g[i] += h[i];
}

struct Layout {
	std::vector<int> first;
	std::vector<int> id;
	std::vector<int> child;
	std::vector<int> parent;
	std::vector<int> depth;
	std::vector<double> b;
};

static void group(
		const std::vector<int>& key,
		int n,
		std::vector<int>& at,
		std::vector<int>& item
) {
	at.assign(n + 1, 0);
	item.resize(key.size());

	for (size_t i = 1; i < key.size(); ++i)
		++at[key[i] + 1];

	for (int k = 0; k < n; ++k)
		at[k + 1] += at[k];

	std::vector<int> next(at.begin(), at.end() - 1);

	for (size_t i = 1; i < key.size(); ++i)
		item[next[key[i]]++] = i;
}

static Layout layout(const Treeplex& T, int p) {
	int J = T.parent.size() - 1;
	int S = T.infoset.size() - 1;
	std::vector<int> action_at;
	std::vector<int> action;
	std::vector<int> child_at;
	std::vector<int> child;

	group(T.infoset, J + 1, action_at, action);
	group(T.parent, S + 1, child_at, child);

	Layout L;
	std::vector<int> order;
	std::vector<int> from;
	auto expand = [&](int s, int k) {
		for (int e = child_at[s]; e < child_at[s + 1]; ++e) {
			order.push_back(child[e]);
			from.push_back(k);
		}

		L.child.push_back(order.size());
	};

	L.id = {0};
	L.parent = {0};
	L.b = {1};
	L.child = {0};
	expand(0, 0);
	L.depth = {0, (int)order.size()};

	for (size_t o = 0; o < order.size(); ++o) {
		int j = order[o];
		int actions = action_at[j + 1] - action_at[j];

		if (o == (size_t)L.depth.back())
			L.depth.push_back(order.size());

		if (!actions)
			die("player %d: infoset %d has no actions", p + 1, j);

		L.first.push_back(L.id.size());

		for (int e = action_at[j]; e < action_at[j + 1]; ++e) {
			int k = L.id.size();

			L.id.push_back(action[e]);
			L.parent.push_back(from[o]);
			L.b.push_back(1.0 / actions);
			expand(action[e], k);
		}
	}

	L.first.push_back(L.id.size());

	if (order.empty())
		L.depth = {0};

	if ((int)order.size() != J)
		die("player %d: unreachable infosets", p + 1);

	return L;
}

template<typename T>
static T* upload(const T* h, size_t n) {
	T* d;

	cuda(cudaMalloc(&d, std::max<size_t>(n, 1) * sizeof(T)));
	cuda(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice));

	return d;
}

template<typename T>
static T* upload(const std::vector<T>& h) {
	return upload(h.data(), h.size());
}

template<typename T>
static T* zeros(size_t n) {
	T* d;

	cuda(cudaMalloc(&d, std::max<size_t>(n, 1) * sizeof(T)));
	cuda(cudaMemset(d, 0, std::max<size_t>(n, 1) * sizeof(T)));

	return d;
}

static void copy(double* to, const double* from, size_t n, cudaStream_t s) {
	size_t bytes = n * sizeof(double);

	cuda(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDefault, s));
}

static int blocks(int64_t work) {
	return std::clamp<int64_t>((work + 255) / 256, 1, 1 << 16);
}

static size_t room() {
	size_t free;
	size_t total;

	cuda(cudaMemGetInfo(&free, &total));

	return free > (1 << 29) ? free - (1 << 29) : 0;
}

struct Solver {
	struct Program {
		std::vector<Step> steps;
		Step* device = nullptr;
		cudaGraphExec_t graph = nullptr;
	};

	struct Gpu {
		Context c;
		cudaStream_t stream;
		cudaEvent_t event;
	};

	Context c{};
	Program iterate;
	Program best_average;
	Program best_current;
	Program reset;
	double* best[2] = {};
	std::vector<int> depth[2];
	std::vector<int> lanes[2];
	Matrix A;
	int64_t nonzeros;
	cudaStream_t stream;
	bool small;
	std::vector<Gpu> gpus;
	std::vector<int> cut;
	double* part = nullptr;

	Solver(
			Game& game,
			const Parameters& parameters,
			bool alternate,
			int K
	) {
		c.parameters = parameters;
		A = std::move(game.A);
		tidy(A);
		encode(A, game.treeplex[1].infoset.size());
		nonzeros = A.index.size();

		for (int p = 0; p < 2; ++p)
			setup(p, game.treeplex[p]);

		cuda(cudaStreamCreate(&stream));

		if (A.table.size())
			say(
				"%zu distinct payoffs, stored as %d-bit codes",
				A.table.size(),
				32 - A.shift
			);

		int64_t per_row = nonzeros / std::max(c.player[0].n, 1);

		c.lanes = 1;

		while (c.lanes < 32 && c.lanes * 2 < per_row)
			c.lanes *= 2;

		split(K);

		for (int d = 0; d < (int)gpus.size(); ++d)
			place(d);

		cuda(cudaSetDevice(0));
		c = gpus[0].c;
		std::vector<int>().swap(A.index);
		std::vector<double>().swap(A.value);

		if (gpus.size() > 1)
			part = zeros<double>(c.player[1].n);

		int64_t size = nonzeros + c.player[0].n + c.player[1].n;

		small = gpus.size() == 1 && size < 4096;

		for (int p = 0; p < 2; ++p) {
			products(best_average.steps, p, 1);
			updates(best_average.steps, p, 1);
			products(best_current.steps, p, 2);
			updates(best_current.steps, p, 1);

			if (alternate) {
				products(iterate.steps, p, 0);
				updates(iterate.steps, p, 0);
				iterate.steps.push_back({STRATEGY, p});
			}
		}

		if (!alternate) {
			products(iterate.steps, 0, 0);
			products(iterate.steps, 1, 0);
			updates(iterate.steps, 0, 0);
			updates(iterate.steps, 1, 0);
			iterate.steps.push_back({STRATEGY, 0});
			iterate.steps.push_back({STRATEGY, 1});
		}

		reset.steps = {{STRATEGY, 0}, {STRATEGY, 1}};
		run(reset, 1);
	}

	void setup(int p, const Treeplex& T) {
		Layout L = layout(T, p);
		Player& P = c.player[p];
		std::vector<double> x(T.infoset.size());

		x[0] = 1;
		P.n = x.size();
		P.sequences = L.id.size();
		P.infosets = L.first.size() - 1;
		P.first = upload(L.first);
		P.id = upload(L.id);
		P.child = upload(L.child);
		P.parent = upload(L.parent);
		P.g = zeros<double>(P.n);
		P.x = upload(x);
		P.average = upload(x);
		P.b = upload(L.b);
		P.R = zeros<double>(P.sequences);
		P.Q = zeros<double>(P.sequences);
		P.V = zeros<double>(P.infosets);
		P.clock = zeros<Clock>(1);

		if (c.parameters.prediction) {
			P.M = zeros<double>(P.sequences);
			P.W = zeros<double>(P.infosets);
		}

		depth[p] = L.depth;

		for (size_t d = 0; d + 1 < L.depth.size(); ++d) {
			int j0 = L.depth[d];
			int j1 = L.depth[d + 1];
			int actions = L.first[j1] - L.first[j0];
			int G = 1;

			while (G < 32 && G * (j1 - j0) < actions)
				G *= 2;

			lanes[p].push_back(G);
		}
	}

	size_t bytes(int lo, int hi) {
		int size = A.table.empty() ? 12 : 4;

		return A.start.size() * 8 + (A.start[hi] - A.start[lo]) * size;
	}

	void split(int K) {
		int rows = c.player[0].n;
		int count;

		cuda(cudaGetDeviceCount(&count));

		if (!K)
			K = bytes(0, rows) <= room() ? 1 : count;

		if (K > count)
			die("%d GPUs asked for, %d visible", K, count);

		cut = {0};

		for (int d = 1; d < K; ++d) {
			int r = cut.back();

			while (r < rows && A.start[r] < nonzeros * d / K)
				++r;

			cut.push_back(std::max(r, 1));
		}

		cut.push_back(rows);
		gpus.resize(K);
	}

	void place(int d) {
		Gpu& D = gpus[d];
		int K = gpus.size();
		int64_t e0 = A.start[cut[d]];
		int64_t n = A.start[cut[d + 1]] - e0;
		size_t need = bytes(cut[d], cut[d + 1]);
		std::vector<int64_t> start(A.start);

		cuda(cudaSetDevice(d));
		D.c = c;
		D.stream = stream;

		if (d) {
			int ok;

			cuda(cudaStreamCreate(&D.stream));

			for (Player& P : D.c.player) {
				P.g = zeros<double>(P.n);
				P.x = zeros<double>(P.n);
				P.average = zeros<double>(P.n);
			}

			cuda(cudaDeviceCanAccessPeer(&ok, d, 0));

			if (ok)
				cuda(cudaDeviceEnablePeerAccess(0, 0));

			cuda(cudaSetDevice(0));
			cuda(cudaDeviceCanAccessPeer(&ok, 0, d));

			if (ok)
				cuda(cudaDeviceEnablePeerAccess(d, 0));

			cuda(cudaSetDevice(d));
		}

		cuda(cudaEventCreate(&D.event));

		if (need > room())
			die("the payoff matrix does not fit in %d GPU(s)", K);

		for (int64_t& e : start)
			e -= e0;

		D.c.start = upload(start);
		D.c.index = upload(A.index.data() + e0, n);

		if (A.table.empty()) {
			D.c.value = upload(A.value.data() + e0, n);
		} else {
			D.c.table = upload(A.table);
			D.c.shift = A.shift;
		}

		if (K > 1)
			say(
				"GPU %d: rows %d-%d, %ld nonzeros, %.1f GB",
				d,
				cut[d],
				cut[d + 1] - 1,
				(long)n,
				need / 1e9
			);
	}

	void updates(std::vector<Step>& steps, int p, int mode) {
		for (int d = depth[p].size() - 2; d >= 0; --d) {
			int lo = depth[p][d];
			int hi = depth[p][d + 1];

			steps.push_back({UPDATE, p, lo, hi, mode, lanes[p][d]});
		}
	}

	void products(std::vector<Step>& steps, int p, int mode) {
		int K = gpus.size();

		for (int d = 1; d < K; ++d)
			steps.push_back({SEND, p, 0, 0, mode, 0, d});

		for (int d = 0; d < K; ++d) {
			int lo = cut[d];
			int hi = cut[d + 1];

			if (p)
				steps.push_back({CLEAR, p, 0, 0, 0, 0, d});

			steps.push_back({PRODUCT, p, lo, hi, mode, 0, d});
		}

		for (int d = 1; d < K; ++d) {
			int lo = cut[d];
			int hi = cut[d + 1];

			steps.push_back({RECEIVE, p, lo, hi, mode, 0, d});
		}
	}

	void launch(const Step& s) {
		if (s.kind == SEND)
			return send(s);

		if (s.kind == RECEIVE)
			return receive(s);

		Gpu& D = gpus[s.gpu];
		int64_t work = c.player[s.player].sequences;

		if (s.kind == PRODUCT)
			work = (int64_t)(s.hi - s.lo) * c.lanes;
		else if (s.kind == UPDATE)
			work = (int64_t)(s.hi - s.lo) * s.lanes;

		cuda(cudaSetDevice(s.gpu));
		run_step<<<blocks(work), 256, 0, D.stream>>>(D.c, s);
		cuda(cudaSetDevice(0));
	}

	void send(const Step& s) {
		Gpu& D = gpus[s.gpu];
		const Player& from = c.player[!s.player];
		const Player& to = D.c.player[!s.player];

		cuda(cudaEventRecord(gpus[0].event, stream));
		cuda(cudaStreamWaitEvent(D.stream, gpus[0].event, 0));

		if (s.mode == 1)
			copy(to.average, from.average, from.n, D.stream);
		else
			copy(to.x, from.x, from.n, D.stream);
	}

	void receive(const Step& s) {
		Gpu& D = gpus[s.gpu];
		const Player& P = c.player[s.player];
		const double* g = D.c.player[s.player].g;

		cuda(cudaEventRecord(D.event, D.stream));
		cuda(cudaStreamWaitEvent(stream, D.event, 0));

		if (!s.player) {
			copy(P.g + s.lo, g + s.lo, s.hi - s.lo, stream);

			return;
		}

		copy(part, g, P.n, stream);
		add<<<blocks(P.n), 256, 0, stream>>>(P.g, part, P.n);
	}

	void capture(Program& program) {
		cudaGraph_t graph;
		auto mode = cudaStreamCaptureModeGlobal;

		cuda(cudaStreamBeginCapture(stream, mode));

		for (const Step& s : program.steps)
			launch(s);

		cuda(cudaStreamEndCapture(stream, &graph));
		cuda(cudaGraphInstantiate(&program.graph, graph, 0));
		cuda(cudaGraphDestroy(graph));
	}

	void run(Program& program, long times) {
		if (small) {
			if (!program.device)
				program.device = upload(program.steps);

			for (; times > 0; times -= 1024)
				run_steps<<<1, 1024, 0, stream>>>(
					c,
					program.device,
					program.steps.size(),
					std::min<long>(times, 1024)
				);
		} else {
			if (!program.graph)
				capture(program);

			for (long i = 0; i < times; ++i)
				cuda(cudaGraphLaunch(program.graph, stream));
		}

		cuda(cudaGetLastError());
	}

	std::vector<double> get(const double* d, size_t n) {
		std::vector<double> h(n);

		copy(h.data(), d, n, stream);
		cuda(cudaStreamSynchronize(stream));

		return h;
	}

	double exploitability(bool current = false) {
		double e = 0;

		run(current ? best_current : best_average, 1);

		for (int p = 0; p < 2; ++p) {
			int roots = depth[p].size() > 1 ? depth[p][1] : 0;

			e += get(c.player[p].g, 1)[0];

			for (double v : get(c.player[p].V, roots))
				e += v;
		}

		return e / 2;
	}

	void restart(bool current) {
		for (Player& P : c.player) {
			int b = blocks(P.infosets);

			restart_player<<<b, 256, 0, stream>>>(P, current);
		}

		run(reset, 1);
	}

	void save(bool current) {
		for (int p = 0; p < 2; ++p) {
			Player& P = c.player[p];

			if (!best[p])
				best[p] = zeros<double>(P.n);

			copy(best[p], current ? P.x : P.average, P.n, stream);
		}
	}

	void restore() {
		for (int p = 0; p < 2; ++p) {
			Player& P = c.player[p];

			copy(P.average, best[p], P.n, stream);
		}
	}
};

static const double I = INFINITY;

struct Algorithm {
	const char* name;
	Parameters parameters;
	bool alternate;
};

static const Algorithm algorithms[] = {
	{"cfr", {0, {I, I}, {I, I}, {0, 0}}, false},
	{"cfr+", {0, {I, I}, {-I, -I}, {1, 1}}, true},
	{"lcfr", {0, {1, 1}, {1, 1}, {1, 1}}, true},
	{"dcfr", {0, {1.5, 1.5}, {0, 0}, {2, 2}}, true},
	{"dcfr+", {0, {1.5, 1.5}, {-I, -I}, {4, 4}}, true},
	{"pcfr", {1, {I, I}, {I, I}, {0, 0}}, false},
	{"pcfr+", {1, {I, I}, {-I, -I}, {2, 2}}, true},
	{"pdcfr+", {1, {2.3, 2.3}, {-I, -I}, {5, 5}}, true},
	{"hs-dcfr", {0, {1, 4}, {-1, -3}, {30, 25}}, true},
	{"hs-pcfr+", {1, {I, I}, {-I, -I}, {30, 25}}, true},
	{"hpcfr+", {0.5, {I, I}, {-I, -I}, {2, 2}}, true},
};

static const char help[] =
	"usage: conifer [options] sfps us\n"
	"  -a, --algorithm NAME  cfr, cfr+, lcfr, dcfr, dcfr+, pcfr,\n"
	"                        pcfr+ (the default), pdcfr+, hs-dcfr,\n"
	"                        hs-pcfr+, hpcfr+\n"
	"  -t, --iterations N    iterations (default 1000; -1: until -e)\n"
	"  -e, --epsilon E       stop once the exploitability is at most E\n"
	"  -c, --check N         exploitability every N iterations\n"
	"                        (default 100 with -e or --restart)\n"
	"      --alpha A, --beta B, --gamma G, --prediction L\n"
	"                        the algorithm's parameters (X:Y goes from\n"
	"                        X to Y over the iterations)\n"
	"      --alternation, --no-alternation\n"
	"      --restart[=B]     whenever the exploitability has fallen\n"
	"                        B-fold (default 2), restart from the better\n"
	"                        of the average and current strategies;\n"
	"                        outputs the best strategies\n"
	"      --gpus N          split the payoff matrix over N GPUs\n"
	"                        (default: as many as needed)\n";

[[noreturn]] static void usage() {
	fputs(help, stderr);
	exit(2);
}

static std::string number(double x) {
	char b[32];

	snprintf(b, sizeof b, "%g", x);

	return b;
}

static std::string describe(const double* p) {
	if (p[0] == p[1])
		return number(p[0]);

	return number(p[0]) + ":" + number(p[1]);
}

static void parse(const char* s, double* p) {
	char* end;

	p[0] = p[1] = strtod(s, &end);

	if (*end == ':')
		p[1] = atof(end + 1);
}

static void print(std::string& out, char tag, const std::vector<double>& v) {
	char b[32];

	out += tag;

	for (double x : v) {
		out += ' ';
		out.append(b, std::to_chars(b, b + sizeof b, x).ptr);
	}

	out += '\n';
}

int main(int argc, char** argv) {
	static const option options[] = {
		{"algorithm", 1, 0, 'a'},
		{"iterations", 1, 0, 't'},
		{"epsilon", 1, 0, 'e'},
		{"check", 1, 0, 'c'},
		{"alpha", 1, 0, 1},
		{"beta", 1, 0, 2},
		{"gamma", 1, 0, 3},
		{"prediction", 1, 0, 4},
		{"alternation", 0, 0, 5},
		{"no-alternation", 0, 0, 6},
		{"restart", 2, 0, 7},
		{"gpus", 1, 0, 8},
		{"help", 0, 0, 'h'},
		{0, 0, 0, 0},
	};
	const char* name = "pcfr+";
	const char* alpha = nullptr;
	const char* beta = nullptr;
	const char* gamma = nullptr;
	const char* prediction = nullptr;
	long T = 1000;
	long check = 0;
	double epsilon = -INFINITY;
	double restart = 0;
	int alternation = -1;
	int K = 0;
	int o;

	while ((o = getopt_long(argc, argv, "a:t:e:c:h", options, 0)) != -1) {
		switch (o) {
		case 'a':
			name = optarg;
			break;
		case 't':
			T = atol(optarg);
			break;
		case 'e':
			epsilon = atof(optarg);
			break;
		case 'c':
			check = atol(optarg);
			break;
		case 1:
			alpha = optarg;
			break;
		case 2:
			beta = optarg;
			break;
		case 3:
			gamma = optarg;
			break;
		case 4:
			prediction = optarg;
			break;
		case 5:
		case 6:
			alternation = o == 5;
			break;
		case 7:
			restart = optarg ? atof(optarg) : 2;
			break;
		case 8:
			K = atoi(optarg);
			break;
		default:
			usage();
		}
	}

	if (argc - optind != 2 || T == 0 || T < -1 || K < 0)
		usage();

	if (restart && !(restart > 1))
		usage();

	const Algorithm* a = nullptr;

	for (const Algorithm& b : algorithms)
		if (!strcmp(b.name, name))
			a = &b;

	if (!a)
		die("unknown algorithm %s", name);

	Parameters parameters = a->parameters;
	bool alternate = a->alternate;

	if (alpha)
		parse(alpha, parameters.alpha);

	if (beta)
		parse(beta, parameters.beta);

	if (gamma)
		parse(gamma, parameters.gamma);

	if (prediction)
		parameters.prediction = atof(prediction);

	if (alternation >= 0)
		alternate = alternation;

	parameters.n = T;

	if (T < 0 && epsilon == -INFINITY)
		die("-t -1 needs -e");

	bool scheduled = parameters.alpha[0] != parameters.alpha[1]
		|| parameters.beta[0] != parameters.beta[1]
		|| parameters.gamma[0] != parameters.gamma[1];

	if (T < 0 && scheduled)
		die("parameters that change over the iterations need -t");

	if (T < 0)
		T = LONG_MAX;

	if ((epsilon > -INFINITY || restart) && !check)
		check = 100;

	double t0 = now();
	Game game = load(argv[optind], argv[optind + 1]);
	double t1 = now();
	Solver s(game, parameters, alternate, K);

	cuda(cudaDeviceSynchronize());

	double t2 = now();
	std::string how = "alpha " + describe(parameters.alpha)
		+ ", beta " + describe(parameters.beta)
		+ ", gamma " + describe(parameters.gamma);

	if (alternate)
		how += ", alternating";

	if (parameters.prediction)
		how += ", prediction " + number(parameters.prediction);

	if (restart)
		how += ", restart " + number(restart);

	say(
		"%d + %d sequences, %d + %d infosets, depth %zu + %zu, "
		"%ld nonzeros",
		s.c.player[0].sequences,
		s.c.player[1].sequences,
		s.c.player[0].infosets,
		s.c.player[1].infosets,
		s.depth[0].size() - 1,
		s.depth[1].size() - 1,
		(long)s.nonzeros
	);
	say(
		"%s (%s), %s mode; load %.2f s, setup %.2f s",
		name,
		how.c_str(),
		s.small ? "block" : "grid",
		t1 - t0,
		t2 - t1
	);

	long t = 0;
	long restarts = 0;
	double e;
	double best = INFINITY;
	double last = NAN;

	while (t < T) {
		long k = check ? std::min(T - t, check - t % check) : T - t;

		s.run(s.iterate, k);
		t += k;

		if (!check || (t % check && t != T))
			continue;

		e = s.exploitability();

		if (restart) {
			double current = s.exploitability(true);
			bool from_current = current < e;

			e = std::min(e, current);

			if (e < best) {
				best = e;
				s.save(from_current);
			}

			if (std::isnan(last)) {
				last = e;
			} else if (e <= last / restart) {
				s.restart(from_current);
				last = e;
				++restarts;
			}

			e = best;
		}

		say(
			"%ld iterations, exploitability %.6g, %.3f s",
			t,
			e,
			now() - t2
		);

		if (e <= epsilon)
			break;
	}

	cuda(cudaStreamSynchronize(s.stream));

	double t3 = now();

	if (restart && best < INFINITY) {
		s.restore();
		say("%ld restarts", restarts);
	}

	e = s.exploitability();

	int n0 = s.c.player[0].n;
	int n1 = s.c.player[1].n;
	std::vector<double> x = s.get(s.c.player[0].average, n0);
	std::vector<double> g = s.get(s.c.player[0].g, n0);
	std::vector<double> y = s.get(s.c.player[1].average, n1);
	double v = 0;

	for (int i = 0; i < n0; ++i)
		v += x[i] * g[i];

	say(
		"%ld iterations in %.3f s (%.3f ms each), exploitability %.6g",
		t,
		t3 - t2,
		1e3 * (t3 - t2) / std::max(t, 1L),
		e
	);

	std::string out;

	print(out, 'v', {v});
	print(out, 'e', {e});
	print(out, 's', x);
	print(out, 's', y);
	fwrite(out.data(), 1, out.size(), stdout);

	return 0;
}
