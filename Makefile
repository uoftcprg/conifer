NVCC = nvcc
NVCCFLAGS = -std=c++17 -O3 -arch=native -Xcompiler -fopenmp,-Wall,-Wextra
LDLIBS = -lgomp -lz
NAME = conifer

.PHONY: all
all: $(NAME)

$(NAME): $(NAME).cu
	$(NVCC) $(NVCCFLAGS) -o $@ $< $(LDLIBS)

.PHONY: clean
clean:
	$(RM) $(NAME)
