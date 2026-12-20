# Part B build. COMPLETE; add flags as you need them and say so in the report.
#
#   make                      sequential reference, generator, and every
#                             src/kmeans_acc*.c for GPU and multicore (NVHPC)
#   make TOOLCHAIN=gnu        build with gcc: OpenACC runs on the host only.
#                             Useful for development without a GPU; never
#                             for measurements.
#   make clean
#
# On Krylov (V100, compute capability 7.0) the compiler must use the system
# CUDA 12.2 toolkit: the CUDA 13 bundled with the HPC SDK does not support
# Volta. Set it up once per login (README, Section 14.1):
#   module load nvhpc-nompi/26.9
#   export NVHPC_CUDA_HOME=/usr/local/cuda-12.2
# The Makefile sets NVHPC_CUDA_HOME itself if it is unset and that directory
# exists. On another GPU, override the compute capability: make CC_GPU=cc86

TOOLCHAIN ?= nvhpc
CC_GPU    ?= cc70

ifeq ($(TOOLCHAIN),nvhpc)
  ifeq ($(origin NVHPC_CUDA_HOME),undefined)
    ifneq ($(wildcard /usr/local/cuda-12.2),)
      export NVHPC_CUDA_HOME = /usr/local/cuda-12.2
    endif
  endif
endif

ifeq ($(TOOLCHAIN),nvhpc)
  CC        = nvc
  CFLAGS    = -O3 -fast
  ACC_GPU   = -acc=gpu -gpu=$(CC_GPU) -Minfo=accel
  ACC_MC    = -acc=multicore -Minfo=accel
else ifeq ($(TOOLCHAIN),gnu)
  CC        = gcc
  CFLAGS    = -O3 -march=native -std=c11 -Wall
  ACC_GPU   = -fopenacc -foffload=disable
  ACC_MC    = -fopenacc -foffload=disable
else
  $(error TOOLCHAIN must be nvhpc or gnu)
endif

LDLIBS  = -lm
COMMON  = src/common.c src/common.h
ACC_SRC = $(wildcard src/kmeans_acc*.c)
ACC_GPU_BIN = $(patsubst src/%.c,bin/%_gpu,$(ACC_SRC))
ACC_MC_BIN  = $(patsubst src/%.c,bin/%_mc,$(ACC_SRC))

.PHONY: all clean
all: bin/kmeans_seq bin/gen_blobs $(ACC_GPU_BIN) $(ACC_MC_BIN)

bin:
	mkdir -p bin

bin/kmeans_seq: src/kmeans_seq.c $(COMMON) | bin
	$(CC) $(CFLAGS) -o $@ src/kmeans_seq.c src/common.c $(LDLIBS)

bin/gen_blobs: tools/gen_blobs.c | bin
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

bin/%_gpu: src/%.c $(COMMON) | bin
	$(CC) $(CFLAGS) $(ACC_GPU) -o $@ $< src/common.c $(LDLIBS)

bin/%_mc: src/%.c $(COMMON) | bin
	$(CC) $(CFLAGS) $(ACC_MC) -o $@ $< src/common.c $(LDLIBS)

clean:
	rm -rf bin