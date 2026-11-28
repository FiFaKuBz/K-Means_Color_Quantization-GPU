# K-Means color quantization: CPU baseline + CUDA versions.
#
#   make                 build build/kmeans_quant (needs nvcc)
#   make ARCH=sm_75      build for a specific GPU (T4=sm_75, A100=sm_80, RTX 30xx=sm_86, L4/RTX 40xx=sm_89)
#   make cpu-only        build build/kmeans_quant_cpu without CUDA (CPU implementations only)
#   make clean

NVCC  ?= nvcc
CXX   ?= g++
ARCH  ?= native
BUILD := build

UNAME := $(shell uname -s)
ifeq ($(UNAME),Darwin)
  OMPFLAG ?=            # Apple clang has no OpenMP by default
else
  OMPFLAG ?= -fopenmp
endif

# -ffp-contract=off: no fused multiply-add on the CPU, so distances round the
# same way as the GPU kernels (which use __fmul_rn/__fadd_rn).
CXXFLAGS  := -O2 -std=c++17 -Wall -Wextra -ffp-contract=off $(OMPFLAG)
NVCCFLAGS := -O2 -std=c++17 -arch=$(ARCH) -lineinfo -Xcompiler "-O2 -Wall -ffp-contract=off $(OMPFLAG)"

HOST_SRCS := src/common.cpp src/kmeans_cpu.cpp src/main.cpp
HOST_OBJS := $(patsubst src/%.cpp,$(BUILD)/%.o,$(HOST_SRCS))
HEADERS   := src/common.h src/kmeans_gpu.h

.PHONY: all cpu-only clean

all: $(BUILD)/kmeans_quant

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.cpp $(HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/kmeans_gpu.o: src/kmeans_gpu.cu $(HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/kmeans_quant: $(HOST_OBJS) $(BUILD)/kmeans_gpu.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@

cpu-only: $(BUILD)/kmeans_quant_cpu

$(BUILD)/kmeans_quant_cpu: $(HOST_OBJS) $(BUILD)/gpu_stub.o
	$(CXX) $(CXXFLAGS) $^ -o $@

clean:
	rm -rf $(BUILD)
