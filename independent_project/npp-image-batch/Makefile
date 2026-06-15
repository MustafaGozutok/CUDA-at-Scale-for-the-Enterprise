# Build file for the NPP image-batch project.
#
# Primary target environment is Linux with the CUDA Toolkit on PATH (e.g. the
# Coursera lab). The same file builds on Windows from a "x64 Native Tools"
# command prompt. Override any variable on the command line, for example:
#   make CUDA_ARCH=sm_75
#   make NVCC=/usr/local/cuda-12.4/bin/nvcc

NVCC      ?= nvcc
STD       ?= c++17

# Native SASS for the common GPU generations plus a PTX fallback so the binary
# also runs on newer cards via JIT. Override with CUDA_ARCH for a single arch.
ifdef CUDA_ARCH
GENCODE   := -gencode arch=compute_$(subst sm_,,$(CUDA_ARCH)),code=$(CUDA_ARCH)
else
GENCODE   := -gencode arch=compute_75,code=sm_75 \
             -gencode arch=compute_80,code=sm_80 \
             -gencode arch=compute_86,code=sm_86 \
             -gencode arch=compute_89,code=sm_89 \
             -gencode arch=compute_89,code=compute_89
endif

# NPP modules used: core, support, data-exchange/init, filtering, statistics.
NPP_LIBS  := -lnppc -lnppisu -lnppidei -lnppif -lnppist -lcudart
NVCCFLAGS := -std=$(STD) -O2 $(GENCODE)

SRC := src/main.cpp src/pgm_image.cpp src/image_pipeline.cu
BIN := image_batch

INPUT_DIR  ?= data/input
OUTPUT_DIR ?= data/output
CSV        ?= results/results.csv
MASK       ?= 5
THRESHOLD  ?= 64

.PHONY: all run data clean

all: $(BIN)

$(BIN): $(SRC) src/pgm_image.h src/image_pipeline.h
	$(NVCC) $(NVCCFLAGS) -o $@ $(SRC) $(NPP_LIBS)

# Process the whole input directory in a single execution.
run: $(BIN)
	@mkdir -p results
	./$(BIN) --input $(INPUT_DIR) --output $(OUTPUT_DIR) --csv $(CSV) \
	         --mask $(MASK) --threshold $(THRESHOLD)

# Download and convert the BSDS300 dataset into data/input.
data:
	python3 scripts/prepare_dataset.py --out $(INPUT_DIR) --max-dim 256 --limit 200

clean:
	rm -f $(BIN) $(BIN).exe $(BIN).lib $(BIN).exp
