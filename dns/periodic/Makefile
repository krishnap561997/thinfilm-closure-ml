# Periodic-box falling-film DNS (Paper 1 controlled validation). Same compiler setup as dns/production.
#   make            # build filmflow_periodic
#   sbatch run_periodic.sh <case_dir>   # run in a case directory holding params.in
THINFILM_ROOT ?= $(shell git -C $(CURDIR) rev-parse --show-toplevel 2>/dev/null)
SHELL := /bin/bash
SRC := filmflow_periodic.c
TARGET := filmflow_periodic
MODULES := ufrc gcc openmpi imagemagick hdf5
CC99 := gcc -std=c99 -D_XOPEN_SOURCE=700 -D_GNU_SOURCE=1 -fopenmp
QCCFLAGS := -O3 -fno-strict-aliasing -march=x86-64-v3 -disable-dimensions
CUSTOM_HEADERS := $(THINFILM_ROOT)/dns/include
BASILISK_OLD := /home/krishnap.kalivel/basilisk-old/src
QCC := $(BASILISK_OLD)/qcc
HDFLIBS := -I$$HPC_HDF5_INC -L$$HPC_HDF5_LIB -lhdf5 -lhdf5_hl

all: $(TARGET)

$(TARGET): $(SRC) $(CUSTOM_HEADERS)/column_profiles.h Makefile
	module purge; module load $(MODULES); \
	unset BPATH CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH; \
	export BASILISK="$(BASILISK_OLD)"; export PATH="$(BASILISK_OLD):$$PATH"; \
	CC99='$(CC99)' "$(QCC)" $(QCCFLAGS) $(SRC) -o $(TARGET) \
	  -I$(BASILISK_OLD) -I$(CUSTOM_HEADERS) $(HDFLIBS) -lm

clean:
	rm -f $(TARGET) _*.c

.PHONY: all clean
