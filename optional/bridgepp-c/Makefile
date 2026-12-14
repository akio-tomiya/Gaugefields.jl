BACKEND ?= cpu
BUILD_ROOT ?= build
ifeq ($(filter cpu qxs qxs-acle gpu,$(BACKEND)),)
$(error Expected BACKEND=cpu, qxs, qxs-acle or gpu)
endif
ifneq ($(words $(abspath $(BUILD_ROOT))),1)
$(error Choose a nonempty BUILD_ROOT without whitespace)
endif
DIR := $(BUILD_ROOT)/$(BACKEND)
BRIDGE := $(DIR)/bridge/build
LIB := $(DIR)/libbridge_c.so
ifeq ($(BACKEND),qxs-acle)
CFLAGS += -Nclang
ifeq ($(origin CC),default)
CC = mpifccpx
endif
MPICC ?= mpifccpx
endif
MPICC ?= mpicc
MPIRUN ?= mpirun
ifeq ($(BACKEND),gpu)
export OMPI_CXX=nvc++
endif

.PHONY: all check check-mpi
all: $(LIB) $(DIR)/test_wilson $(DIR)/example

# Only trust make.inc once Bridge++ has finished writing the archive.
include $(DIR)/bridge.mk
$(DIR)/bridge.mk: build-bridge.sh bridge-2.1.3.patch
	bash ./build-bridge.sh "$(BACKEND)" "$(DIR)/bridge"
	cp $(BRIDGE)/make.inc $@

$(LIB): src/bridge_c.cpp include/bridge_c.h exports.map $(DIR)/bridge.mk $(BRIDGE)/libbridge.a
	$(CXX) $(CXXFLAGS) -Iinclude -shared -Wl,-z,defs -Wl,--version-script=exports.map -o $@ $< $(LDLIBS)

CFLAGS += -std=c11 -O2 -Wall -Wextra -Iinclude
ifneq ($(filter qxs qxs-acle,$(BACKEND)),)
TEST_FLAGS = -DTEST_QXS
endif
C_LIBS = -L$(DIR) -lbridge_c -lm -Wl,-rpath,'$$ORIGIN'

$(DIR)/example: example.c $(LIB)
	$(CC) $(CFLAGS) $< -o $@ $(C_LIBS)

$(DIR)/test_wilson: tests/test_wilson.c $(LIB)
	$(CC) $(CFLAGS) $(TEST_FLAGS) $< -o $@ $(C_LIBS)

$(DIR)/test_mpi: tests/test_wilson.c $(LIB)
	$(MPICC) $(CFLAGS) $(TEST_FLAGS) -DEXTERNAL_MPI $< -o $@ $(C_LIBS)

check: all
	OMP_NUM_THREADS=1 $(DIR)/test_wilson

check-mpi: $(DIR)/test_mpi
	OMP_NUM_THREADS=1 $(MPIRUN) -n 2 $(DIR)/test_mpi 2
