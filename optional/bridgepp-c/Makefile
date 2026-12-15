.DEFAULT_GOAL := all
GF := $(CURDIR)
LIB = $(DIR)/libbridge_c.so
include $(GF)/wrapper.mk

.PHONY: all check check-mpi
all: $(LIB) $(DIR)/example

$(LIB): src/bridge_c.cpp src/bridge_internal.hpp include/bridge_c.h exports.map
	$(CXX) $(CXXFLAGS) -fPIC -Iinclude -shared -Wl,-z,defs -Wl,--version-script=exports.map -o $@ src/bridge_c.cpp $(LDLIBS)

CFLAGS += -std=c11 -O2 -Wall -Wextra -Iinclude
C_LIBS = -L$(DIR) -lbridge_c -lm -Wl,-rpath,'$$ORIGIN'

$(DIR)/example: example.c $(LIB)
	$(CC) $(CFLAGS) $< -o $@ $(C_LIBS)

$(DIR)/test_mpi: example.c $(LIB)
	$(MPICC) $(CFLAGS) -DEXTERNAL_MPI $< -o $@ $(C_LIBS)

check: all
	OMP_NUM_THREADS=1 $(DIR)/example

check-mpi: $(DIR)/test_mpi
	OMP_NUM_THREADS=1 $(MPIRUN) -n 2 $(DIR)/test_mpi
