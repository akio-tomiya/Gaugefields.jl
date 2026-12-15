BACKEND ?= cpu
BUILD_ROOT ?= build
ifeq ($(filter cpu qxs qxs-acle gpu,$(BACKEND)),)
$(error Expected BACKEND=cpu, qxs, qxs-acle or gpu)
endif
ifneq ($(words $(abspath $(BUILD_ROOT))),1)
$(error Choose a nonempty BUILD_ROOT without whitespace)
endif
DIR := $(BUILD_ROOT)/$(BACKEND)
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

# Reuse the selected archive's own compiler, macros and headers.
ifeq ($(strip $(BRIDGE_BUILD)),)
ifneq ($(filter wrapper,$(MAKECMDGOALS)),)
$(error Set BRIDGE_BUILD to a directory containing make.inc and libbridge.a)
endif
BRIDGE := $(abspath $(DIR)/upstream/build)
STAMP := $(DIR)/upstream.ready
# The stamp doubles as an included Makefile, so its metadata is a comment.
ifneq ($(strip $(BRIDGE_SOURCE)),)
SOURCE_KEY := \# $(realpath $(BRIDGE_SOURCE)) $(file <$(BRIDGE_SOURCE)/VERSION)
ifneq ($(strip $(BRIDGE_CXX) $(BRIDGE_CXXFLAGS)),)
SOURCE_KEY += CXX=$(BRIDGE_CXX) CXXFLAGS=$(BRIDGE_CXXFLAGS)
endif
ifneq ($(wildcard $(STAMP)),)
ifneq ($(file <$(STAMP)),$(SOURCE_KEY))
$(error Bridge++ source, version or compiler settings changed. Choose a fresh BUILD_ROOT)
endif
endif
endif
$(STAMP):
	bash "$(GF)/build-bridge.sh" "$(BACKEND)" "$(abspath $(DIR))/upstream"
	test -f "$(BRIDGE)/libbridge.a" && test -s "$(BRIDGE)/make.inc"
	@printf '%s\n' "$(SOURCE_KEY)" > "$@"
else
BRIDGE := $(abspath $(BRIDGE_BUILD))
ifneq ($(words $(BRIDGE)),1)
$(error Choose a BRIDGE_BUILD without whitespace)
endif
ifeq ($(wildcard $(BRIDGE)/libbridge.a),)
$(error Missing $(BRIDGE)/libbridge.a. Set BRIDGE_BUILD to the Bridge++ build directory)
endif
endif

.PHONY: bridge wrapper
bridge: $(STAMP)
	@test -f "$(BRIDGE)/libbridge.a" && test -s "$(BRIDGE)/make.inc"
wrapper: $(LIB)

# Keep configuration out of the wrapper link step for prebuilt archives.
ifneq ($(MAKECMDGOALS),bridge)
ifneq ($(STAMP),)
include $(STAMP)
endif
ifneq ($(or $(wildcard $(STAMP)),$(BRIDGE_BUILD)),)
include $(BRIDGE)/make.inc
# make.inc may contain absolute paths from the machine that built the archive.
override BRIDGE_ROOT := $(BRIDGE)
override BRIDGE_LIB := $(BRIDGE)/libbridge.a
ifeq ($(filter -DUSE_MPI,$(CPPFLAGS)),)
$(error The selected Bridge++ build must include MPI support)
endif
ACTUAL := $(if $(findstring -DUSE_ALT_ACCEL,$(CPPFLAGS)),gpu,$(if $(findstring -DUSE_ALT_QXS,$(CPPFLAGS)),qxs,cpu))
ifneq ($(ACTUAL),$(subst qxs-acle,qxs,$(BACKEND)))
$(error BACKEND=$(BACKEND) does not match $(BRIDGE)/make.inc ($(ACTUAL)))
endif
endif

# Relink if a different prebuilt tree is selected, even if it is older.
.PHONY: force-input
force-input:
$(LIB).input: force-input
	@mkdir -p "$(DIR)"
	@echo "$(BRIDGE)" | cmp -s - "$(LIB).input" || echo "$(BRIDGE)" > "$(LIB).input"
$(LIB): $(LIB).input $(BRIDGE)/make.inc $(BRIDGE)/libbridge.a $(GF)/wrapper.mk Makefile
endif
