CXX ?= g++
HIPCC ?= $(ROCM_PATH)/bin/hipcc
ROCM_PATH ?= /opt/rocm
LDMS_PREFIX ?= /usr
LDMS_INCLUDEDIR ?= $(LDMS_PREFIX)/include
LDMS_LIBDIR ?= $(LDMS_PREFIX)/lib64

BUILD_DIR := build
TOOL := $(BUILD_DIR)/librocprof_ldms_tool.so
VECTOR_ADD := $(BUILD_DIR)/vector_add
TOOL_SOURCES := src/tool.cpp src/config.cpp src/publisher.cpp src/pc.cpp \
		src/device.cpp src/trace.cpp src/dispatch.cpp src/control_bus.cpp
TOOL_OBJECTS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(TOOL_SOURCES))

CPPFLAGS += -Iinclude -I$(ROCM_PATH)/include -I$(LDMS_INCLUDEDIR)
CPPFLAGS += -D__HIP_PLATFORM_AMD__=1
CXXFLAGS += -O2 -g -std=c++17 -fPIC -Wall -Wextra -Wpedantic -pthread -MMD -MP
TOOL_LDFLAGS := -shared -pthread
TOOL_LDFLAGS += -L$(ROCM_PATH)/lib -L$(ROCM_PATH)/lib64
TOOL_LDFLAGS += -L$(LDMS_LIBDIR) -L$(LDMS_PREFIX)/lib
TOOL_LDFLAGS += -Wl,-rpath,$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib64
TOOL_LDFLAGS += -Wl,-rpath,$(LDMS_LIBDIR) -Wl,-rpath,$(LDMS_PREFIX)/lib
TOOL_LIBS := -lrocprofiler-sdk -lldms -lpthread

.PHONY: all tool vector-add check-paths clean help

all: tool

tool: $(TOOL)

$(TOOL_OBJECTS): | check-paths

vector-add: $(VECTOR_ADD)

check-paths:
	@test -f "$(ROCM_PATH)/include/rocprofiler-sdk/registration.h" || \
		{ echo "Missing ROCProfiler SDK headers under $(ROCM_PATH)/include"; exit 1; }
	@test -f "$(LDMS_INCLUDEDIR)/ldms/ldms.h" || \
		{ echo "Missing LDMS headers under $(LDMS_INCLUDEDIR)/ldms"; exit 1; }

$(BUILD_DIR)/%.o: src/%.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(TOOL): $(TOOL_OBJECTS)
	$(CXX) $(TOOL_LDFLAGS) -o $@ $^ $(TOOL_LIBS)

-include $(TOOL_OBJECTS:.o=.d)

$(VECTOR_ADD): vector_add.cpp
	@mkdir -p $(BUILD_DIR)
	$(HIPCC) -O2 -std=c++17 $< -o $@

clean:
	$(RM) -r $(BUILD_DIR)

help:
	@echo "make or make tool Build build/librocprof_ldms_tool.so"
	@echo "make vector-add   Build the HIP example"
	@echo "make clean        Remove the build directory"
	@echo ""
	@echo "Override install locations when needed:"
	@echo "  make ROCM_PATH=/opt/rocm LDMS_PREFIX=/path/to/ovis LDMS_LIBDIR=/path/to/ovis/lib64"
