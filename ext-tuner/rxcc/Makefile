CXX ?= c++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
BUILD_DIR ?= build
PLUGIN := $(BUILD_DIR)/librccl-tuner-rxcc.so
HEADERS := ../example/nccl/tuner.h ../example/nccl/common.h ../example/nccl/err.h

.PHONY: all check
all: $(PLUGIN)

$(BUILD_DIR):
	mkdir -p "$@"

$(PLUGIN): size_tuner.cc $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -shared $(LDFLAGS) -o "$@" size_tuner.cc

$(BUILD_DIR)/test_size_tuner: test_size_tuner.cc size_tuner.cc $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) -o "$@" test_size_tuner.cc

check: $(BUILD_DIR)/test_size_tuner
	"$(BUILD_DIR)/test_size_tuner"
