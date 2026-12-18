# ===========================================================================
#  PS4 LLM Studio - HOST build (Linux / WSL / macOS / MSYS2) for testing.
#
#    make                 # small build, demo backend (no llama.cpp needed)
#    make USE_LLAMA=1     # real inference with llama.cpp (see scripts/build_llama_host.sh)
#    ./build/ps4llm       # then open http://localhost:1234
#
#  The PS4 build lives in Makefile.ps4.
# ===========================================================================

CC      ?= cc
CXX     ?= c++
PYTHON  ?= python3
BUILD   ?= build

EXE :=
ifeq ($(OS),Windows_NT)
  EXE := .exe
endif

USE_LLAMA   ?= 0
LLAMA_DIR   ?= third_party/llama.cpp
LLAMA_BUILD ?= $(LLAMA_DIR)/build

BASE_CFLAGS   := -O2 -g -Wall -Wextra -Wno-unused-parameter
CFLAGS        += $(BASE_CFLAGS) -std=c11
CXXFLAGS      += $(BASE_CFLAGS) -std=c++17
LDLIBS        := -lm
ifneq ($(OS),Windows_NT)
  CFLAGS   += -pthread
  CXXFLAGS += -pthread
  LDLIBS   += -lpthread
endif
ifeq ($(OS),Windows_NT)
  LDLIBS      += -lws2_32
endif

ifeq ($(USE_LLAMA),1)
  KVL := $(shell if grep -q 'llama_memory_clear' $(LLAMA_DIR)/include/llama.h 2>/dev/null; then echo 1; \
               elif grep -q 'llama_kv_self_clear' $(LLAMA_DIR)/include/llama.h 2>/dev/null; then echo 2; \
               else echo 3; fi)
  CFLAGS   += -DUSE_LLAMA -DPS4LLM_KV_STYLE=$(KVL) -I$(LLAMA_DIR)/include -I$(LLAMA_DIR)/ggml/include
  CXXFLAGS += -DUSE_LLAMA -DPS4LLM_KV_STYLE=$(KVL) -I$(LLAMA_DIR)/include -I$(LLAMA_DIR)/ggml/include
  LDLIBS   := -L$(LLAMA_BUILD)/lib -lllama -lggml -lggml-base -lggml-cpu $(LDLIBS)
endif

SRC_C   := util json gguf httpd api main web_assets backend gpu_engine gpu_plan gpu_runtime \
           gpu_pool gpu_kernels gpu_ops gpu_tensor gpu_infer
OBJS    := $(addprefix $(BUILD)/obj/,$(addsuffix .o,$(SRC_C))) $(BUILD)/obj/engine.o
TARGET  := $(BUILD)/ps4llm$(EXE)

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(LDFLAGS) -o $@ $(OBJS) $(LDLIBS)

$(BUILD) $(BUILD)/obj:
	@mkdir -p $(BUILD)/obj

src/web_assets.c: scripts/gen_assets.py web/index.html web/app.js web/style.css
	$(PYTHON) scripts/gen_assets.py

$(BUILD)/obj/web_assets.o: src/web_assets.c | $(BUILD)/obj

$(BUILD)/obj/%.o: src/%.c | $(BUILD)/obj
	$(CC) $(CFLAGS) $(CPPFLAGS) -Isrc -c $< -o $@

$(BUILD)/obj/%.o: src/%.cpp | $(BUILD)/obj
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -Isrc -c $< -o $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf $(BUILD)
