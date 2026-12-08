# ==============================================================================
# LFM3-Audio-2B Pure C11 Engine — Consolidated Build, TDD & Sanitizer Makefile
# ==============================================================================

CC          ?= gcc
AR          ?= ar
BUILD_DIR   ?= build

STD         := -std=c11 -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE
WARN        ?= -Wall -Wextra -Werror -Wshadow -Wstrict-prototypes
INC         := -Iinclude -Itests
OPT         ?= -O2 -g
EXTRA_CFLAGS?=
GOLDEN      ?= 0

ifeq ($(GOLDEN),1)
    GOLDEN_DEF := -DLFM_REQUIRE_GOLDEN=1
else
    GOLDEN_DEF :=
endif

# Auto-detect libasound2-dev (alsa/asoundlib.h) so builds succeed without ALSA headers
HAS_ALSA ?= $(shell $(CC) -E -include alsa/asoundlib.h - < /dev/null >/dev/null 2>&1 && echo 1 || echo 0)

CFLAGS_BASE := $(STD) $(WARN) $(INC) $(OPT) $(GOLDEN_DEF) $(EXTRA_CFLAGS)
CFLAGS_REL  := $(STD) $(WARN) $(INC) -O3 -march=native -DNDEBUG $(EXTRA_CFLAGS)
ARCH_OPT    := $(filter -march=% -mcpu=% -mfpu=%,$(OPT))
CFLAGS_ASAN := $(STD) $(WARN) $(INC) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer $(ARCH_OPT) $(GOLDEN_DEF) $(EXTRA_CFLAGS)
CFLAGS_TSAN := $(STD) $(WARN) $(INC) -O1 -g -fsanitize=thread -fno-omit-frame-pointer $(ARCH_OPT) $(GOLDEN_DEF) $(EXTRA_CFLAGS)

# Disable ASLR for TSan binaries on Linux x86_64 kernels where high-entropy ASLR conflicts with GCC TSan
ifeq ($(shell uname -s)-$(shell uname -m),Linux-x86_64)
    TSAN_RUN ?= $(if $(shell command -v setarch 2>/dev/null),setarch x86_64 -R,)
else
    TSAN_RUN ?=
endif

LDFLAGS          := -lm -lpthread
LDFLAGS_ALSA     := $(LDFLAGS) -lasound
LDFLAGS_NOMALLOC := $(LDFLAGS) \
                    -Wl,--wrap=malloc \
                    -Wl,--wrap=calloc \
                    -Wl,--wrap=realloc \
                    -Wl,--wrap=free
LDFLAGS_ASAN     := -fsanitize=address,undefined $(LDFLAGS)
LDFLAGS_TSAN     := -fsanitize=thread $(LDFLAGS)

# Android NDK (API >= 28 for AAudio exclusive low-latency; bionic bundles pthread in libc)
ANDROID_API      ?= 28
ANDROID_NDK_HOME ?= $(ANDROID_NDK)
ANDROID_HOST_TAG ?= linux-x86_64
ANDROID_CC       ?= $(ANDROID_NDK_HOME)/toolchains/llvm/prebuilt/$(ANDROID_HOST_TAG)/bin/aarch64-linux-android$(ANDROID_API)-clang

CFLAGS_ANDROID      := $(STD) $(WARN) $(INC) -O3 -march=armv8.2-a+fp16+dotprod -DLFM_ANDROID=1 -DNDEBUG
CFLAGS_ANDROID_I8MM := $(STD) $(WARN) $(INC) -O3 -march=armv8.6-a+fp16+dotprod+i8mm -DLFM_ANDROID=1 -DNDEBUG

# ------------------------------------------------------------------------------
# Headers & Layered Source Groups
# ------------------------------------------------------------------------------
HDRS           := $(wildcard include/*.h)
HARNESS        := tests/tdd_harness.h
NOMALLOC_GUARD := tests/nomalloc_guard.c

SRC_P0  := src/lfm3_ops.c
SRC_P1  := $(SRC_P0) src/lfm_audio_dsp.c
SRC_MM  := src/lfm_cpu_governor.c src/lfm_threadpool.c src/lfm_gguf_mmproj.c src/lfm_rpack.c
SRC_P2  := $(SRC_P1) $(SRC_MM) src/lfm_audio_enc.c
SRC_P3  := $(SRC_P0) $(SRC_MM) src/lfm_depth_fsm.c
SRC_P4  := $(SRC_P0) $(SRC_MM) src/lfm_vocoder.c
SRC_P5  := $(SRC_P1) $(SRC_MM) src/lfm_audio_enc.c src/lfm_depth_fsm.c src/lfm_vocoder.c src/lfm_rt_pipeline.c
SRC_S2S := $(SRC_P5) src/lfm_s2s_engine.c

SRC_MM_TEST := $(SRC_P0) $(SRC_MM) src/lfm_audio_enc.c src/lfm_depth_fsm.c src/lfm_vocoder.c

# Test suites grouped by profile
PHASE_TESTS := test_phase0 test_phase1 test_phase2 test_phase3 test_phase4 test_phase5
ifeq ($(HAS_ALSA),1)
    EXTRA_TESTS := test_mmproj test_threadpool test_aosoa test_rpack test_audio_io test_cpu_governor test_s2s
    CLI_TARGET  := cli
else
    EXTRA_TESTS := test_mmproj test_threadpool test_aosoa test_rpack test_audio_io test_cpu_governor test_s2s
    CLI_TARGET  :=
endif
ALL_TESTS   := $(PHASE_TESTS) $(EXTRA_TESTS)
TSAN_TESTS  := test_phase5 test_threadpool test_aosoa test_rpack test_cpu_governor test_s2s

DIRS := $(BUILD_DIR) \
        $(BUILD_DIR)/obj \
        $(BUILD_DIR)/std \
        $(BUILD_DIR)/nomalloc \
        $(BUILD_DIR)/asan \
        $(BUILD_DIR)/tsan \
        $(BUILD_DIR)/android

.PHONY: all help clean lib cli cli-offline cli-asan bench bench-bin bench-compact bench-aosoa \
        example test-bridges test-phase0 test-phase0-full test-phase1 test-phase1-full test-phase2 test-phase3 test-phase4 test-phase5 \
        test-mmproj test-threadpool test-aosoa test-rpack test-audio-io test-cpu-governor test-s2s \
        test-all test-nomalloc test-asan test-tsan test-everything test-native \
        android-arm64 android-arm64-lib android-arm64-i8mm android-bench android-cli android-all

all: test-all $(CLI_TARGET) bench-bin

$(DIRS):
	@mkdir -p $@

# ------------------------------------------------------------------------------
# Reusable 4-Profile Test Rule Generator
#   $(call DEFINE_TEST,name,test_src,deps_src,extra_libs)
# ------------------------------------------------------------------------------
define DEFINE_TEST
$(BUILD_DIR)/std/$(1): $(2) $(3) $(HDRS) $(HARNESS) | $(BUILD_DIR)/std
	$$(CC) $$(CFLAGS_BASE) -DLFM_NOMALLOC_STUB=1 $(2) $(3) -o $$@ $$(LDFLAGS) $(4)

$(BUILD_DIR)/nomalloc/$(1): $(2) $(NOMALLOC_GUARD) $(3) $(HDRS) $(HARNESS) | $(BUILD_DIR)/nomalloc
	$$(CC) $$(CFLAGS_BASE) $(2) $$(NOMALLOC_GUARD) $(3) -o $$@ $$(LDFLAGS_NOMALLOC) $(4)

$(BUILD_DIR)/asan/$(1): $(2) $(3) $(HDRS) $(HARNESS) | $(BUILD_DIR)/asan
	$$(CC) $$(CFLAGS_ASAN) -DLFM_NOMALLOC_STUB=1 $(2) $(3) -o $$@ $$(LDFLAGS_ASAN) $(4)

$(BUILD_DIR)/tsan/$(1): $(2) $(3) $(HDRS) $(HARNESS) | $(BUILD_DIR)/tsan
	$$(CC) $$(CFLAGS_TSAN) -DLFM_NOMALLOC_STUB=1 $(2) $(3) -o $$@ $$(LDFLAGS_TSAN) $(4)
endef

# Core Phases 0..5
$(eval $(call DEFINE_TEST,test_phase0,tests/test_phase0_ops.c,$(SRC_P0),))
$(eval $(call DEFINE_TEST,test_phase1,tests/test_phase1_dsp.c,$(SRC_P1),))
$(eval $(call DEFINE_TEST,test_phase2,tests/test_phase2_enc.c,$(SRC_P2),))
$(eval $(call DEFINE_TEST,test_phase3,tests/test_phase3_depth.c,$(SRC_P3),))
$(eval $(call DEFINE_TEST,test_phase4,tests/test_phase4_vocoder.c,$(SRC_P4),))
$(eval $(call DEFINE_TEST,test_phase5,tests/test_phase5_rt.c,$(SRC_P5),))

# Systems, Quantization, Caching, I/O, Governor & S2S Suites
$(eval $(call DEFINE_TEST,test_mmproj,tests/test_gguf_mmproj.c,$(SRC_MM_TEST),))
$(eval $(call DEFINE_TEST,test_threadpool,tests/test_threadpool.c,$(SRC_P0) $(SRC_MM),))
$(eval $(call DEFINE_TEST,test_aosoa,tests/test_aosoa_repack.c,$(SRC_P0) $(SRC_MM),))
$(eval $(call DEFINE_TEST,test_rpack,tests/test_rpack.c,$(SRC_P0) $(SRC_MM),))
ifeq ($(HAS_ALSA),1)
$(eval $(call DEFINE_TEST,test_audio_io,tests/test_audio_io.c,$(SRC_P5) src/audio_io_linux.c,-DLFM_HAS_ALSA=1 -lasound))
else
$(eval $(call DEFINE_TEST,test_audio_io,tests/test_audio_io.c,$(SRC_P5) src/audio_io_linux.c,-DLFM_HAS_ALSA=0 -DLFM_HAS_ALSA_DLOPEN=1 -ldl))
endif
$(eval $(call DEFINE_TEST,test_cpu_governor,tests/test_cpu_governor.c,$(SRC_P5),))
$(eval $(call DEFINE_TEST,test_s2s,tests/test_s2s_engine.c,$(SRC_S2S),))

# ------------------------------------------------------------------------------
# Individual Suite Targets
# ------------------------------------------------------------------------------
test-phase0: $(BUILD_DIR)/std/test_phase0
	@./$<

test-phase0-full: $(BUILD_DIR)/std/test_phase0 $(BUILD_DIR)/nomalloc/test_phase0 $(BUILD_DIR)/asan/test_phase0 $(BUILD_DIR)/tsan/test_phase0
	@./$(BUILD_DIR)/std/test_phase0
	@./$(BUILD_DIR)/nomalloc/test_phase0
	@./$(BUILD_DIR)/asan/test_phase0
	@$(TSAN_RUN) ./$(BUILD_DIR)/tsan/test_phase0

test-phase1: $(BUILD_DIR)/std/test_phase1
	@./$<

test-phase1-full: $(BUILD_DIR)/std/test_phase1 $(BUILD_DIR)/nomalloc/test_phase1 $(BUILD_DIR)/asan/test_phase1 $(BUILD_DIR)/tsan/test_phase1
	@./$(BUILD_DIR)/std/test_phase1
	@./$(BUILD_DIR)/nomalloc/test_phase1
	@./$(BUILD_DIR)/asan/test_phase1
	@$(TSAN_RUN) ./$(BUILD_DIR)/tsan/test_phase1

test-phase2: $(BUILD_DIR)/std/test_phase2
	@./$<

test-phase3: $(BUILD_DIR)/std/test_phase3
	@./$<

test-phase4: $(BUILD_DIR)/std/test_phase4
	@./$<

test-phase5: $(BUILD_DIR)/std/test_phase5
	@./$<

test-mmproj: $(BUILD_DIR)/std/test_mmproj $(BUILD_DIR)/nomalloc/test_mmproj $(BUILD_DIR)/asan/test_mmproj
	@./$(BUILD_DIR)/std/test_mmproj
	@./$(BUILD_DIR)/nomalloc/test_mmproj
	@./$(BUILD_DIR)/asan/test_mmproj

test-threadpool: $(BUILD_DIR)/std/test_threadpool $(BUILD_DIR)/nomalloc/test_threadpool \
                 $(BUILD_DIR)/asan/test_threadpool $(BUILD_DIR)/tsan/test_threadpool
	@./$(BUILD_DIR)/std/test_threadpool
	@./$(BUILD_DIR)/nomalloc/test_threadpool
	@./$(BUILD_DIR)/asan/test_threadpool
	@$(TSAN_RUN) ./$(BUILD_DIR)/tsan/test_threadpool

test-aosoa: $(BUILD_DIR)/std/test_aosoa $(BUILD_DIR)/nomalloc/test_aosoa \
            $(BUILD_DIR)/asan/test_aosoa $(BUILD_DIR)/tsan/test_aosoa
	@./$(BUILD_DIR)/std/test_aosoa
	@./$(BUILD_DIR)/nomalloc/test_aosoa
	@./$(BUILD_DIR)/asan/test_aosoa
	@$(TSAN_RUN) ./$(BUILD_DIR)/tsan/test_aosoa

test-rpack: $(BUILD_DIR)/std/test_rpack $(BUILD_DIR)/nomalloc/test_rpack \
            $(BUILD_DIR)/asan/test_rpack $(BUILD_DIR)/tsan/test_rpack
	@./$(BUILD_DIR)/std/test_rpack
	@./$(BUILD_DIR)/nomalloc/test_rpack
	@./$(BUILD_DIR)/asan/test_rpack
	@$(TSAN_RUN) ./$(BUILD_DIR)/tsan/test_rpack

test-audio-io: $(BUILD_DIR)/std/test_audio_io $(BUILD_DIR)/nomalloc/test_audio_io $(BUILD_DIR)/asan/test_audio_io $(BUILD_DIR)/tsan/test_audio_io
	@./$(BUILD_DIR)/std/test_audio_io
	@./$(BUILD_DIR)/nomalloc/test_audio_io
	@./$(BUILD_DIR)/asan/test_audio_io
	@$(TSAN_RUN) ./$(BUILD_DIR)/tsan/test_audio_io

test-cpu-governor: $(BUILD_DIR)/std/test_cpu_governor $(BUILD_DIR)/nomalloc/test_cpu_governor \
                   $(BUILD_DIR)/asan/test_cpu_governor $(BUILD_DIR)/tsan/test_cpu_governor
	@./$(BUILD_DIR)/std/test_cpu_governor
	@./$(BUILD_DIR)/nomalloc/test_cpu_governor
	@./$(BUILD_DIR)/asan/test_cpu_governor
	@$(TSAN_RUN) ./$(BUILD_DIR)/tsan/test_cpu_governor

test-s2s: $(BUILD_DIR)/std/test_s2s $(BUILD_DIR)/nomalloc/test_s2s \
          $(BUILD_DIR)/asan/test_s2s $(BUILD_DIR)/tsan/test_s2s
	@./$(BUILD_DIR)/std/test_s2s
	@./$(BUILD_DIR)/nomalloc/test_s2s
	@./$(BUILD_DIR)/asan/test_s2s
	@$(TSAN_RUN) ./$(BUILD_DIR)/tsan/test_s2s

# ------------------------------------------------------------------------------
# Aggregate Verification Gates (std, --wrap=malloc, ASan+UBSan, TSan)
# ------------------------------------------------------------------------------
test-all: $(addprefix $(BUILD_DIR)/std/,$(ALL_TESTS))
	@for t in $(ALL_TESTS); do ./$(BUILD_DIR)/std/$$t || exit 1; done

test-nomalloc: $(addprefix $(BUILD_DIR)/nomalloc/,$(ALL_TESTS))
	@for t in $(ALL_TESTS); do ./$(BUILD_DIR)/nomalloc/$$t || exit 1; done

test-asan: $(addprefix $(BUILD_DIR)/asan/,$(ALL_TESTS))
	@for t in $(ALL_TESTS); do ./$(BUILD_DIR)/asan/$$t || exit 1; done

test-tsan: $(addprefix $(BUILD_DIR)/tsan/,$(TSAN_TESTS))
	@for t in $(TSAN_TESTS); do $(TSAN_RUN) ./$(BUILD_DIR)/tsan/$$t || exit 1; done

test-everything: test-all test-nomalloc test-asan test-tsan

# Convenience full native AVX2/F16C/FMA sweep
test-native:
	@$(MAKE) clean
	@$(MAKE) OPT="-O3 -march=native -g" test-everything

# ------------------------------------------------------------------------------
# Static Library (Core Audio Engine + S2S Coordinator for Embedding)
# ------------------------------------------------------------------------------
LIB_OBJS := $(patsubst src/%.c,$(BUILD_DIR)/obj/%.o,$(SRC_S2S))

$(BUILD_DIR)/obj/%.o: src/%.c $(HDRS) | $(BUILD_DIR)/obj
	$(CC) $(CFLAGS_REL) -c $< -o $@

$(BUILD_DIR)/liblfm_audio.a: $(LIB_OBJS) | $(BUILD_DIR)
	$(AR) rcs $@ $^

lib: $(BUILD_DIR)/liblfm_audio.a

# ------------------------------------------------------------------------------
# Roofline Micro-Benchmark & Live ALSA CLI Tool
# ------------------------------------------------------------------------------
$(BUILD_DIR)/bench_audio_stages: bench/bench_audio_stages.c $(SRC_P5) $(HDRS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_REL) $< $(SRC_P5) -o $@ $(LDFLAGS)

bench-bin: $(BUILD_DIR)/bench_audio_stages

bench: $(BUILD_DIR)/bench_audio_stages
	@./$< --pin 1 --iters 15 --warmup 3

bench-compact: $(BUILD_DIR)/bench_audio_stages
	@./$< --compact --pin 1 --iters 30 --warmup 5

bench-aosoa: $(BUILD_DIR)/bench_audio_stages
	@./$< --aosoa-only --iters 24 --warmup 4

ifeq ($(HAS_ALSA),1)
$(BUILD_DIR)/lfm_audio_cli: tools/lfm_audio_cli.c $(BUILD_DIR)/bridges/lfm3_root_adapter_impl.o $(SRC_S2S) src/audio_io_linux.c $(HDRS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_REL) $< $(BUILD_DIR)/bridges/lfm3_root_adapter_impl.o $(SRC_S2S) src/audio_io_linux.c -o $@ $(LDFLAGS_ALSA)

$(BUILD_DIR)/asan/lfm_audio_cli: tools/lfm_audio_cli.c $(BUILD_DIR)/asan/lfm3_root_adapter_impl.o $(SRC_S2S) src/audio_io_linux.c $(HDRS) | $(BUILD_DIR)/asan
	$(CC) $(CFLAGS_ASAN) $< $(BUILD_DIR)/asan/lfm3_root_adapter_impl.o $(SRC_S2S) src/audio_io_linux.c -o $@ $(LDFLAGS_ASAN) -lasound
else
$(BUILD_DIR)/lfm_audio_cli: tools/lfm_audio_cli.c $(BUILD_DIR)/bridges/lfm3_root_adapter_impl.o $(SRC_S2S) src/audio_io_linux.c $(HDRS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_REL) -DLFM_HAS_ALSA=0 -DLFM_HAS_ALSA_DLOPEN=1 $< $(BUILD_DIR)/bridges/lfm3_root_adapter_impl.o $(SRC_S2S) src/audio_io_linux.c -o $@ $(LDFLAGS) -ldl

$(BUILD_DIR)/asan/lfm_audio_cli: tools/lfm_audio_cli.c $(BUILD_DIR)/asan/lfm3_root_adapter_impl.o $(SRC_S2S) src/audio_io_linux.c $(HDRS) | $(BUILD_DIR)/asan
	$(CC) $(CFLAGS_ASAN) -DLFM_HAS_ALSA=0 -DLFM_HAS_ALSA_DLOPEN=1 $< $(BUILD_DIR)/asan/lfm3_root_adapter_impl.o $(SRC_S2S) src/audio_io_linux.c -o $@ $(LDFLAGS_ASAN) -ldl
endif

cli: $(BUILD_DIR)/lfm_audio_cli

cli-asan: $(BUILD_DIR)/asan/lfm_audio_cli

$(BUILD_DIR)/lfm_audio_cli_offline: tools/lfm_audio_cli.c $(BUILD_DIR)/bridges/lfm3_root_adapter_impl.o $(SRC_S2S) $(HDRS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_REL) -DLFM_HAS_AUDIO_IO=0 $< $(BUILD_DIR)/bridges/lfm3_root_adapter_impl.o $(SRC_S2S) -o $@ $(LDFLAGS)

cli-offline: $(BUILD_DIR)/lfm_audio_cli_offline

# Standalone zero-malloc GGUF + .rpack bridge & root tools/lfm3_engine.c adapter
$(BUILD_DIR)/lfm3_backbone_bridge: examples/lfm3_backbone_bridge.c $(SRC_S2S) $(HDRS) | $(BUILD_DIR)
	$(CC) $(CFLAGS_REL) $< $(SRC_S2S) -o $@ $(LDFLAGS)

example: $(BUILD_DIR)/lfm3_backbone_bridge

$(BUILD_DIR)/bridges/lfm3_root_adapter_impl.o: examples/lfm3_root_adapter_impl.c examples/lfm3_root_adapter.h ../tools/lfm3_engine.c ../tools/lfm2_bpe.c $(HDRS)
	@mkdir -p $(dir $@)
	$(CC) -std=c11 -O3 -march=native -DNDEBUG -fPIC -Iinclude -I.. -Wall -Wextra -Wno-unused-function $(EXTRA_CFLAGS) -c $< -o $@

$(BUILD_DIR)/asan/lfm3_root_adapter_impl.o: examples/lfm3_root_adapter_impl.c examples/lfm3_root_adapter.h ../tools/lfm3_engine.c ../tools/lfm2_bpe.c $(HDRS) | $(BUILD_DIR)/asan
	$(CC) -std=c11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -march=native -fPIC -Iinclude -I.. -Wall -Wextra -Wno-unused-function $(EXTRA_CFLAGS) -c $< -o $@

$(BUILD_DIR)/std/test_backbone_bridges: tests/test_backbone_bridges.c examples/lfm3_backbone_bridge.c $(BUILD_DIR)/bridges/lfm3_root_adapter_impl.o $(SRC_S2S) tests/tdd_harness.h $(HDRS) | $(BUILD_DIR)/std
	$(CC) $(CFLAGS_BASE) -DLFM_NOMALLOC_STUB=1 $< $(BUILD_DIR)/bridges/lfm3_root_adapter_impl.o $(SRC_S2S) -o $@ $(LDFLAGS)

test-bridges: $(BUILD_DIR)/std/test_backbone_bridges
	@./$<

# ------------------------------------------------------------------------------
# Android ARM64 Cross-Compilation (NEON+FP16+DotProd & ARMv8.6+ I8MM)
# ------------------------------------------------------------------------------
android-arm64: android-arm64-lib

android-arm64-lib: $(SRC_S2S) src/audio_io_android.c $(HDRS) | $(BUILD_DIR)/android
	$(ANDROID_CC) $(CFLAGS_ANDROID) -fPIC -shared $(SRC_S2S) src/audio_io_android.c \
		-o $(BUILD_DIR)/android/liblfm_audio.so -lm -laaudio

android-arm64-i8mm: $(SRC_S2S) src/audio_io_android.c $(HDRS) | $(BUILD_DIR)/android
	$(ANDROID_CC) $(CFLAGS_ANDROID_I8MM) -fPIC -shared $(SRC_S2S) src/audio_io_android.c \
		-o $(BUILD_DIR)/android/liblfm_audio_i8mm.so -lm -laaudio

android-bench: bench/bench_audio_stages.c $(SRC_P5) $(HDRS) | $(BUILD_DIR)/android
	$(ANDROID_CC) $(CFLAGS_ANDROID) $< $(SRC_P5) \
		-o $(BUILD_DIR)/android/bench_audio_stages -lm

android-cli: tools/lfm_audio_cli.c $(SRC_S2S) src/audio_io_android.c $(HDRS) | $(BUILD_DIR)/android
	$(ANDROID_CC) $(CFLAGS_ANDROID) $< $(SRC_S2S) src/audio_io_android.c \
		-o $(BUILD_DIR)/android/lfm_audio_cli -lm -laaudio

android-all: android-arm64-lib android-arm64-i8mm android-bench android-cli

# ------------------------------------------------------------------------------
# Cleanup & Help
# ------------------------------------------------------------------------------
clean:
	@rm -rf $(BUILD_DIR)

help:
	@echo "LFM3-Audio-2B Pure C11 Build & Verification Targets:"
	@echo "  make test-phase0-full  Run Phase 0 across std, nomalloc, and ASan+UBSan"
	@echo "  make test-all          Run all test suites (scalar default)"
	@echo "  make test-nomalloc     Run all suites under --wrap=malloc == 0"
	@echo "  make test-asan         Run all suites under ASan + UBSan"
	@echo "  make test-tsan         Run all 6 concurrent suites under TSan"
	@echo "  make test-everything   Run std + nomalloc + asan + tsan"
	@echo "  make test-native       Clean + full test-everything with -O3 -march=native"
	@echo "  make bench             Run FP32 Phases 1-4 + Raw vs AoSoA Roofline benchmark"
	@echo "  make bench-aosoa       Run Raw vs AoSoA Q4_0/Q8_0 (1T vs N-1) benchmark only"
	@echo "  make cli               Build native ALSA mmap CLI (requires libasound2-dev)"
	@echo "  make lib               Build embeddable static lib (build/liblfm_audio.a)"
	@echo "  make android-all       Build Android ARM64/I8MM .so, CLI & benchmark (requires ANDROID_NDK_HOME)"
	@echo "Options: OPT='-O3 -march=native -g' GOLDEN=1 CC=gcc HAS_ALSA=$(HAS_ALSA)"
