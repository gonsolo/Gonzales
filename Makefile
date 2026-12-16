all: test_release

#SINGLERAY = --single 32 58
#SYNC = --sync
#VERBOSE = --verbose
#QUICK = --quick
#PARSE = --parse
PTEXMEM = --ptexmem 1 # GB

# 32 of 32 Bitterli scenes from benedikt-bitterli.me/resources rendered successfully:
# bathroom living-room bedroom kitchen staircase2 staircase bathroom2 living-room-2 living-room-3
# dining-room glass-of-water car2 car coffee lamp hair-curl curly-hair straight-hair house spaceship
# classroom dragon teapot-full teapot cornell-box volumetric-caustic water-caustic veach-ajar
# veach-bidir veach-mis material-testball furball
#BITTERLI = ~/src/bitterli
#SCENE_NAME = cornell-box
#SCENE_NAME = layered-cornell-box
#SCENE_NAME = bathroom
#SCENE = $(BITTERLI)/$(SCENE_NAME)/pbrt/scene-v4.pbrt
#SCENE = Scenes/$(SCENE_NAME).pbrt
#IMAGE =  $(SCENE_NAME).exr
#IMAGE_PBRT = $(IMAGE)

# Render 27/27 scenes
PBRT_SCENES_DIR = Scenes/pbrt-v4-scenes
#SCENE_DIR = barcelona-pavilion 		 # 1/27
#SCENE_NAME = pavilion-day.pbrt
#SCENE_DIR = bistro
#SCENE_NAME = bistro_boulangerie.pbrt
#SCENE_DIR = dambreak
#SCENE_NAME = dambreak0.pbrt
#SCENE_NAME = dambreak1.pbrt
#SCENE_DIR = bmw-m6
#SCENE_DIR = bunny-cloud
#SCENE_DIR = bunny-fur
#SCENE_DIR = clouds
#SCENE_DIR = contemporary-bathroom
#SCENE_DIR = crown
#SCENE_NAME = crown.pbrt
#SCENE_DIR = disney-cloud 			10/27
#IMAGE = disney-cloud-720p.exr
#SCENE_DIR = explosion
#SCENE_DIR = ganesha
#SCENE_DIR = hair
#SCENE_NAME  = hair-actual-bsdf.pbrt
#SCENE_DIR = head
#SCENE_DIR = killeroos
#SCENE_NAME  = killeroo-simple.pbrt
#SCENE_DIR = kroken
#SCENE_NAME  = camera-1.pbrt
#SCENE_DIR = landscape
#SCENE_NAME = view-0.pbrt
#SCENE_DIR = lte-orb
#SCENE_NAME = lte-orb-silver.pbrt
#SCENE_DIR = pbrt-book
#SCENE_NAME = book.pbrt
#SCENE_DIR = sanmiguel 				20/27
#SCENE_NAME = sanmiguel-courtyard-second.pbrt
#SCENE_DIR = smoke-plume
#SCENE_NAME = plume.pbrt
#SCENE_DIR = sportscar
#SCENE_NAME = sportscar-area-lights.pbrt
#SCENE_DIR = sssdragon
#SCENE_NAME = dragon_10.pbrt
#SCENE_DIR = transparent-machines
#SCENE_NAME = frame1266.pbrt
#SCENE_DIR = villa
#SCENE_NAME = villa-daylight.pbrt
#SCENE_DIR = watercolor
#SCENE_NAME = camera-1.pbrt
#SCENE_DIR = zero-day 				27/27
#SCENE_NAME = frame120.pbrt
#SCENE_NAME ?= $(SCENE_DIR).pbrt
SCENE = Scenes/cornell-box.pbrt
IMAGE = cornell-box.exr
IMAGE_PBRT = $(IMAGE)

#SCENE = ~/src/moana/island/pbrt-v4/island.pbrt
#IMAGE = gonzales.exr
#IMAGE_PBRT = pbrt.exr

PFM = $(IMAGE:.exr=.pfm)

OPTIONS = $(SINGLERAY) $(SYNC) $(VERBOSE) $(QUICK) $(PARSE) $(WRITE_GONZALES) $(USE_GONZALES)

.PHONY: dev fuzz unittest-intel-src all c ca clean clean_all e edit es editScene em editMakefile lldb p perf tags t test smoke smoketest \
	test_debug test_release v view wc book book-html book-watch ut unittest \
	caustics causticstest sms_mitsuba_ref release-amd unittest-amd intel-hello hydra gzreplay

PBRT_OPTIONS = #--quiet # --stats #--gpu #--nthreads 1 #--quiet --v 2

VIEWER			= loupe
PBRT			= ~/src/pbrt-v4/gonsolo/pbrt
LLDB			= lldb

BUILD_DIR		= build
GONZALES		= $(BUILD_DIR)/gonzales
MOJO_SRCS		:= $(wildcard src/gonzales/*.mojo src/gonzales/*/*.mojo src/gonzales/*/*/*.mojo)
GONZALES_RELEASE	= $(GONZALES)
GONZALES_DEBUG		= $(GONZALES)

RUN_DEBUG	= @ $(GONZALES) $(OPTIONS) $(SCENE)
RUN_RELEASE	= @ $(GONZALES) $(OPTIONS) $(SCENE)

test: test_debug
v: view
view: view_debug

e: edit
edit:
	@vim
es: editScene
editScene:
	@vim $(SCENE)
em: editMakefile
editMakefile:
	@vim Makefile

# C++ bridge libraries. Host-specific tuning via override, e.g. CXXFLAGS="-O3 -march=native".
CXXFLAGS ?= -O3

OIIO_BRIDGE_SRC = src/oiio/oiio.cc src/oiio/osd.cc src/oiio/disp.cc
OIIO_BRIDGE_INC = src/oiio
OIIO_BRIDGE_LIB = $(BUILD_DIR)/liboiiobridge.so

$(OIIO_BRIDGE_LIB): $(OIIO_BRIDGE_SRC) $(OIIO_BRIDGE_INC)/oiio.h
	@mkdir -p $(BUILD_DIR)
	g++ $(CXXFLAGS) -fPIC -shared -std=c++20 -I$(OIIO_BRIDGE_INC) $(OIIO_BRIDGE_SRC) -lOpenImageIO -lPtex -losdCPU -o $(OIIO_BRIDGE_LIB)

# NanoVDB bridge. nanovdb.mojo (the loader FFI, not the pure-Mojo accessor)
# is imported by the core renderer now (geometry.mojo, "nanovdb" pbrt
# medium type), not just the opt-in Tools/nvdb_diff.mojo harness -- so the
# Mojo link line always pulls in -lnvdbbridge, and the library must always
# exist and always link. Same fix as HAVE_CUDA/vulkaninterop_stub.cpp
# above, same shape: fall back to nvdb_stub.cc (reports "no grid" from
# every symbol, which is already the documented "load failed" contract
# every caller handles) when the headers aren't present, rather than
# gating the library's existence on them.
HAVE_NANOVDB := $(wildcard /usr/include/nanovdb/NanoVDB.h)
NVDB_BRIDGE_INC = src/nanovdb
NVDB_BRIDGE_LIB = $(BUILD_DIR)/libnvdbbridge.so

ifeq ($(HAVE_NANOVDB),)
$(NVDB_BRIDGE_LIB): $(NVDB_BRIDGE_INC)/nvdb_stub.cc $(NVDB_BRIDGE_INC)/nvdb.h
	@mkdir -p $(BUILD_DIR)
	@echo "note: no NanoVDB headers -- building nvdb bridge stub (.nvdb media disabled)"
	g++ $(CXXFLAGS) -fPIC -shared -std=c++20 -I$(NVDB_BRIDGE_INC) $(NVDB_BRIDGE_INC)/nvdb_stub.cc -o $(NVDB_BRIDGE_LIB)
else
# -DNANOVDB_USE_ZIP + -lz are required, not optional: the grid blob inside a
# .nvdb is codec-compressed (all three scene assets here are ZIP), and
# without it readGrid fails at runtime on every real file.
$(NVDB_BRIDGE_LIB): $(NVDB_BRIDGE_INC)/nvdb.cc $(NVDB_BRIDGE_INC)/nvdb.h
	@mkdir -p $(BUILD_DIR)
	g++ $(CXXFLAGS) -fPIC -shared -std=c++20 -DNANOVDB_USE_ZIP -I$(NVDB_BRIDGE_INC) $(NVDB_BRIDGE_INC)/nvdb.cc -lz -o $(NVDB_BRIDGE_LIB)
endif

VIEWER_SRC = src/viewer/viewer.cpp
VIEWER_INC = src/viewer
VIEWER_GEN = src/viewer/generated
VIEWER_LIB = $(BUILD_DIR)/libvulkanviewer.so

$(VIEWER_LIB): $(VIEWER_SRC) $(VIEWER_INC)/viewer.h
	@mkdir -p $(BUILD_DIR)
	g++ $(CXXFLAGS) -fPIC -shared -std=c++20 -I$(VIEWER_INC) -I$(VIEWER_GEN) \
		$(VIEWER_SRC) -lvulkan -lglfw -o $(VIEWER_LIB)

# Task #162: headless Vulkan ray-query backend (2nd GPU intersection
# backend, alongside the existing software-BVH CUDA path) -- separate
# bridge from VIEWER_LIB since it needs its own headless VkInstance/
# VkDevice (no GLFW/swapchain dependency; most gonzales renders run
# without a window at all). See project_vulkan_rt_backend memory.
VULKANRT_SRC = src/vulkanrt/vulkanrt.cpp
VULKANRT_INC = src/vulkanrt
VULKANRT_GEN = src/vulkanrt/generated
VULKANRT_LIB = $(BUILD_DIR)/libvulkanrt.so

$(VULKANRT_LIB): $(VULKANRT_SRC) $(VULKANRT_INC)/vulkanrt.h $(VULKANRT_GEN)/smoke_comp_spv.h $(VULKANRT_GEN)/trace_ray_comp_spv.h $(VULKANRT_GEN)/intersect_batch_comp_spv.h
	@mkdir -p $(BUILD_DIR)
	g++ $(CXXFLAGS) -fPIC -shared -std=c++20 -I$(VULKANRT_INC) -I$(VULKANRT_GEN) \
		$(VULKANRT_SRC) -lvulkan -o $(VULKANRT_LIB)

# Task #163 stage 1: CUDA/Vulkan GPU-side interop foundation (real CUDA
# external-memory/semaphore import, no CPU round trip) -- the prerequisite
# for a Vulkan RT backend that's actually faster than gonzales's existing
# software-BVH GPU path, not just a correctness proof (--vulkan-rt-shade's
# naive host-round-trip approach is ~94x slower). See
# project_vulkan_rt_backend memory.
CUDA_HOME ?= /opt/cuda
VULKANINTEROP_SRC = src/vulkaninterop/vulkaninterop.cpp
VULKANINTEROP_INC = src/vulkaninterop
VULKANINTEROP_GEN = src/vulkaninterop/generated
VULKANINTEROP_LIB = $(BUILD_DIR)/libvulkaninterop.so

# The interop bridge is the one component that hard-requires the CUDA
# toolkit. Without it the whole build used to fail -- the Mojo link line
# always pulls in -lvulkaninterop, so a missing cuda_runtime.h took down the
# CPU renderer too (this is what had CI red: its container has no CUDA).
# Detect the toolkit and fall back to vulkaninterop_stub.cpp, which exports
# the same symbols and reports "unavailable" the way callers already expect
# from a driver lacking the interop extensions.
HAVE_CUDA := $(wildcard $(CUDA_HOME)/include/cuda_runtime.h)

ifeq ($(HAVE_CUDA),)
$(VULKANINTEROP_LIB): $(VULKANINTEROP_INC)/vulkaninterop_stub.cpp $(VULKANINTEROP_INC)/vulkaninterop.h
	@mkdir -p $(BUILD_DIR)
	@echo "note: no CUDA at $(CUDA_HOME) -- building vulkaninterop stub (CUDA/Vulkan interop disabled)"
	g++ $(CXXFLAGS) -fPIC -shared -std=c++20 -I$(VULKANINTEROP_INC) \
		$(VULKANINTEROP_INC)/vulkaninterop_stub.cpp -o $(VULKANINTEROP_LIB)
else
$(VULKANINTEROP_LIB): $(VULKANINTEROP_SRC) $(VULKANINTEROP_INC)/vulkaninterop.h $(VULKANINTEROP_GEN)/interop_double_comp_spv.h $(VULKANINTEROP_GEN)/intersect_batch_comp_spv.h
	@mkdir -p $(BUILD_DIR)
	g++ $(CXXFLAGS) -fPIC -shared -std=c++20 -I$(VULKANINTEROP_INC) -I$(VULKANINTEROP_GEN) -I$(CUDA_HOME)/include \
		$(VULKANINTEROP_SRC) -lvulkan -L$(CUDA_HOME)/lib64 -lcudart -o $(VULKANINTEROP_LIB)
endif

# Hardware ray tracing from a CUDA kernel (docs/rtcore/NOTES.md): driver API only, no Vulkan at trace time.
RTCORE_SRC = src/rtcore/rtcore.cpp
RTCORE_INC = src/rtcore
RTCORE_LIB = $(BUILD_DIR)/librtcore.so
ifeq ($(HAVE_CUDA),)
$(RTCORE_LIB): $(RTCORE_INC)/rtcore_stub.cpp $(RTCORE_INC)/rtcore.h
	@mkdir -p $(BUILD_DIR)
	@echo "note: no CUDA at $(CUDA_HOME) -- building rtcore stub"
	g++ $(CXXFLAGS) -fPIC -shared -std=c++20 -I$(RTCORE_INC) $(RTCORE_INC)/rtcore_stub.cpp -o $(RTCORE_LIB)
else
$(RTCORE_LIB): $(RTCORE_SRC) $(RTCORE_INC)/rtcore.h
	@mkdir -p $(BUILD_DIR)
	g++ $(CXXFLAGS) -fPIC -shared -std=c++20 -I$(RTCORE_INC) -I$(CUDA_HOME)/include $(RTCORE_SRC) \
		-L$(CUDA_HOME)/lib64 -lcuda -o $(RTCORE_LIB)
endif

# Hardware ray tracing on Intel Xe2 (src/xert): the driver's acceleration structure builder, Level Zero loaded at run time.
XERT_INC = src/xert
XERT_LIB = $(BUILD_DIR)/libxert.so
ifeq ($(wildcard /usr/include/level_zero/ze_api.h),)
$(XERT_LIB): $(XERT_INC)/xert_stub.c $(XERT_INC)/xert.h
	@mkdir -p $(BUILD_DIR)
	gcc -O2 -Wall -fPIC -shared -I$(XERT_INC) $(XERT_INC)/xert_stub.c -o $(XERT_LIB)
else
$(XERT_LIB): $(XERT_INC)/xert.c $(XERT_INC)/xert.h
	@mkdir -p $(BUILD_DIR)
	gcc -O2 -Wall -fPIC -shared -I$(XERT_INC) $(XERT_INC)/xert.c -ldl -o $(XERT_LIB)
endif

# Curves on the RT hardware through OptiX (src/optixcurves): the programs compiled to OptiX IR and embedded in the library.
OPTIX_HOME ?= /opt/optix
OPTIXCURVES_INC = src/optixcurves
OPTIXCURVES_LIB = $(BUILD_DIR)/liboptixcurves.so
HAVE_OPTIX := $(and $(HAVE_CUDA),$(wildcard $(OPTIX_HOME)/include/optix.h))
ifeq ($(HAVE_OPTIX),)
$(OPTIXCURVES_LIB): $(OPTIXCURVES_INC)/optixcurves_stub.cpp $(OPTIXCURVES_INC)/optixcurves.h
	@mkdir -p $(BUILD_DIR)
	@echo "note: no OptiX SDK at $(OPTIX_HOME) -- building optixcurves stub"
	g++ $(CXXFLAGS) -fPIC -shared -std=c++20 -I$(OPTIXCURVES_INC) $(OPTIXCURVES_INC)/optixcurves_stub.cpp -o $@
else
$(BUILD_DIR)/optixcurves_ir.h: $(OPTIXCURVES_INC)/optixcurves.cu $(OPTIXCURVES_INC)/optixcurves_params.h
	@mkdir -p $(BUILD_DIR)
	$(CUDA_HOME)/bin/nvcc -optix-ir -I$(OPTIX_HOME)/include -I$(OPTIXCURVES_INC) $< -o $(BUILD_DIR)/optixcurves.optixir
	$(CUDA_HOME)/bin/bin2c --name oxc_ir --type char $(BUILD_DIR)/optixcurves.optixir > $@
$(OPTIXCURVES_LIB): $(OPTIXCURVES_INC)/optixcurves.cpp $(OPTIXCURVES_INC)/optixcurves.h $(OPTIXCURVES_INC)/optixcurves_params.h $(BUILD_DIR)/optixcurves_ir.h
	g++ $(CXXFLAGS) -fPIC -shared -std=c++20 -I$(OPTIXCURVES_INC) -I$(BUILD_DIR) -I$(OPTIX_HOME)/include -I$(CUDA_HOME)/include \
		$(OPTIXCURVES_INC)/optixcurves.cpp -L$(CUDA_HOME)/lib64 -lcuda -ldl -o $@
endif

# The kernel librtcore loads: generated from the installed NVIDIA driver (needs a Vulkan ray-query GPU, glslc, zstd,
# nvcc); tests skip when it is absent.
rt-cubin:
	python3 docs/rtcore/exec/build_rt_cubin.py $(BUILD_DIR)/rt_trace.cubin

# Hydra render delegate (usdview, Blender): libgonzales.so with the C API, the USD plugin next to its plugInfo.json
GONZALES_LIB = $(BUILD_DIR)/libgonzales.so
HYDRA_DIR = $(BUILD_DIR)/hydra
hydra: $(HYDRA_DIR)/hdGonzales.so
$(GONZALES_LIB): $(MOJO_SRCS) src/hdgonzales/capi.mojo pyproject.toml $(OIIO_BRIDGE_LIB) $(VIEWER_LIB) $(VULKANRT_LIB) $(VULKANINTEROP_LIB) $(RTCORE_LIB) $(XERT_LIB) $(OPTIXCURVES_LIB) $(NVDB_BRIDGE_LIB)
	$(RELEASE_PREP)
	$(RELEASE_ENV) uv run mojo build --emit shared-lib $(RELEASE_SRC)/hdgonzales/capi.mojo -I $(RELEASE_SRC) -o $@ $(MOJO_BUILD_FLAGS) $(MOJO_LINK_FLAGS) -Xlinker -rpath -Xlinker $(abspath $(BUILD_DIR))
$(HYDRA_DIR)/hdGonzales.so: src/hdgonzales/hdGonzales.cpp src/hdgonzales/gonzales.h src/hdgonzales/plugInfo.json $(GONZALES_LIB)
	@mkdir -p $(HYDRA_DIR)
	cp src/hdgonzales/plugInfo.json $(HYDRA_DIR)/
	g++ -std=c++17 -O2 -fPIC -shared -Wall -Wno-deprecated -Wno-cpp $$(python3-config --includes) \
		-DGONZALES_DATA_DIR=\"$(CURDIR)/src/gonzales/data\" -DMFB_PACKAGE_NAME=hdGonzales -DMFB_ALT_PACKAGE_NAME=hdGonzales \
		src/hdgonzales/hdGonzales.cpp -o $@ -lusd_ms -L$(BUILD_DIR) -lgonzales -Wl,-rpath,$(abspath $(BUILD_DIR))

# gzrecord.so (LD_PRELOAD into Blender, GZ_RECORD=file GZ_LIB=libgonzales.so) records the C API calls of a render;
# gzreplay renders such a recording without the host application
gzreplay: $(BUILD_DIR)/gzreplay $(BUILD_DIR)/libgzrecord.so
$(BUILD_DIR)/gzreplay: src/hdgonzales/gzreplay.c src/hdgonzales/gzrecord.h src/hdgonzales/gonzales.h $(GONZALES_LIB)
	cc -O2 -Wall src/hdgonzales/gzreplay.c -o $@ -L$(BUILD_DIR) -lgonzales -Wl,-rpath,$(abspath $(BUILD_DIR))
$(BUILD_DIR)/libgzrecord.so: src/hdgonzales/gzrecord.c src/hdgonzales/gzrecord.h src/hdgonzales/gonzales.h
	cc -O2 -Wall -fPIC -shared src/hdgonzales/gzrecord.c -o $@ -ldl

# Intel GPU hello world: Mojo kernel -> NVPTX LLVM IR -> SPIR-V -> Level Zero (needs llvm-spirv, spirv-tools, level-zero)
INTEL_DIR = $(BUILD_DIR)/intel
intel-hello:
	@mkdir -p $(INTEL_DIR)
	uv run mojo run Tools/intel/hello_kernel.mojo > $(INTEL_DIR)/hello.ll
	opt -passes=instnamer -S $(INTEL_DIR)/hello.ll -o $(INTEL_DIR)/hello.named.ll
	python3 Tools/intel/nvptx2spirv.py $(INTEL_DIR)/hello.named.ll $(INTEL_DIR)/hello.spir.ll
	llvm-as $(INTEL_DIR)/hello.spir.ll -o $(INTEL_DIR)/hello.bc
	llvm-spirv --spirv-max-version=1.2 $(INTEL_DIR)/hello.bc -o $(INTEL_DIR)/hello.spv
	spirv-val --target-env opencl2.2 $(INTEL_DIR)/hello.spv
	gcc -O2 -Wall Tools/intel/hello_ze.c -lze_loader -o $(INTEL_DIR)/hello_ze
	$(INTEL_DIR)/hello_ze $(INTEL_DIR)/hello.spv

ifdef GITHUB_ACTIONS
MOJO_BUILD_FLAGS = --target-accelerator sm_89 --target-cpu x86-64-v3
else
MOJO_BUILD_FLAGS = --target-accelerator sm_86
endif
RELEASE_SRC = src
MOJO_LINK_FLAGS = -Xlinker -L$(BUILD_DIR) -Xlinker -loiiobridge -Xlinker -lvulkanviewer \
                  -Xlinker -lvulkanrt -Xlinker -lvulkaninterop -Xlinker -lrtcore -Xlinker -lxert -Xlinker -loptixcurves -Xlinker -lnvdbbridge \
                  -Xlinker -rpath -Xlinker $(BUILD_DIR) -Xlinker -lm

$(GONZALES): $(MOJO_SRCS) pyproject.toml $(OIIO_BRIDGE_LIB) $(VIEWER_LIB) $(VULKANRT_LIB) $(VULKANINTEROP_LIB) $(RTCORE_LIB) $(XERT_LIB) $(OPTIXCURVES_LIB) $(NVDB_BRIDGE_LIB)
	@mkdir -p $(BUILD_DIR)
	python3 Tools/gen_kernel_list.py
	$(RELEASE_PREP)
	$(RELEASE_ENV) uv run mojo build $(RELEASE_SRC)/gonzales/__init__.mojo -I $(RELEASE_SRC) -o $(GONZALES) $(MOJO_BUILD_FLAGS) $(MOJO_LINK_FLAGS)

# Standalone clean-room port of the reference renderer's single-scatter SMS
# estimator (Tools/sms_mitsuba_ref.mojo) -- a self-contained cross-check for
# gonzales's own SMS, not part of the renderer. See that file's header.
# Differential harness for the NanoVDB accessor port: runs the Mojo
# accessor and NanoVDB's own C++ one over the same blob and compares.
nvdb_diff: $(MOJO_SRCS) $(OIIO_BRIDGE_LIB) $(VIEWER_LIB) $(VULKANRT_LIB) $(VULKANINTEROP_LIB) $(NVDB_BRIDGE_LIB) Tools/nvdb_diff.mojo
	uv run mojo build Tools/nvdb_diff.mojo -I src -o $(BUILD_DIR)/nvdb_diff $(MOJO_LINK_FLAGS)

# Runs OUR a-trous denoiser on buffers from another renderer, so the gallery's
# pbrt reference can get the same treatment as the gonzales columns instead of
# being shown raw next to denoised images. See Tools/denoise_buffers.mojo.
denoise_buffers: $(MOJO_SRCS) $(OIIO_BRIDGE_LIB) $(VIEWER_LIB) $(VULKANRT_LIB) $(VULKANINTEROP_LIB) $(NVDB_BRIDGE_LIB) Tools/denoise_buffers.mojo
	@mkdir -p $(BUILD_DIR)
	uv run mojo build Tools/denoise_buffers.mojo -I src -o $(BUILD_DIR)/denoise_buffers $(MOJO_LINK_FLAGS)

# What a scene holds and how many bytes each part takes in memory. See Tools/scene_stats.mojo.
scene_stats: $(MOJO_SRCS) $(OIIO_BRIDGE_LIB) $(VIEWER_LIB) $(VULKANRT_LIB) $(VULKANINTEROP_LIB) $(NVDB_BRIDGE_LIB) Tools/scene_stats.mojo
	@mkdir -p $(BUILD_DIR)
	uv run mojo build Tools/scene_stats.mojo -I src -o $(BUILD_DIR)/scene_stats $(MOJO_LINK_FLAGS)

sms_mitsuba_ref: $(OIIO_BRIDGE_LIB) $(VIEWER_LIB) $(VULKANRT_LIB) $(VULKANINTEROP_LIB) Tools/sms_mitsuba_ref.mojo
	@mkdir -p $(BUILD_DIR)
	uv run mojo build Tools/sms_mitsuba_ref.mojo -I src -o $(BUILD_DIR)/sms_mitsuba_ref $(MOJO_LINK_FLAGS)

r: release
release: $(GONZALES)
# Fast debug build from a copy of src/ without inline hints: ~3 min instead of ~10, and GPU kernels compile in minutes.
DEV_SRC = $(BUILD_DIR)/dev-src
dev: $(MOJO_SRCS) pyproject.toml $(OIIO_BRIDGE_LIB) $(VIEWER_LIB) $(VULKANRT_LIB) $(VULKANINTEROP_LIB) $(RTCORE_LIB) $(XERT_LIB) $(OPTIXCURVES_LIB) $(NVDB_BRIDGE_LIB)
	@mkdir -p $(DEV_SRC) && rsync -a --delete src/ $(DEV_SRC)/
	@grep -rlE '^\s*@(always_inline|no_inline)' $(DEV_SRC) | xargs -r sed -i -E '/^\s*@(always_inline|no_inline)(\s|$$)/d'
	$(if $(INTEL),$(call PORT_SRC,$(DEV_SRC)))
	$(RELEASE_ENV) uv run mojo build $(DEV_SRC)/gonzales/__init__.mojo -I $(DEV_SRC) -o $(BUILD_DIR)/gonzales_dev -D GZ_DEV=1 $(MOJO_BUILD_FLAGS) $(MOJO_LINK_FLAGS)
# AMD RX 6800 (gfx1030): without CUDA the RT-core and interop bridges build as stubs
release-amd:
	$(MAKE) release BUILD_DIR=build-amd CUDA_HOME=/nonexistent MOJO_BUILD_FLAGS="--target-accelerator gfx1030"
d: debug
debug: $(GONZALES)
t: test
td: test_debug
test_debug: debug
	@$(RUN_DEBUG)
tr: test_release
test_release: release
	@$(RUN_RELEASE)

# libFuzzer on the pbrt parser: Mojo emits bitcode, clang instruments it, asan_alloc.c shows ASan Mojo's heap.
# FUZZ=fuzz_forms checks exact values, FUZZ=fuzz_scene takes whole scene files; FUZZ_SECS to run longer.
FUZZ ?= fuzz_params
FUZZ_SECS ?= 60
FUZZ_RT ?= $(shell find .venv $(UV_PROJECT_ENVIRONMENT) $(MODULAR_DERIVED_PATH) -name libKGENCompilerRTShared.so -printf "%h\n" -quit 2>/dev/null)
fuzz: $(OIIO_BRIDGE_LIB) $(NVDB_BRIDGE_LIB)
	@mkdir -p $(BUILD_DIR)/fuzz/$(FUZZ)
	uv run mojo build --emit llvm-bitcode Tests/fuzz/$(FUZZ).mojo -I src -o $(BUILD_DIR)/fuzz/$(FUZZ).bc
	clang -w -fsanitize=fuzzer,address -O1 -g -x ir $(BUILD_DIR)/fuzz/$(FUZZ).bc -x c Tests/fuzz/asan_alloc.c -x none -L$(FUZZ_RT) -lKGENCompilerRTShared -Wl,-rpath,$(FUZZ_RT) -L$(BUILD_DIR) -loiiobridge -lnvdbbridge -Wl,-rpath,$(abspath $(BUILD_DIR)) -lm -o $(BUILD_DIR)/fuzz/$(FUZZ).bin
	cd $(BUILD_DIR)/fuzz && ASAN_OPTIONS=detect_leaks=0 ./$(FUZZ).bin $(FUZZ) $(CURDIR)/Tests/fuzz/corpus -dict=$(CURDIR)/Tests/fuzz/pbrt_scene.dict -max_len=16384 -max_total_time=$(FUZZ_SECS) -jobs=$(shell nproc) -workers=$(shell nproc) -artifact_prefix=./ -timeout=10 -rss_limit_mb=3000 -close_fd_mask=1

# Unit tests (std.testing.TestSuite) for pure functions — separate from the
# scene-render smoke tests above. Each file under Tests/unit/ is its own
# `mojo run` invocation (TestSuite.discover_tests[__functions_in_module()]).
UNIT_TEST_SRCS := $(shell find Tests/unit -name "test_*.mojo" | sort)

# These instantiate GPU kernels at COMPILE time (DeviceContext /
# vulkaninterop entry points), so on a machine without the CUDA toolkit they
# fail with "function instantiation failed" before any of their own
# has_accelerator() runtime guards can print "SKIP: no GPU". That is a
# build-environment limit, not a test failure -- the same one that made the
# renderer itself unbuildable without CUDA (see HAVE_CUDA above) -- so drop
# them from the suite when there is no toolkit to build them against. Every
# other GPU-touching test (test_vulkanrt_*, test_gpu_scene_upload) compiles
# fine and skips at runtime, so they stay in.
GPU_ONLY_TEST_SRCS := Tests/unit/gpu/test_gpu.mojo \
                      Tests/unit/gpu/test_displacement_gpu.mojo \
                      Tests/unit/gpu/test_shadow_media_gpu.mojo \
                      Tests/unit/gpu/test_ptex_tiles_gpu.mojo \
                      Tests/unit/gpu/test_unet_gpu.mojo \
                      Tests/unit/scene/accel/test_gpu_bvh.mojo \
                      Tests/unit/scene/accel/test_vulkaninterop.mojo \
                      Tests/unit/scene/accel/test_vulkaninterop_rt.mojo \
                      Tests/unit/scene/accel/test_rtcore.mojo \
                      Tests/unit/scene/accel/test_xert.mojo
# Intel Arc (xe driver, no NVIDIA driver): the released Mojo has no Intel target, so tests build with
# the source-built HAL Mojo, from a copy of src/ that imports _nvidia_cuda from its new place.
HAL_ROOT ?= /mnt/storage/gonzales_cache/mojo-src-hal
# The plugin toolchain loads its compiler plugin and exports CUDA from max.gpu.host; the HAL one keeps it in _legacy
INTEL_COMPILER_PLUGIN := $(firstword $(wildcard $(HAL_ROOT)/lib/plugins/*CompilerPlugin.so))
# The driver plugin and the target: the Level Zero plugin by default, GZ_BACKEND=opencl for Modular's OpenCL plugin
GZ_BACKEND ?= intel
GZ_ACCEL = $(if $(filter opencl,$(GZ_BACKEND)),opencl:bmg-g21,intel:xe2)
GZ_DRIVER = $(if $(filter opencl,$(GZ_BACKEND)),opencl@$(HAL_ROOT)/lib/plugins/OpenCLDriverPlugin.so,level_zero@$(HAL_ROOT)/lib/plugins/LevelZeroPlugin.so)
CUDA_PORT_MODULE := $(if $(INTEL_COMPILER_PLUGIN),max.gpu.host,max.gpu.host._legacy._nvidia_cuda)
HAL_ENV = . $(HAL_ROOT)/env.sh && $(if $(INTEL_COMPILER_PLUGIN),export MODULAR_COMPILER_PLUGINS=$(INTEL_COMPILER_PLUGIN) &&)
# Patched IGC until intel/intel-graphics-compiler#463 reaches the installed package
IGC_FIX_LIB ?= $(HOME)/src/igc-ws/build/IGC/Release
ifeq ($(wildcard /proc/driver/nvidia),)
ifneq ($(shell grep -ls '^DRIVER=xe$$' /sys/class/drm/card*/device/uevent 2>/dev/null),)
INTEL := 1
endif
endif
ifdef INTEL
UNIT_TEST_SRCS := $(filter-out Tests/unit/scene/accel/test_vulkaninterop.mojo Tests/unit/scene/accel/test_vulkaninterop_rt.mojo \
                               Tests/unit/scene/accel/test_rtcore.mojo,$(UNIT_TEST_SRCS))
UNIT_TEST_DEPS := unittest-intel-src
RELEASE_PREP = @$(MAKE) --no-print-directory unittest-intel-src
RELEASE_ENV = $(HAL_ENV)
RELEASE_SRC = $(BUILD_DIR)/intel-src
MOJO_BUILD_FLAGS = --target-accelerator $(GZ_ACCEL)
UNIT_TEST_RUN = $(HAL_ENV) \
    MODULAR_DRIVER_PLUGINS="$(GZ_DRIVER);cpu@$(HAL_ROOT)/lib/plugins/CPUPlugin.so" \
    LD_LIBRARY_PATH=$(IGC_FIX_LIB):$$LD_LIBRARY_PATH \
    uv run mojo run --target-accelerator $(GZ_ACCEL) -I $(BUILD_DIR)/intel-src
else ifeq ($(HAVE_CUDA),)
ifdef AMD
UNIT_TEST_SRCS := $(filter-out $(filter-out Tests/unit/gpu/test_gpu.mojo,$(GPU_ONLY_TEST_SRCS)),$(UNIT_TEST_SRCS))
else
UNIT_TEST_SRCS := $(filter-out $(GPU_ONLY_TEST_SRCS),$(UNIT_TEST_SRCS))
endif
endif
UNIT_TEST_RUN ?= uv run mojo run -I src
# Integration smoke test: render one tiny image per integrator/backend and
# assert each is openable, finite and non-black. Unit tests cover pure
# functions and cannot notice that a whole MODE has stopped working --
# --gpu --vcm crashed with CUDA_ERROR_ILLEGAL_ADDRESS from the Modular
# 26.5.0 upgrade until it was found months later, with every unit test
# passing throughout. The --gpu --vcm fix is also a codegen perturbation
# rather than a root-cause fix, so it specifically needs a guard.
# GPU rows only run where there is a CUDA toolkit to build them.
SMOKE_SCENE := Scenes/cornell-box.pbrt
SMOKE_ARGS  := --no-denoise --spp 4 --resolution 32x32 --seed 1
SMOKE_MODES := cpu-pt:  cpu-vcm:--vcm cpu-sppm:--sppm
ifneq ($(HAVE_CUDA),)
SMOKE_MODES += gpu-pt:--gpu gpu-vcm:--gpu\ --vcm gpu-vcm-wf:--gpu\ --vcm\ --vcm-wavefront gpu-sppm:--gpu\ --sppm
endif
# ── causticstest ──────────────────────────────────────────────────────────────
# The smoketest above asserts a per-mode MEAN, which structurally CANNOT catch
# a missing caustic: volumetric-caustic rendered as an unlit box with no fog,
# no sphere and no beam still has a perfectly plausible nonzero mean, and
# cornell-box (the smoke scene) contains no participating media and no
# analytic sphere at all. That is precisely how SPPM shipped for a long time
# producing neither, unnoticed.
#
# So caustic PRESENCE gets its own target, on the scenes that actually have
# one, using the scale-free row-median metric in
# Scenes/caustic_presence_check.py (absolute error cannot answer "is the
# caustic there" -- the Tungsten references sit at a different scene-conversion
# scale, and real pbrt-v4 is equally "off" against them).
#
# Not folded into `make smoketest`: this needs the reference's native 1024**2
# (the metric's trajectory is in absolute reference pixels) and takes ~1 min,
# against a smoketest measured in seconds. Run it after touching SPPM,
# participating media, dielectrics, or analytic-sphere traversal.
#
# CAUSTIC_REF_DIR defaults to the bitterli corpus; override if it lives
# elsewhere. Scenes are skipped (not failed) when the corpus is absent, so
# this stays runnable on a machine without it.
#
# Threshold: this fails only on the harness's ABSENT verdict, deliberately
# NOT on its stricter "CAUSTIC PRESENT" (> 2.0). Measured on volumetric-
# caustic at this budget the score sits at 1.99-2.11 run to run, straddling
# 2.0, while the pre-fix broken renderer scored 1.05 and the reference scores
# 5.53. So ABSENT cleanly separates working from broken, and gating on
# PRESENT would be flaky. That 2.0-vs-5.5 gap is itself real and unclosed:
# gonzales's beam is present but materially less concentrated than the
# reference's, and raising passes/photons does not move it (2.03 at 8 passes,
# 2.06 at 16, 2.11 at 32) -- so it is a systematic difference, not noise.
CAUSTIC_REF_DIR ?= $(HOME)/src/bitterli
# Renders on the GPU, like every other check here. It could not until
# 2026-09-18: SPPM's volume photon gather was dead on the GPU (it read the
# medium table from a kernel whose descriptor carries a dangling one), so the
# volumetric caustic simply did not exist there -- GPU beam excess 0.96
# (ABSENT) against CPU's 2.20 (PRESENT). With that fixed the GPU scores 2.25,
# so the one check in this repo that looks for a FEATURE rather than an energy
# level now covers the backend everything actually renders with.
CAUSTIC_PASSES  ?= 8
CAUSTIC_PHOTONS ?= 100000
# Scenes whose answer is ARITHMETIC, checked against it. Unlike smoketest
# (pinned values) and causticstest (a feature's presence), a disagreement here
# is a defect rather than drift, because nothing the renderer produced was used
# to decide what "right" means. Needs a GPU like every other render test.
analytic: analytictest
analytictest: release
ifeq ($(HAVE_CUDA),)
	@echo "skip analytictest (no CUDA toolkit -- render tests are GPU-only)"
else
	@python3 Scripts/analytic_check.py
endif

caustics: causticstest
causticstest: release
	@rc=0; \
	vc="$(CAUSTIC_REF_DIR)/volumetric-caustic/pbrt"; \
	if [ ! -f "$$vc/scene-v4.pbrt" ]; then \
		echo "skip volumetric-caustic (no corpus at $$vc)"; \
	else \
		sed 's/volumetric-caustic\.png/caustictest-vc.exr/' "$$vc/scene-v4.pbrt" > build/caustictest-vc.pbrt; \
		rm -f caustictest-vc.exr; \
		./build/gonzales --gpu --sppm --sppm-passes $(CAUSTIC_PASSES) --sppm-photons $(CAUSTIC_PHOTONS) \
			build/caustictest-vc.pbrt > build/caustictest-vc.log 2>&1 || true; \
		if [ ! -f caustictest-vc.exr ]; then \
			echo "FAIL volumetric-caustic: no output written"; rc=1; \
		else \
			python3 Scenes/caustic_presence_check.py "$$vc/TungstenRender.exr" caustictest-vc.exr \
				| tee build/caustictest-vc.txt; \
			if grep -q "caustictest-vc.exr.*ABSENT" build/caustictest-vc.txt; then \
				echo "FAIL volumetric-caustic: caustic ABSENT"; rc=1; \
			else \
				echo "  ok   volumetric-caustic"; \
			fi; \
		fi; \
		rm -f caustictest-vc.exr; \
	fi; \
	if [ $$rc -ne 0 ]; then echo "causticstest FAILED"; else echo "causticstest passed"; fi; \
	exit $$rc

smoke: smoketest
smoketest: release
	@rc=0; \
	for entry in $(SMOKE_MODES); do \
		label=$${entry%%:*}; flags=$$(echo "$${entry#*:}" | tr '\\' ' '); \
		rm -f cornell-box.exr; \
		if ! ./build/gonzales $(SMOKE_ARGS) $$flags $(SMOKE_SCENE) > build/smoke-$$label.log 2>&1; then \
			echo "FAIL $$label: renderer exited non-zero"; \
			tail -3 build/smoke-$$label.log | sed 's/^/       /'; \
			rc=1; continue; \
		fi; \
		python3 Scripts/check_render.py "$$label" cornell-box.exr || rc=1; \
	done; \
	rm -f cornell-box.exr; \
	if [ -n "$(HAVE_CUDA)" ]; then python3 Scripts/smoke_matrix.py || rc=1; fi; \
	if [ $$rc -ne 0 ]; then echo "smoketest FAILED"; else echo "smoketest passed"; fi; \
	exit $$rc

ut: unittest
# Rewrite the _nvidia_cuda imports in a copy for the HAL Mojo, so the working tree stays untouched
PORT_SRC = @grep -rl 'max.gpu.host._nvidia_cuda' $(1) | xargs -r sed -i 's/max\.gpu\.host\._nvidia_cuda/$(CUDA_PORT_MODULE)/'
unittest-intel-src:
	@mkdir -p $(BUILD_DIR)/intel-src && rsync -a --delete src/ $(BUILD_DIR)/intel-src/
	$(call PORT_SRC,$(BUILD_DIR)/intel-src)
# Fills the driver's kernel cache, one process per kernel, WARM_JOBS at a time (IGC peaks near 13 GB).
# The plugin toolchain compiles without loading the kernels, so it takes no VRAM and can run beside a render.
WARM_JOBS ?= 4
warm-kernels: $(GONZALES)
	@n=$$(grep -c 'ctx.compile_function' src/gonzales/app/kernel_list.mojo); t=$$(date +%s); \
	$(HAL_ENV) export MODULAR_L0_COMPILE_ONLY=1 LD_LIBRARY_PATH=$(IGC_FIX_LIB):$(BUILD_DIR):$$LD_LIBRARY_PATH \
	    MODULAR_DRIVER_PLUGINS="$(GZ_DRIVER);cpu@$(HAL_ROOT)/lib/plugins/CPUPlugin.so" && \
	seq 0 $$((n - 1)) | xargs -P $(WARM_JOBS) -I{} sh -c '$(GONZALES) --compile-kernels={}/'$$n' > /dev/null 2>&1'; \
	echo "warm-kernels: $$n kernels in $$(( $$(date +%s) - t )) s"
# On the AMD card: test_gpu stays in; the CUDA interop and RT-core tests only have stubs there
unittest-amd:
	$(MAKE) unittest AMD=1 BUILD_DIR=build-amd CUDA_HOME=/nonexistent
# Depends on the OIIO/viewer bridge libs (not the full $(GONZALES) binary)
# because a few tests (e.g. test_gpu_scene_upload.mojo) compile real code
# from pbrt_parser.mojo/shading.mojo that references their C symbols
# (load_texture_rgb, texture, ...) even on a code path that never executes
# them — the JIT still needs the symbols resolvable at link time.
#
# Each file is already an independent `mojo run` process (TestSuite has no
# built-in parallel-execution mode -- checked the actual stdlib source,
# suite.mojo's run() is sequential in-process). Runs all files concurrently,
# bounded by nproc, instead of one at a time: log each to its own file, wait
# for all, then replay the logs back in the original file order so output
# stays readable/deterministic despite running out of order. Fails if any
# file failed (checked after all finish, not fail-fast, so a run tells you
# everything that broke in one pass).
unittest: $(OIIO_BRIDGE_LIB) $(VIEWER_LIB) $(VULKANRT_LIB) $(VULKANINTEROP_LIB) $(RTCORE_LIB) $(XERT_LIB) $(OPTIXCURVES_LIB) $(UNIT_TEST_DEPS)
	@python3 -I Tests/check_layers.py
	@rm -rf build/unittest-logs && mkdir -p build/unittest-logs
	@i=0; \
	for f in $(UNIT_TEST_SRCS); do \
		i=$$((i+1)); \
		echo "$$f" >> build/unittest-logs/order.txt; \
		( $(UNIT_TEST_RUN) -I Tests/unit $(subst -Xlinker -lm,,$(MOJO_LINK_FLAGS)) "$$f" > build/unittest-logs/$$i.log 2>&1; \
		  echo $$? > build/unittest-logs/$$i.exit ) & \
		while [ $$(jobs -pr | wc -l) -ge $$(nproc) ]; do sleep 0.2; done; \
	done; \
	wait; \
	fail=0; i=0; \
	while IFS= read -r f; do \
		i=$$((i+1)); \
		echo "=== $$f ==="; \
		cat build/unittest-logs/$$i.log; \
		[ "$$(cat build/unittest-logs/$$i.exit)" = "0" ] || fail=1; \
		if ! grep -Eq "[1-9][0-9]* tests run" build/unittest-logs/$$i.log; then \
			echo "FAIL $$f: ran no tests (exit 0 alone cannot tell a file whose main never runs its suite)"; \
			fail=1; \
		fi; \
	done < build/unittest-logs/order.txt; \
	exit $$fail

# GPU profiling with Nsight Compute (needs nsight-compute + admin perf-counter
# access). `sudo -E` preserves the env so the Mojo runtime libs load. Profiles
# the hot kernels (traverse/shade) on cornell-box; import the report with:
#   ncu --import build/gonzales.ncu-rep --page details
PROFILE_SCENE ?= Scenes/cornell-box.pbrt
profile: release
	sudo -E ncu --set basic --launch-count 8 -o build/gonzales -f \
		$(GONZALES) --gpu $(PROFILE_SCENE)
# Profile just the shade kernel (registers/occupancy/duration):
profile-shade: release
	sudo -E ncu --set basic --kernel-name "regex:shade_nee" --launch-count 2 \
		-o build/gonzales_shade -f $(GONZALES) --gpu $(PROFILE_SCENE)
	@sudo -E ncu --import build/gonzales_shade.ncu-rep --page details 2>/dev/null \
		| grep -iE "Registers Per Thread|Achieved Occupancy|Duration|Memory Throughput|Compute"

tags:
	ctags -R src
	


c: clean
clean:
	@rm -rf $(BUILD_DIR)
	@rm -f cornell-box.png cornell-box.exr cornell-box.hpm cornell-box.tiff tags

ca: clean_all
clean_all: clean
	@rm -rf flame.svg perf.data perf.data.old

clean-gh-runs:
	gh run list --limit 200 --json databaseId --jq '.[8:] | .[].databaseId' | xargs -I {} gh run delete {}


CONVERT = magick 
DENOISE = oidnDenoise
vn: view_denoised
view_denoised:
	$(CONVERT) -type truecolor -endian LSB $(IMAGE) $(PFM)
	#$(CONVERT) -type truecolor -endian LSB albedo.exr albedo.pfm
	#$(CONVERT) -type truecolor -endian LSB normal.exr normal.pfm
	#$(DENOISE) -hdr $(PFM) -alb albedo.pfm -nrm normal.pfm -o denoised.albnrm.pfm
	$(DENOISE) -hdr $(PFM) -o denoised.pfm
	#gimp denoised.albnrm.pfm
	gimp denoised.pfm

v: view

define SELECT_SCENE
	@read -p "Render Scenes/cornell-box.pbrt? [Y/n] " ans; \
	if [ -z "$$ans" ] || [ "$$ans" = "y" ] || [ "$$ans" = "Y" ]; then \
		SCENE="Scenes/cornell-box.pbrt"; \
		IMAGE="cornell-box.exr"; \
	else \
		echo "Select pbrt-v4 scene:"; \
		echo " 1) barcelona-pavilion (default)"; \
		echo " 2) bistro"; \
		echo " 3) contemporary-bathroom"; \
		echo " 4) crown"; \
		echo " 5) hair"; \
		echo " 6) killeroos"; \
		echo " 7) kroken"; \
		echo " 8) landscape"; \
		echo " 9) lte-orb"; \
		echo "10) pbrt-book"; \
		echo "11) sanmiguel"; \
		echo "12) smoke-plume"; \
		echo "13) sportscar"; \
		echo "14) sssdragon"; \
		echo "15) transparent-machines"; \
		echo "16) villa"; \
		echo "17) watercolor"; \
		echo "18) zero-day"; \
		read -p "Enter number [1]: " choice; \
		case "$$choice" in \
			""|1) SCENE="$(PBRT_SCENES_DIR)/barcelona-pavilion/pavilion-day.pbrt"; IMAGE="pavilion-day.exr" ;; \
			2)    SCENE="$(PBRT_SCENES_DIR)/bistro/bistro_boulangerie.pbrt"; IMAGE="bistro_boulangerie.exr" ;; \
			3)    SCENE="$(PBRT_SCENES_DIR)/contemporary-bathroom/contemporary-bathroom.pbrt"; IMAGE="contemporary-bathroom.exr" ;; \
			4)    SCENE="$(PBRT_SCENES_DIR)/crown/crown.pbrt"; IMAGE="crown.exr" ;; \
			5)    SCENE="$(PBRT_SCENES_DIR)/hair/hair-actual-bsdf.pbrt"; IMAGE="hair-actual-bsdf.exr" ;; \
			6)    SCENE="$(PBRT_SCENES_DIR)/killeroos/killeroo-simple.pbrt"; IMAGE="killeroo-simple.exr" ;; \
			7)    SCENE="$(PBRT_SCENES_DIR)/kroken/camera-1.pbrt"; IMAGE="camera-1.exr" ;; \
			8)    SCENE="$(PBRT_SCENES_DIR)/landscape/view-0.pbrt"; IMAGE="view-0.exr" ;; \
			9)    SCENE="$(PBRT_SCENES_DIR)/lte-orb/lte-orb-silver.pbrt"; IMAGE="lte-orb-silver.exr" ;; \
			10)   SCENE="$(PBRT_SCENES_DIR)/pbrt-book/book.pbrt"; IMAGE="book.exr" ;; \
			11)   SCENE="$(PBRT_SCENES_DIR)/sanmiguel/sanmiguel-courtyard-second.pbrt"; IMAGE="sanmiguel-courtyard-second.exr" ;; \
			12)   SCENE="$(PBRT_SCENES_DIR)/smoke-plume/plume.pbrt"; IMAGE="plume.exr" ;; \
			13)   SCENE="$(PBRT_SCENES_DIR)/sportscar/sportscar-area-lights.pbrt"; IMAGE="sportscar-area-lights.exr" ;; \
			14)   SCENE="$(PBRT_SCENES_DIR)/sssdragon/dragon_10.pbrt"; IMAGE="dragon_10.exr" ;; \
			15)   SCENE="$(PBRT_SCENES_DIR)/transparent-machines/frame1266.pbrt"; IMAGE="frame1266.exr" ;; \
			16)   SCENE="$(PBRT_SCENES_DIR)/villa/villa-daylight.pbrt"; IMAGE="villa-daylight.exr" ;; \
			17)   SCENE="$(PBRT_SCENES_DIR)/watercolor/camera-1.pbrt"; IMAGE="camera-1.exr" ;; \
			18)   SCENE="$(PBRT_SCENES_DIR)/zero-day/frame120.pbrt"; IMAGE="frame120.exr" ;; \
			*)    echo "Invalid choice."; exit 1 ;; \
		esac; \
	fi
endef

vr: view_release
view_release: release
	$(SELECT_SCENE); \
	read -p "Run with Gonzales or PBRT? (g/p) [g]: " engine; \
	if [ "$$engine" = "p" ] || [ "$$engine" = "P" ]; then \
		$(PBRT) $(PBRT_OPTIONS) "$$SCENE"; \
	else \
		$(GONZALES_RELEASE) $(OPTIONS) "$$SCENE"; \
	fi; \
	$(VIEWER) "$$IMAGE"

vrg: view_release_gpu
view_release_gpu: release
	$(SELECT_SCENE); \
	read -p "Run with Gonzales or PBRT on GPU? (g/p) [g]: " engine; \
	if [ "$$engine" = "p" ] || [ "$$engine" = "P" ]; then \
		$(PBRT) $(PBRT_OPTIONS) --gpu "$$SCENE"; \
	else \
		$(GONZALES_RELEASE) $(OPTIONS) --gpu "$$SCENE"; \
	fi; \
	$(VIEWER) "$$IMAGE"

vir: view_interactive_release
view_interactive_release: release
	$(SELECT_SCENE); \
	$(GONZALES_RELEASE) --interactive $(OPTIONS) "$$SCENE"

virg: view_interactive_release_gpu
view_interactive_release_gpu: release
	$(SELECT_SCENE); \
	$(GONZALES_RELEASE) --interactive --gpu $(OPTIONS) "$$SCENE"

vd: debug
	$(SELECT_SCENE); \
	read -p "Run with Gonzales or PBRT? (g/p) [g]: " engine; \
	if [ "$$engine" = "p" ] || [ "$$engine" = "P" ]; then \
		$(PBRT) $(PBRT_OPTIONS) "$$SCENE"; \
	else \
		$(GONZALES_DEBUG) $(OPTIONS) "$$SCENE"; \
	fi; \
	$(VIEWER) "$$IMAGE"
vp: view_pbrt
view_pbrt: test_pbrt
	@$(VIEWER) $(IMAGE_PBRT)
tp: test_pbrt
test_pbrt:
	$(PBRT) $(PBRT_OPTIONS) $(SCENE)

FILES=$(shell find src -name \*.mojo -o -name \*.h -o -name \*.cc | wc -l)
LINES=$(shell wc -l $$(find src -name \*.mojo -o -name \*.h -o -name \*.cc) | tail -n1 | awk '{ print $$1 }')
wc:
	@echo "Mojo:  $$(find src -name '*.mojo' | xargs wc -l 2>/dev/null | tail -1 | awk '{print $$1}') lines"
	@echo "C++:   $$(find src -name '*.cc' -o -name '*.cpp' -o -name '*.h' | xargs wc -l 2>/dev/null | tail -1 | awk '{print $$1}') lines"

# To be able to use perf the following has to be done:
# sudo sysctl -w kernel.perf_event_paranoid=0
# sudo sh -c " echo 0 > /proc/sys/kernel/kptr_restrict"
PERF_RECORD_OPTIONS = -g --freq=47 --call-graph dwarf
PERF_REPORT_OPTIONS = --no-children --percent-limit 1
p: perf
perf: release
	$(SELECT_SCENE); \
	sudo perf record $(PERF_RECORD_OPTIONS) -- $(GONZALES_RELEASE) $(OPTIONS) "$$SCENE"; \
	sudo chown gonsolo perf.data; \
	perf report $(PERF_REPORT_OPTIONS)
pr: perf_report
perf_report:
	perf report $(PERF_REPORT_OPTIONS)

# Check for memory leaks
leak:
	valgrind --gen-suppressions=yes --leak-check=full $(GONZALES) $(OPTIONS) $(SCENE)

# Check memory usage
MASSIF_OUT=massif.out.gonzales
memcheck: release
	echo $(GONZALES_RELEASE) $(OPTIONS) $(SCENE)
	valgrind --massif-out-file=$(MASSIF_OUT) --tool=massif $(GONZALES_RELEASE) $(OPTIONS) $(SCENE)
	massif-visualizer $(MASSIF_OUT)

# Record memory while rendering with:
# while true; do ps aux|grep gonzales|grep -Ev grep|awk '{print $5}' >> gonzales_memory; sleep 5; done

flame:
	perf script | stackcollapse-perf.pl | flamegraph.pl --width 10000 --height 48 > flame.svg
	eog -f flame.svg

format:
	@clang-format -i $(shell find src -name \*.h -o -name \*.cc)
codespell:
	codespell -L inout src
lldb:
	$(LLDB) $(GONZALES) -- $(SINGLERAY) $(SCENE)

heaptrack:
	heaptrack $(GONZALES_RELEASE) $(SCENE)

gonzales.perfscript: perf.data
	perf script > gonzales.perfscript
open_trace_in_ui:
	curl -OL https://github.com/google/perfetto/raw/main/tools/open_trace_in_ui
perfetto: gonzales.perfscript open_trace_in_ui
	python open_trace_in_ui -i $<

# ── Book build ──────────────────────────────────────────────────────────────
# Usage:
#   make book          — render Markdown with live code snippets inlined
#   make book-html     — also produce HTML via Pandoc (needs: sudo apt install pandoc)
#   make book-watch    — live-rebuild on source/doc changes (needs: pip install watchdog)

book:
	python3 docs/build_book.py
	@echo "Book written to docs/book/"

book-html:
	python3 docs/build_book.py --html
	@echo "HTML book written to docs/book/*.html"

book-watch:
	python3 docs/build_book.py --watch --html

WALL_SCENE = wall.pbrt
WALL_IMAGE = pavilion-wall.exr
WALL_IMAGE_GONZALES = wall-gonzales.exr
WALL_IMAGE_PBRT = wall-pbrt.exr

tw: test_wall
test_wall: debug
	@ $(GONZALES_DEBUG) $(OPTIONS) $(WALL_SCENE)
	@mv $(WALL_IMAGE) $(WALL_IMAGE_GONZALES)

twp: test_wall_pbrt
test_wall_pbrt:
	$(PBRT) $(PBRT_OPTIONS) $(WALL_SCENE)
	@mv $(WALL_IMAGE) $(WALL_IMAGE_PBRT)

cw: compare_wall
compare_wall: test_wall test_wall_pbrt
	python3 Scripts/compare_exr.py $(WALL_IMAGE_GONZALES) $(WALL_IMAGE_PBRT)


