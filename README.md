[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Build](https://github.com/gonsolo/gonzales/actions/workflows/main.yml/badge.svg)](https://github.com/gonsolo/gonzales/actions/workflows/main.yml)
[![Test](https://github.com/gonsolo/gonzales/actions/workflows/test.yml/badge.svg)](https://github.com/gonsolo/gonzales/actions/workflows/test.yml)
[![Book](https://github.com/gonsolo/gonzales/actions/workflows/book.yaml/badge.svg)](https://github.com/gonsolo/gonzales/actions/workflows/book.yaml)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/4672/badge?v=1)](https://www.bestpractices.dev/projects/4672)

# Gonzales — Physically Based Renderer

A spectral Monte Carlo renderer written in **Mojo**, designed
for high-end light transport simulation. Gonzales renders complex scenes —
including Disney's Moana Island, all 32 Bitterli benchmark scenes and a 65-scene
pbrt/Bitterli corpus — with path tracing, SPPM, BDPT and VCM on the CPU and on
NVIDIA and Intel GPUs, plus its own learned and à-trous wavelet denoisers.

📖 Read the [Gonzales Book](https://gonsolo.github.io/gonzales/) for detailed
documentation with annotated source code.

[![The whole Moana island on an RTX 3060](https://img.youtube.com/vi/dMYG1hy7kVY/maxresdefault.jpg)](https://youtu.be/dMYG1hy7kVY)

*The whole Moana island, interactive and fullscreen on an RTX 3060 with 12 GB ([video](https://youtu.be/dMYG1hy7kVY)).*

## Gallery

Benedikt Bitterli's scenes:

![Bitterli's scenes rendered with Gonzales](Images/gallery-bitterli.jpg)

The pbrt-v4 scenes:

![The pbrt-v4 scenes rendered with Gonzales](Images/gallery-pbrt.jpg)

*All rendered on an Intel Arc B580. The pbrt-v4 scenes and Bitterli's bathrooms,
bedroom, cars, classroom and coffee maker: 64 samples per pixel, denoised with
Intel Open Image Denoise. The other Bitterli scenes: 64 samples per pixel, or 32
SPPM passes for the two caustic scenes, denoised with Gonzales' own à-trous
denoiser.*

## Architecture

The renderer is written in **Mojo** (~74,800 lines in `src/gonzales/`, plus
~14,900 lines of unit tests; recounted 2026-12-15), organized into layers
(see [`src/gonzales/README.md`](src/gonzales/README.md)):

| Group | Lines | Responsibility |
|-------|------:|---------------|
| Scene description | 11,000 | pbrt-v4, Mitsuba and USD front ends, scene building and caches |
| GPU | 9,600 | Wavefront kernels and drivers for PT, SPPM and VCM; à-trous denoiser |
| Light transport | 9,100 | BxDFs (including pbrt's LayeredBxDF, hair, measured), MNEE / SMS, subsurface walks, path guiding, texturing |
| Acceleration | 7,400 | BVHs, instancing, curves, ray-tracing backends and own RT-core builders |
| Application | 6,200 | Command line, render pipeline, viewer |
| Path tracer | 6,100 | Path step, next-event estimation and ReSTIR |
| Appearance | 5,700 | Materials, textures, media (NanoVDB, clouds), lights |
| Shapes | 5,700 | Primitives, curves, displacement, motion, PLY loader |
| Core | 4,900 | Math, spectra, Z-Sobol sampler |
| VCM | 3,800 | Vertex connection and merging |
| SPPM and estimators | 2,900 | Stochastic progressive photon mapping, photon stores |
| CPU, film and outputs | 2,300 | CPU drivers, film, output files, U-Net denoiser |

External C/C++ libraries (OpenImageIO, Ptex, OpenSubdiv, NanoVDB, Vulkan) are
called via Mojo's C FFI — not reimplemented.

## Key Features

- **Spectral transport** — Four hero wavelengths per path in every integrator, pbrt-style RGB-to-spectrum upsampling and sensor models
- **Wavefront GPU path tracing** — GPU kernels in Mojo with live-path compaction, compile-time kernel variants, deferred software shadow rays and an optional ray-tracing hardware backend (`--rt-hardware`): on NVIDIA with its own acceleration-structure builders (no Vulkan or OptiX in that path), on Intel through Level Zero's ray-tracing extension and ray queries
- **Fast CPU renderer** — Per-tile wavefront, 4-wide BVH with triangle records, vectorised shading
- **Four light-transport algorithms** — Path tracing, SPPM (`--sppm`), BDPT/VCM (`--vcm`) and ReSTIR variants, sharing materials, lights and MIS code
- **Specular caustics** — MNEE and SMS for glass and mirror caustics, with path-identity MIS so the result matches pbrt on the test cubes
- **Veach-style MIS** — Power heuristic balancing NEE and BSDF sampling; Russian roulette
- **Full material set** — Coated diffuse/conductor, rough and smooth dielectrics, hair, subsurface, measured BRDFs, alpha cutouts, bump and normal maps, Ptex
- **Volumes** — Heterogeneous media, NanoVDB, clouds, chromatic media
- **Geometry** — Object instancing, curves, motion blur, tessellation-free displacement
- **Scene formats** — PBRT-v4 (including object instancing and curves), Mitsuba and USD; a Hydra render delegate for usdview and Blender (`make hydra`)
- **Denoising** — A U-Net written in Mojo with our own weights (default for batch renders), and a variance-adaptive à-trous denoiser (Dammertz 2010), both with albedo and normal guides
- **Interactive viewer** — Vulkan viewer with progressive refinement

## Testing

`make unittest` checks the layer order and runs ~80 unit-test files concurrently; `make smoketest` runs an
integrator × feature matrix, and `make analytictest` checks renders against closed-form
furnace and plane solutions.

## Rendering Moana

| Version | Resolution | SPP | Time | Notes |
|---------|-----------|-----|------|-------|
| v0.0 (2021) | 2048×858 | 64 | 26h | GCE 8 CPU, 64 GB |
| v0.1 (2023) | 1920×800 | 64 | 78 min | Threadripper 1920X, with Embree |
| v0.2 (2026) | — | — | — | ARC cleanup, Embree removed |
| v0.3 (2026) | — | — | — | [Release Notes](Documentation/ReleaseNotes/0.3.md) |
| v0.4 (2026) | 1280×720 | 1/frame | ~7 fps | Whole island on a 12 GB RTX 3060, RT cores, interactive. [Release Notes](Documentation/ReleaseNotes/0.4.md) |

## Performance

Benchmark: [Bitterli bathroom](https://benedikt-bitterli.me/resources/) scene, 1024×1024, 64 spp, no denoiser.
Hardware: AMD Ryzen Threadripper 1920X (12 cores, 24 threads), NVIDIA RTX 3060 12 GB.

| Renderer | Mode | Wall time | Notes |
|---|---|---|---|
| **Gonzales** | GPU | **4.9s** | Wavefront path tracing, software BVH traversal (2.9 s of it rendering) |
| **Gonzales** | GPU (`--rt-hardware`) | 6.6s | Own RT-core structures; 3.3 s rendering, the rest is building them |
| **pbrt-v4** | GPU (OptiX) | 4.9s | Hardware RT cores |
| **Embree pathtracer** | CPU | 10.3s / 15.0s | Bare geometry / approximate materials, no textures (earlier measurement) |
| **Gonzales** | CPU | 24.2s | Full materials and textures (earlier measurement, not re-run) |
| **pbrt-v4** | CPU | 76.2s | Full materials and textures |

GPU rows measured on 2026-10-12 (median of three runs). Gonzales GPU is on par with pbrt GPU on this scene.
The CPU rows were not all measured on the same day, so they are not directly comparable, and Embree's
tutorial path tracer has no textures and only approximate materials.

### Lines of code

| Project | Lines (own code) |
|---|---|
| **Gonzales** | **~85,800** (Mojo, C/C++ and CUDA under `src/`, without generated files; 2026-12-15) |
| pbrt-v4 | ~84,000 (excluding bundled data tables and third-party libs) |
| Embree kernel | ~96,000 (BVH/traversal only, no rendering) |

## Prerequisites

| Dependency | Description | Install (Arch) |
| --- | --- | --- |
| [Mojo](https://www.modular.com/mojo) (via `uv`) | Compiler; GPU target requires `--target-accelerator sm_XX` | `uv run mojo` |
| [OpenImageIO](https://github.com/AcademySoftwareFoundation/OpenImageIO) | EXR/HDR image I/O | `yay openimageio` |
| [Ptex](https://github.com/wdas/ptex) | Per-face texture mapping (Disney) | `yay ptex` |
| [Vulkan](https://vulkan.lunarg.com/) | Interactive viewer | `yay vulkan-icd-loader` |
| [GLFW](https://www.glfw.org/) | Viewer window | `yay glfw` |
| [OpenSubdiv](https://github.com/PixarAnimationStudios/OpenSubdiv) | Subdivision surfaces | `yay opensubdiv` |
| [Loupe](https://gitlab.gnome.org/GNOME/loupe) | EXR image viewer (for `make view_release`) | `yay loupe` |

For GPU rendering, set `--target-accelerator` (`MOJO_BUILD_FLAGS` in the
Makefile) to match your GPU's compute capability (e.g. `sm_86` for RTX 3060,
`sm_89` for RTX 4090). On a machine with an Intel Arc GPU and no NVIDIA driver
the Makefile selects `intel:xe2`; this needs a Mojo built from source with the
Level Zero plugin (`HAL_ROOT`), as released Mojo has no Intel target.

## Installation

### Building from Source

```bash
make debug    # debug build
make release  # optimized release build
```

## Getting Started

1. Download scenes from [Bitterli](https://benedikt-bitterli.me/resources) (PBRT-v4 format) or [pbrt-v4-scenes](https://github.com/mmp/pbrt-v4-scenes)
2. Quick test — render and view a Cornell Box:
   ```bash
   make view_release
   ```
3. Or render any scene directly: `.build/release/gonzales path/to/scene.pbrt`
4. Environment switches (caches, memory budgets, logs): `gonzales --list-env` lists them; the table is `src/gonzales/core/env.mojo`.

## Acknowledgments

[Physically Based Rendering: From Theory to Implementation](https://www.pbr-book.org/) has been an inspiration since the project was called *lrt*.

© Andreas Wendleder 2019–2026
