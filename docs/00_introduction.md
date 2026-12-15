# Introduction

Gonzales is a physically based spectral renderer written in Mojo. It
implements path tracing, SPPM, BDPT and VCM on the CPU and on NVIDIA and
Intel GPUs, and renders scenes as large as Disney's Moana Island.

## Why Mojo?

Most renderers are written in C++. Mojo offers an alternative with Python-like
syntax, zero-cost abstractions, and first-class GPU support. CPU and GPU are
written in the same language and share materials, lights and sampling code;
`comptime if has_accelerator()` leaves the GPU parts out of a build that has
no GPU. The whole renderer is about 75,000 lines of Mojo.

On the CPU side, `std.algorithm.parallelize` distributes tiles across all
logical cores. On the GPU side, Mojo's `DeviceContext` launches ordinary Mojo
functions as wavefront kernels on NVIDIA and Intel GPUs, without CUDA or SYCL.

## Architecture

The source in `src/gonzales/` is split into layers. A module imports only from
its own layer and the ones below it; `Tests/check_layers.py` enforces this.

| Layer | Lines | Responsibility |
|-------|------:|---------------|
| `app` | 6,200 | Pipeline, command line, viewer |
| `cpu`, `gpu` | 10,800 | How a render is driven: threads and tiles, kernels and buffers |
| `integrators` | 11,200 | One path step for PT, VCM and SPPM; film, outputs, denoisers |
| `paths/vcm` | 2,100 | Subpaths, vertices, connections, MIS and the merge grid |
| `estimators` | 700 | Photon stores and density estimates |
| `transport` | 9,100 | Lobes, light sampling, walks, MNEE, SMS, texturing |
| `scene/description` | 11,000 | Parsers and scene building |
| `scene/accel` | 7,400 | BVHs and ray-tracing backends |
| `scene/appearance` | 5,700 | Materials, textures, media, lights |
| `scene/shapes` | 5,700 | Primitives, curves, displacement, mesh files |
| `core` | 4,900 | Math, spectra, sampling, random numbers |

Line counts are rounded, as of 2026-12-15.

External C/C++ libraries (OpenImageIO, Ptex, Vulkan) are called via Mojo's
C FFI — not reimplemented.

## The Rendering Equation

At its core, gonzales solves the rendering equation first formulated by
James Kajiya (DOI: 10.1145/15922.15902):

> L_o(p, ω_o) = L_e(p, ω_o) + ∫ f(p, ω_o, ω_i) L_i(p, ω_i) |cos θ_i| dω_i

Each chapter of this book walks through a piece of the machinery needed to
evaluate this integral numerically — from the geometric primitives that define
surfaces, through the material models that describe how light scatters, to the
Monte Carlo estimator that ties everything together.

## What This Book Covers

1. **Geometry** — the vector, ray, and bounding box types
2. **Spectra** — how color is represented and manipulated, followed by the
   basics of Monte Carlo integration
3. **Shapes and Acceleration** — scene intersection via BVH
4. **Sampling** — low-discrepancy sequences for variance reduction
5. **Reflection Models** — the BSDF framework, and manifold caustics
6. **Lights and Materials** — light sources and surface descriptions
7. **Path Tracing** — the integrator: MIS, Russian roulette, volumes
8. **Rendering Pipeline** — GPU wavefront and CPU tile-based rendering
9. **Volumetric Media** — tracking and bidirectional volume connections
