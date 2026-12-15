# Gonzales — A Physically Based Renderer in Mojo

## Table of Contents

0. [Introduction](00_introduction.md) — Motivation, architecture, and Mojo
1. [Geometry and Transformations](01_geometry.md) — Vectors, rays, bounding boxes
2. [Spectra and Color](02_spectra_and_color.md) — RGB representation, metal optics, black-body radiation
2b. [Monte Carlo Integration](02b_monte_carlo.md) — Estimators, importance sampling, multiple importance sampling
3. [Shapes and Acceleration](03_shapes_and_acceleration.md) — BVH construction and traversal
4. [Sampling](04_sampling.md) — Piecewise distributions and Z-Sobol sequences
5. [Reflection Models](05_reflection_models.md) — BSDFs from diffuse to layered coatings
5b. [Manifold Caustics](05b_manifold_caustics.md) — Specular Manifold Sampling, the N-vertex manifold walk
6. [Lights and Materials](06_lights_and_materials.md) — Light sources, textures, and materials
7. [Path Tracing](07_path_tracing.md) — The rendering equation in practice
8. [The Rendering Pipeline](08_rendering_pipeline.md) — GPU wavefront, CPU tile rendering, and image output
9. [Volumetric Media](09_volumetric_media.md) — Delta/ratio tracking, local majorants, and bidirectional volume connections

### Appendices

1. [Development Roadmap](A0_development_roadmap.md) — From CPU optimization to GPU wavefront tracing
2. [Feature Status](A1_feature_status.md) — What's implemented, what's missing, what's out of scope
3. [ReSTIR / SMS Migration Plan](A2_restir_migration_plan.md) — Phased plan for GRIS-based unified sampling
4. [ReSTIR / GRIS Theory](A3_restir_theory.md) — MIS, RIS/GRIS, shift mappings, VCM's weight derivation, the common currency problem
5. [Execution Modes Plan](A4_execution_modes_plan.md) — Where a render runs, how rays are traced, which integrator
6. [Library Plan](A5_library_plan.md) — Layered subpackages and shared transport interfaces

### Notes

- [Mojo Port Roadmap](MOJO_PORT_ROADMAP.md) — History of the port to Mojo
- [GPU Profiling](PROFILING.md) — Tooling and findings from profiling the GPU path

Code listings in this book are extracted from the source files in
`src/gonzales/` when the book is built.
