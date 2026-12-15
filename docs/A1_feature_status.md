# Appendix 2: Feature Status & Remaining Gaps

> **Last updated: 2026-12-15**

This document records which renderer features are implemented and which are still
missing, in priority order. It is kept as a living document — check commits for
the implementing commit hash.

---

## Implemented Features

### Light Transport
| Feature | Commit | Notes |
|---|---|---|
| Unidirectional path tracing | — | CPU multithreaded + GPU wavefront + GPU interactive (1 spp/dispatch) |
| NEE + MIS — area lights | `b237f91` | Power heuristic, solid-angle pdf |
| NEE — distant lights | `07befc5` | Delta light, MIS weight = 1 |
| NEE — point lights | `07befc5` | Delta light, MIS weight = 1; `"spot"` lights are point lights with a cone falloff (`0df05f90`) |
| Env-map (infinite) light — BSDF path | `07befc5` | HDRI lookup on path miss |
| Env-map MIS — importance sampling | `aec8cc4` | 2D marginal/conditional CDF at load time; NEE + correct BSDF-side pdf |
| Portal infinite lights | `28dbf8a6` | pbrt-v4 `"portal"` |
| Light tree | `45c325b8`+ | pbrt's BVH light sampler, path tracer; `GONZALES_LIGHT_TREE=0` picks by power instead |
| Path guiding (SD-tree) | — | Adaptive kd-tree/quadtree, replaces earlier fixed grid |
| ReSTIR DI | `0966a85`+ | RIS + temporal + spatial reservoir reuse; primary bounce, area lights, diffuse material only; CPU interactive/batch + GPU interactive; GPU batch renders 1 spp/dispatch for full reuse (see `f529ca7`) |
| ReSTIR GI | `f2294eab`+ | One-bounce reconnection path reuse (diffuse x1 and x2 only), real temporal+spatial reservoir combine, interactive mode; both DI and GI's temporal reservoirs had a real energy-explosion bug (`reservoir_combine` feedback), fixed via `*_MAX_FINALIZED_WEIGHT` clamps |
| MNEE (manifold caustics) | `46789d4`+ | Glass/coateddiffuse-base caustics; also wired into ReSTIR's resolve step |
| SMS (specular manifold sampling) | — | Generalizes MNEE's 1-/2-vertex manifold walk to N specular vertices (`sms.mojo`), block-tridiagonal Newton solve, area-light MNEE does one deterministic solve with MIS against BSDF sampling; glossy SMS uses a reciprocal estimate (at most 2048 trials; PT, VCM and SPPM); `sms_solve_bernoulli` is now used only by its unit test |
| SMS-ReSTIR (`--sms-restir`) | `2f3455e4`+ | Temporal-only reservoir reuse for glass-caustic MNEE probing (manifold shift + bijectivity check, `restir_sms.mojo`); interactive mode only, independent of `--restir`; validated stable at 256 frames (no energy explosion); no spatial reuse yet |
| VCM (connect + merge) | — | `integrators/vcm/`, `paths/vcm/`; real Georgiev MIS, verified vs SmallVCM; CPU/GPU/wavefront/Vulkan-RT-assisted |
| SPPM | — | Progressive photon mapping, CPU+GPU, water-caustic scenes. Photon emission covers mesh/curve/sphere area, distant, infinite and point lights. In participating media the gather was dead on the GPU until `e6e3b60a`; it has since been reworked to share one volume photon term with VCM's merge (`a3105a84`). The density-dependent error noted in the 2026-08 version of this table has not been re-measured here. |
| Jensen-Buhler subsurface (`--jb`) | `63c80bf9`+ | SPPM with the dipole and an irradiance cache on subsurface objects, CPU |
| Path tracing motion blur | `d1ceff52`+ | Moving instances and camera (pbrt `AnimatedTransform`). Software traversal; on Intel the RT hardware traces the static part, on the other RT backends it is turned off for moving scenes |
| Volumetric media | — | Homogeneous, uniform grid, NanoVDB (`637c86a8`) and pbrt's `"cloud"`; delta/ratio tracking, chromatic media |
| Spectral rendering | — | Full rollout: `SpectralSample`-based NEE/BSDF/CIE conversion path |
| Measured BRDF | — | Tabulated pbrt-v4 `.bsdf` format, CPU+GPU, all 3 integrators |

### Materials
| Feature | Commit | Notes |
|---|---|---|
| Diffuse (Lambertian) | — | Type 1 |
| Emissive | — | Type 2 |
| Conductor — GGX VNDF | `4cad301` | Types 3; Schlick Fresnel |
| Conductor — true anisotropic GGX | `aec8cc4` | Separate α_x/α_y; UV-gradient tangent frame |
| Dielectric | — | Type 4; Fresnel + Snell refraction |
| Thin dielectric | `aec8cc4` | Type 9; Fresnel reflect or pass-through (no refraction) |
| CoatedDiffuse | `555b35d` | Type 5; GGX coat over Lambertian; full stochastic recycling walk |
| DiffuseTransmission | `555b35d` | Type 6; Lambertian transmission |
| CoatedConductor | `619c28c` | Type 7; Schlick coat over GGX conductor |
| Mix material | `619c28c` | Type 8; stochastic sub-material selection |
| Normal and bump mapping | `aec8cc4`, `9d6d77cc` | Tangent-space normal maps and pbrt `"displacement"` bump maps, CPU + GPU |
| UV-mapped textures + mip-mapping | — | OIIO texture system; GPU mip pyramid + LOD footprint (see `bxdf.mojo`'s `pixel_uv`) |
| Hair/fiber BSDF | `7cf6ed8` | Native curve BVH primitive (not tessellated); Marschner 3-lobe (R/TT/TRT); real per-vertex MIS in VCM |
| "measured" material type | — | The tabulated pbrt-v4 BxDF (see "Measured BRDF" above); a rough conductor only if the `.bsdf` file cannot be loaded |
| "subsurface" material type | `009e7619` | Random-walk subsurface scattering: a dielectric boundary around a scattering medium (`transport/sss_walk.mojo`) |
| Alpha cutouts | — | `"texture alpha"` / `"float alpha"` on shapes |
| `mix`, `scale`, `checkerboard`, `ptex` textures | — | Besides `constant` and `imagemap` |

### Infrastructure
| Feature | Commit | Notes |
|---|---|---|
| BVH2 (SAH) traversal | `step2` | 32-byte nodes; the CPU collapses it to a 4-wide BVH (`build_bvh4`) |
| Sobol QMC sampler | — | Morton-curve tile ordering |
| À-trous denoiser (unified) | `397efb3` | CPU + GPU share one algorithm (multi-pass à-trous, firefly pre-clamp); GPU previously had a separate, buggier design — see `4ab0aed` |
| Learned denoiser (default in batch renders) | `4560f28b`+ | U-Net in Mojo on the GPU with our own weights; `--denoiser unet\|oidn\|atrous`. The à-trous result is the fallback |
| Output passes | — | `<name>.albedo.exr`, `.normal.exr`, `.depth.exr`, `.noisy.exr` next to the image |
| Checkpoint and resume | `62639dbf`+ | `--checkpoint` / `--resume`, GPU batch renders |
| Hardware ray tracing (`--rt-hardware`) | `40a68569`, `c9d81353` | NVIDIA RT cores with own acceleration-structure builders (OptiX only for curves), Intel Xe2 through Level Zero |
| Displacement mapping | `503e67af`+ | Tessellation-free (RMIP), triangle meshes and subdivision surfaces |
| NVIDIA and Intel Arc B580 GPUs | — | Same Mojo kernels |
| USD input and Hydra render delegate | `4e96bf7c`, `d3afc5c2` | `.usd*` files; delegate for usdview and Blender |
| Interactive viewer | `step7` | GLFW + Vulkan |
| PBRT v4 scene parser | — | `Include`/`Import` (incl. `.pbrt.gz`), most shapes (`trianglemesh`/`plymesh`/`curve`/`sphere`/`disk`/`loopsubdiv`/`bilinearmesh`) — see gaps below for what's still missing |
| GPU wavefront rendering | `step5-6` | Mojo GPU kernels, WAVEFRONT_BATCH=8 concurrent samples/pixel/dispatch |
| Object instancing (`ObjectInstance`) | `ab7a56f`, `11ddf08` | Two-level BVH (BLAS+TLAS), CPU + GPU software traversal |
| Vulkan RT — 2nd GPU intersection backend | `a9eb370`+ | `VK_KHR_ray_query`; primary rays + diffuse-branch shadow rays, scene-adaptive on/off by light-path occupancy. Full scene coverage (2026-08-03, plain `--gpu --vulkan-rt-shade` batch path): meshes, object instancing (multi-geometry-per-template BLAS + real per-instance transforms), spheres (reuses the CUDA path's own analytic `test_spheres` pass unchanged), and curves all supported now. 2026-08-04: the extreme-density `vkAllocateMemory` OOM (curly-hair/bunny-fur, 1M+ curve leaves) is FIXED — the curve BLAS now builds in 250K-leaf chunks instead of one monolithic build. Fixing that surfaced a stale-`tHit` black-render bug (fixed) and, after that, a real correctness ceiling: curve candidates were deferred into a finite buffer of some kind (first a fixed-per-ray cap, then a capacity-bounded shared pool), and no buffer size closed the gap on the densest scenes without either dropping candidates (bald patches) or running out of VRAM. **Final fix**: `intersect_batch.comp` now does the real ray-vs-curve narrow-phase test itself (a GLSL port of `intersect_curve`) the moment it sees a candidate, and calls `rayQueryGenerateIntersectionEXT` to commit a valid hit inline — the way procedural geometry is meant to work with `VK_KHR_ray_query`. This needs no candidate buffer of any kind, so there is no capacity ceiling at all: curly-hair now matches the CUDA baseline to within ~0.1% mean radiance (previously ~5.2x too dark at the tightest safe buffer size), runs faster than the tuned buffer-based approach ever did (~65s vs ~148s at 512x512/32spp), and has zero known density limit. The separate VCM path (`gpu/vcm/rt.mojo`) has its own limits (see gap below). |

---

## Remaining Gaps — Priority Order

### Quick Wins (Low Effort)

| # | Feature | Why it matters |
|---|---|---|
| 1 | **PBRT parser completeness** | Only the perspective camera (the `Camera` type name is ignored), no projection or goniometric lights, no `cylinder` shape; affects loading some scenes |
| 2 | **More AOVs** | Albedo, normal, depth and noisy images are written as separate EXR files; there is no object-ID pass and no multi-channel EXR |
| 3 | **PathState compression** | FP16 throughput/albedo; ~2× GPU memory reduction on 4K frames — not started |

### Medium Effort

| # | Feature | Why it matters |
|---|---|---|
| 4 | **ReSTIR beyond one-bounce direct+indirect lighting** | ReSTIR DI (bounce 0), ReSTIR GI (one-bounce reconnection), and SMS-ReSTIR (temporal-only glass-caustic reuse) are all done. Phase 7 of `docs/A2_restir_migration_plan.md` (volumetric ReSTIR) has RIS candidate generation AND temporal reservoir reuse done and wired (`--vol-restir-reuse`, CPU and GPU); spatial reservoir reuse deliberately deferred (DI's own spatial reuse was found not worth enabling at a matched candidate budget). Phase 8 (BDPT-ReSTIR) has only the MIS-weight groundwork (`integrators/vcm/restir.mojo`), which the renderer does not call. SMS-ReSTIR's own spatial reuse also remains. Phase 9 (unifying ReSTIR's reservoir formalism with VCM's connect/merge into one joint structure) is explicitly marked **open research** in the plan doc itself, not a scoped deliverable |
| 5 | **VCM's hardware RT lacks curves** | With `--rt-hardware`, VCM traces spheres and instances in hardware; scenes with curves fall back to software intersection. Without it (`--vulkan-rt-shade` alone), spheres and instancing fall back too |

### High Effort

| # | Feature | Why it matters |
|---|---|---|
| 6 | **Motion blur on every RT backend** | Moving scenes turn the NVIDIA and Vulkan RT hardware off and trace in software |

### Explicitly Out of Scope
| Feature | Reason |
|---|---|
| OptiX denoiser | Using our own U-Net and à-trous denoisers; the OIDN library is an optional reference (`--denoiser oidn`) |
| OptiX as a 3rd GPU backend | Same RT-core hardware as Vulkan ray query. OptiX is used only for curves on the RT cores (`src/optixcurves`) |
