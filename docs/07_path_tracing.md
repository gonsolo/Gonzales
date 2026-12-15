# Path Tracing

Path tracing is the algorithm at the heart of gonzales. It estimates the
rendering equation by tracing random paths of light through the scene,
accumulating contributions from light sources at each surface interaction.

The implementation lives in `integrators/pt/` (`shading.mojo`,
`materials.mojo`, `nee.mojo`, `volume_path.mojo`), with the bounce loop in
`cpu/pt.mojo` and `gpu/pt/`.

## The Bounce Loop

Each pixel's color is estimated by tracing one or more paths. A path starts
at the camera, bounces off surfaces, and accumulates light. The main loop
iterates over bounces until the path terminates. In `PathState`
(`transport/render_state.mojo`):

```mojo
# Per-path state carried across all bounces (excerpt):
var throughput: SpectralSample   # product of BSDF weights so far
var estimate: SpectralSample     # accumulated radiance
var bounce: Int32     # current depth
var active: Int8      # 0 = terminated
```

At each bounce, the integrator:

1. Finds the nearest surface intersection via the BVH
2. Adds emission the ray hit: in full from the camera or after a specular
   bounce, MIS-weighted after any other
3. Samples one light for direct illumination (NEE)
4. Samples the BSDF to choose the next bounce direction
5. Updates throughput and applies Russian roulette

## Multiple Importance Sampling

Direct lighting uses Multiple Importance Sampling (MIS) to combine two
sampling strategies:

1. **Light sampling** — sample a point on the light source, evaluate the BSDF
2. **BSDF sampling** — sample a direction from the BSDF, check if it hits a light

Neither strategy alone is optimal for all materials. MIS combines them using
the power heuristic:

```
w_light = pdf_light² / (pdf_light² + pdf_bsdf²)
estimate = light_radiance * w_light / pdf_light
         + bsdf_radiance  * w_bsdf  / pdf_bsdf
```

The power heuristic gives near-optimal variance across a wide range of
material roughnesses.

## Russian Roulette

Without termination, paths would bounce forever. Russian roulette provides
an unbiased way to stop paths probabilistically. The path survives with a
probability given by the luminance of its throughput (at most 0.95), and
surviving paths are boosted to compensate. From
`integrators/pt/common.mojo`, shortened:

```mojo
if path_ptr[].bounce > 1:
    var rr_lum = path_ptr[].throughput.luma() * path_ptr[].eta_scale
    var q = Float32(1.0) - min(rr_lum, Float32(0.95))
    if u_rr < q:
        path_ptr[].active = 0
    else:
        path_ptr[].throughput *= Float32(1.0) / (Float32(1.0) - q)
```

`eta_scale` undoes the temporary η² compression of a path inside glass, as in
pbrt, so it is not mistaken for attenuation. The `bounce > 1` guard ensures at
least two bounces are always computed, preserving direct and first-indirect
illumination quality. Sessions that emulate Cycles use Cycles' rule instead.

## CPU vs GPU Path

The same shading functions (`shade_nee_core[use_gpu, enqueue_shadow]` and the
per-material shaders) run on both CPU and GPU. The `use_gpu` compile-time
parameter selects the backend-specific parts inside the same function body. On
the GPU the path tracer is a wavefront: for each bounce round the host enqueues
a traversal kernel and then the shading kernels, one per material kind, up to
`maxDepth` rounds plus a few extra (`gpu/pt/driver.mojo`).
