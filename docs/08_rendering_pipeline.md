# The Rendering Pipeline

This chapter describes how gonzales turns a scene description file into a
final image. Two pipelines exist — GPU wavefront and CPU tile-based — both
driven by `app/pipeline.mojo`. This chapter follows the path tracer.

## Scene Parsing

Gonzales reads PBRT-v4 format scene files (and Mitsuba XML and USD). The PBRT
parser (`scene/description/pbrt_parser.mojo`, ~5,000 lines, with the tokenizer
in `lexer.mojo`) is hand-written and handles transforms, shapes, materials,
textures, media, lights, cameras and film settings. It fills flat structs
(`ParsedScene_Mojo`) that the render kernels use without an intermediate object
graph.

## GPU Wavefront Pipeline

The GPU path processes all in-flight paths at the same bounce depth in
parallel (`gpu_render_wavefront` in `gpu/pt/driver.mojo`):

1. **Generate** primary rays for `n_pixels × batch` paths into `path_buf`
2. **Repeat** for each bounce:
   - `traverse_paths_gpu` (or a hardware ray-tracing backend): closest hits
   - medium sampling and the subsurface walk, where the scene has them
   - `shade_nee_preamble_gpu`, then one shading kernel per material kind
     (`shade_diffuse_gpu`, `shade_conductor_gpu`, …): shading, NEE, next ray
3. **Accumulate** path estimates into `film_buf` and `albedo_film_buf`

The batch size is `WAVEFRONT_BATCH` (default 8, `-D WAVEFRONT_BATCH=n` at
build time): that many samples per pixel are in flight together. This amortizes
kernel launch overhead and keeps the GPU busy across all SPP.

After rendering, `gpu_atrous_denoise` (`gpu/denoise.mojo`) runs on the GPU:

1. `normalize_beauty_albedo_gpu` — divide by sample count, apply ISO scale
2. `firefly_clamp_gpu` — clamp isolated bright pixels
3. `estimate_variance_gpu` — luminance variance per pixel
4. `atrous_filter_gpu × n_passes` — variance-adaptive à-trous wavelet filter
   (Dammertz 2010), up to 5 passes with step sizes 1, 2, 4, 8, 16
5. `temporal_accumulate_gpu` — blend with the reprojected previous frame
6. Download the result to host

In batch renders the à-trous result is then replaced by the learned denoiser
(`integrators/denoiser.mojo`): a U-Net ported to Mojo, run on the GPU with
weights trained on gonzales renders. `--denoiser oidn` runs the same weights
through the OIDN library, `--denoiser atrous` keeps the wavelet result, and so
does a missing weights file.

## CPU Tile-Based Pipeline

The CPU path (`cpu/pt.mojo`) divides the image into tiles (8×8 in batch
renders) and renders each as an independent unit of work. One worker per core
takes the next free tile from a shared atomic counter:

```mojo
def tile_worker(_worker_idx: Int) {imm}:
    while True:
        var idx = Int(Atomic.fetch_add(next_tile, Int32(1)))
        if idx >= n_tiles:
            break
        render_one(idx)

parallelize(tile_worker, min(num_performance_cores(), n_tiles))
```

After all tiles complete, `normalize_film` applies ISO scaling and `denoise`
(`integrators/postprocess.mojo`) runs the same à-trous filter as the GPU, guided
by albedo, normals and depth. The buffers are flat `Float32` arrays.

## Film and Image Output

Each tile produces one `TileResult` per pixel containing the accumulated
radiance estimate, albedo, and filter weight. The film normalizes these
by dividing by the filter weight, applies the ISO scale, and optionally
clamps to a maximum component value.

Image output goes through OpenImageIO, called over Mojo's C FFI
(`external_call["write_image_channels", ...]`).

Every integrator ends in `write_render_outputs` (`integrators/outputs.mojo`).
The film file holds the image with albedo, normal and depth layers, as a
pbrt-v4 `GBufferFilm` does. The same buffers are also written next to it as
`<name>.albedo.exr`, `.normal.exr`, `.depth.exr`, and `.noisy.exr` (the image
before denoising) if the denoiser ran.

## Checkpoint and Resume

A long GPU render (a reference, a night run) can survive a crash, a killed
process or a lost desktop session:

```
gonzales --gpu [--vcm|--sppm] --checkpoint run.ckpt [--checkpoint-every MIN] scene.pbrt
gonzales --gpu [--vcm|--sppm] --resume run.ckpt scene.pbrt
```

Every `--checkpoint-every` minutes (default 10; 0 = after every pass) and
at the end, the driver writes its accumulated state to `run.ckpt.tmp`,
syncs it and renames it over `run.ckpt`: a crash while writing leaves the
last good checkpoint in place. Each periodic checkpoint also writes the
image so far, not denoised, as `<film>.partial.exr`. `--stop-after N` writes
a checkpoint after N passes (samples for the path tracer) and exits, to
render in slices.

The file (`gpu/checkpoint.mojo`) is a magic, a header of `key=value`
lines, the number of passes done, named sections, and an end marker. The
header names the integrator, the scene file (resolved path, size and a
hash of its bytes, the parsed primitive counts and the camera), film size,
spp or pass count, max depth, seed, sample clamp and every flag that
changes the estimator (VCM light paths, merge radius, budget, cap, keep
MIS, footprint, the trace backend; SPPM photons, radius, retracing and
visible points per pixel; the path tracer's batch). `--resume` refuses on
any difference and names it. A render without `--seed` takes the clock as
its seed; a resume without `--seed` takes the checkpoint's.

Passes are seeded by their index in all three drivers, so a resumed render
draws exactly the samples the uninterrupted one would. What each saves:

- PT: the film sums (colour, albedo, squared luminance, the adaptive
  sampler's film and mask) and the MNEE switch with the probe counts it
  waits for. Resumes start at a batch boundary, so the batches are the
  same.
- VCM: connect and merge sums, albedo, both merge tables (keep-aware MIS
  reads the last pass's counts), the budget tables and lambda, and pass
  0's MNEE and shadow-batching decisions.
- SPPM: the visible points, which carry the progressive state (radius,
  photon count, flux, NEE and environment sums) and, without retracing
  (participating media, curves), their geometry too.

Ptex demand paging, `--guide` and the ReSTIR modes are not checkpointed.

Checked on the B580 by rendering N passes straight through and N/2 passes,
stop, resume to N: VCM and SPPM (retraced, and with a medium, where the
visible points are saved) land within what separates two uninterrupted
renders of the same seed, the order of float atomics (splats, photon
deposits): at most 2.4e-7, RMS about 1e-9, where a different seed moves
the image by RMS 0.02 to 0.15. The GPU path tracer is not reproducible run
to run by itself (4.5% of the Cornell box's pixels differ by about one
sample); a resumed render differs from a straight one by the same amount.

## Interactive Viewer

The interactive path (`render_interactive`) renders one sample per frame and
accumulates while the camera is still: the CPU keeps a running mean, the GPU
adds into the film buffer. The GPU branch calls `gpu_atrous_denoise` with all 5
passes, and its temporal accumulation reprojects the previous frame through the
previous camera. The learned denoiser is not used here.

Camera input comes from a Vulkan viewer (`app/viewer.mojo` →
`libvulkanviewer.so`), which fills a `CameraState` struct that `pipeline.mojo`
polls each frame.

## Putting It All Together

```
Parse .pbrt → upload scene to GPU (or keep on CPU)
     ↓
GPU: wavefront bounce loop (WAVEFRONT_BATCH samples per pixel in flight)
CPU: a worker per core takes tiles from a queue
     ↓
GPU/CPU: à-trous wavelet denoise (normalize → variance → 5 filter passes)
     ↓
Batch renders: learned U-Net denoiser
     ↓
Write the film file and its sidecars via OpenImageIO
```

As measured in June 2026 (before spectral rendering and later changes): for the
Cornell Box (512×512, 64 spp), ~1.1 s on a 24-core CPU
or ~0.6 s on an RTX 3060. For the Bitterli bathroom (1024×1024, 64 spp),
~30 s CPU or ~3.2 s GPU render time.
