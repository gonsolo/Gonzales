# Inverse rendering hello world: swap two materials' albedos to make a target, then recover it from
# the original scene by gradient descent on the material albedos, on the CPU or the GPU path tracer.
# GONZALES_OPTIMIZE_SWAP=a,b selects the materials; the scene's spp bounds the sample budget.

from std.math import sqrt
from std.random import random_float64, seed
from std.os import getenv
from std.memory import OwnedPointer, Pointer
from std.memory.alloc import unsafe_alloc

from gonzales.core.geometry import RGB
from gonzales.app.viewer import ViewerHandle, viewer_create, viewer_update_framebuffer, viewer_should_close, viewer_poll_events, viewer_take_key, viewer_destroy
from gonzales.cpu.pt import render_all_tiles
from gonzales.core.sampling import TileSamplerParams
from gonzales.integrators.pt.prb import ADIO, adio_none
from gonzales.scene.accel.bvh import SceneView
from gonzales.scene.appearance.materials import Material
from gonzales.scene.description.pbrt_parser import ParsedScene_Mojo
from gonzales.transport.render_state import TileResult


def _finite(v: Float32) -> Float32:
    return v if v == v and abs(v) < Float32(1e30) else Float32(0)


trait AlbedoRenderer:
    def render(mut self, begin: Int, end: Int, img: Pointer[Float32, MutUntrackedOrigin], ad: ADIO) raises:
        """Renders samples [begin, end) into img (W*H*3, mean per sample); with ad.nparam > 0 also adds
        the gradient of sum(ad.resid * per-sample radiance) to ad.dparams."""
        ...

    def materials(self) -> Pointer[Material, MutUntrackedOrigin]:
        ...

    def upload(mut self) raises:
        """Makes changed albedos in materials() visible to the renderer."""
        ...


struct CpuAlbedoRenderer(AlbedoRenderer):
    var psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin]
    var sd: Pointer[SceneView, MutUntrackedOrigin]
    var sobol: Pointer[UInt32, MutUntrackedOrigin]
    var fw: Int32
    var fh: Int32

    def __init__(out self, psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], sd: Pointer[SceneView, MutUntrackedOrigin],
                 sobol: Pointer[UInt32, MutUntrackedOrigin], fw: Int32, fh: Int32):
        self.psc = psc
        self.sd = sd
        self.sobol = sobol
        self.fw = fw
        self.fh = fh

    def render(mut self, begin: Int, end: Int, img: Pointer[Float32, MutUntrackedOrigin], ad: ADIO) raises:
        ref p = self.psc[unsafe_offset=0]
        var sp = TileSamplerParams(
            sobolMatrices=self.sobol, rngSeed=p.rng_seed, sobolSeed=Int32(0),
            log2SamplesPerPixel=p.log2_spp, nBase4Digits=p.n_base4_digits,
            samplesPerPixel=Int32(end - begin),
            filterSigma=p.filter_sigma, filterSupportX=p.filter_support_x, filterSupportY=p.filter_support_y,
            filterNormX=p.filter_norm_x, filterNormY=p.filter_norm_y, filterWeight=p.filter_weight,
            filterType=p.filter_type, sampleIndexOffset=Int32(begin), lens=p.camera_lens(),
        )
        var sp_ptr = OwnedPointer[TileSamplerParams](sp)
        var n = Int(self.fw) * Int(self.fh)
        var results = unsafe_alloc[TileResult](n)
        render_all_tiles(p.raster_to_camera, p.camera_to_world, Int32(0), Int32(0), self.fw, self.fh,
                         Int32(32), Int32(32), sp_ptr.ptr(), self.sd, results, p.max_depth, True, ad=ad)
        var inv = Float32(1) / Float32(end - begin)
        for i in range(n):
            var r = results[unsafe_offset=i]
            var dst = 3 * (Int(r.pixelY) * Int(self.fw) + Int(r.pixelX))
            # A NaN sample counts as black, as in normalize_film.
            img[unsafe_offset=dst] = _finite(r.estimate.r) * inv
            img[unsafe_offset=dst + 1] = _finite(r.estimate.g) * inv
            img[unsafe_offset=dst + 2] = _finite(r.estimate.b) * inv
        results.unsafe_free()

    def materials(self) -> Pointer[Material, MutUntrackedOrigin]:
        return self.sd[].materials

    def upload(mut self) raises:
        pass


def _set_albedos[R: AlbedoRenderer](mut r: R, params: Pointer[Float32, MutUntrackedOrigin], nmat: Int) raises:
    for m in range(nmat):
        r.materials()[unsafe_offset=m].albedo = RGB(params[unsafe_offset=3 * m], params[unsafe_offset=3 * m + 1],
                                                    params[unsafe_offset=3 * m + 2])
    r.upload()


def optimize_swap_cpu(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], sd: Pointer[SceneView, MutUntrackedOrigin],
                      sobol_matrices: Pointer[UInt32, MutUntrackedOrigin], fw: Int32, fh: Int32,
                      a: Int, b: Int, iterations: Int) raises:
    var r = CpuAlbedoRenderer(psc, sd, sobol_matrices, fw, fh)
    optimize_swap(r, Int(sd[].materialCount), Int(psc[].samples_per_pixel), Int(fw), Int(fh), a, b, iterations)


def optimize_swap[R: AlbedoRenderer](mut r: R, nmat: Int, total: Int, fw: Int, fh: Int,
                                     a: Int, b: Int, iterations: Int) raises:
    var np = 3 * nmat
    var n3 = 3 * fw * fh
    var target_spp = min(total, atol(getenv("GONZALES_TARGET_SPP", "1024")))
    var CHUNK = atol(getenv("GONZALES_OPTIMIZE_SPP", "4"))
    var params = unsafe_alloc[Float32](np)
    var target_params = unsafe_alloc[Float32](np)
    var grad = unsafe_alloc[Float32](np)
    var m1 = unsafe_alloc[Float32](np)
    var m2 = unsafe_alloc[Float32](np)
    var target = unsafe_alloc[Float32](n3)
    var img = unsafe_alloc[Float32](n3)
    var resid = unsafe_alloc[Float32](n3)
    for m in range(nmat):
        var alb = r.materials()[unsafe_offset=m].albedo
        params[unsafe_offset=3 * m] = alb.r
        params[unsafe_offset=3 * m + 1] = alb.g
        params[unsafe_offset=3 * m + 2] = alb.b
    for i in range(np):
        target_params[unsafe_offset=i] = params[unsafe_offset=i]
        m1[unsafe_offset=i] = 0.0
        m2[unsafe_offset=i] = 0.0
    for c in range(3):
        target_params[unsafe_offset=3 * a + c] = params[unsafe_offset=3 * b + c]
        target_params[unsafe_offset=3 * b + c] = params[unsafe_offset=3 * a + c]
    _set_albedos(r, target_params, nmat)
    r.render(0, target_spp, target, adio_none())
    _set_albedos(r, params, nmat)
    print("optimize: materials", a, "and", b, "swapped;", nmat, "materials,", target_spp, "target spp,", CHUNK, "spp per render")
    var span = total - target_spp
    var hi = Float32(atof(getenv("GONZALES_OPTIMIZE_MAX", "1.0")))
    if span < 4 * CHUNK:
        raise Error("optimize: --spp must exceed the target spp by several renders, else every iteration reuses the same samples")

    if getenv("GONZALES_ZEROGRAD") != "":
        # At the target the expected gradient is zero; a component far from zero in standard errors is bias.
        _set_albedos(r, target_params, nmat)
        var n = 40
        var sum = unsafe_alloc[Float64](np)
        var sum2 = unsafe_alloc[Float64](np)
        for i in range(np):
            sum[unsafe_offset=i] = 0.0
            sum2[unsafe_offset=i] = 0.0
        for k in range(n):
            var off = target_spp + (2 * CHUNK * k) % (span - 2 * CHUNK)
            r.render(off, off + CHUNK, img, adio_none())
            for i in range(n3):
                resid[unsafe_offset=i] = 2.0 * (img[unsafe_offset=i] - target[unsafe_offset=i]) / Float32(n3) / Float32(CHUNK)
            for i in range(np):
                grad[unsafe_offset=i] = 0.0
            r.render(off + CHUNK, off + 2 * CHUNK, img, ADIO(resid, grad, np, fw, False))
            for i in range(np):
                var g = Float64(grad[unsafe_offset=i])
                sum[unsafe_offset=i] += g
                sum2[unsafe_offset=i] += g * g
        for m in range(nmat):
            for c in range(3):
                var j = 3 * m + c
                var mean = sum[unsafe_offset=j] / Float64(n)
                var var_ = sum2[unsafe_offset=j] / Float64(n) - mean * mean
                var se = sqrt(var_ / Float64(n)) if var_ > 0 else 1e-30
                print("zerograd mat", m, "ch", c, "mean", mean, "z", mean / se)
        return

    if getenv("GONZALES_GRADCHECK") != "":
        # PRB gradient of F(albedo) = sum_px r * I(albedo) against central differences, same samples.
        r.render(target_spp, target_spp + CHUNK, img, adio_none())
        for i in range(n3):
            resid[unsafe_offset=i] = 2.0 * (img[unsafe_offset=i] - target[unsafe_offset=i]) / Float32(n3) / Float32(CHUNK)
        for i in range(np):
            grad[unsafe_offset=i] = 0.0
        var no_rr = ADIO(resid, grad, 0, fw, True)
        r.render(target_spp + CHUNK, target_spp + 2 * CHUNK, img, ADIO(resid, grad, np, fw, True))
        for mat in [a, b]:
            for c in range(3):
                var j = 3 * mat + c
                var p0 = params[unsafe_offset=j]
                var h = Float32(1e-3)
                var f = SIMD[DType.float64, 2](0)
                for side in range(2):
                    params[unsafe_offset=j] = p0 + (h if side == 0 else -h)
                    _set_albedos(r, params, nmat)
                    r.render(target_spp + CHUNK, target_spp + 2 * CHUNK, img, no_rr)
                    var acc = Float64(0)
                    for i in range(n3):
                        acc += Float64(resid[unsafe_offset=i]) * Float64(CHUNK) * Float64(img[unsafe_offset=i])
                    f[side] = acc
                params[unsafe_offset=j] = p0
                _set_albedos(r, params, nmat)
                print("grad mat", mat, "ch", c, "PRB", grad[unsafe_offset=j], "FD", (f[0] - f[1]) / (2.0 * Float64(h)))
        return

    var lr = Float32(0.03)
    var avg = unsafe_alloc[Float32](np)
    for i in range(np):
        avg[unsafe_offset=i] = 0.0
    var n_avg = 0
    for it in range(1, iterations + 1):
        var off = target_spp + (2 * CHUNK * it) % (span - 2 * CHUNK)
        r.render(off, off + CHUNK, img, adio_none())
        var mse = Float32(0)
        for i in range(n3):
            var d = img[unsafe_offset=i] - target[unsafe_offset=i]
            mse += d * d
            resid[unsafe_offset=i] = 2.0 * d / Float32(n3) / Float32(CHUNK)
        for i in range(np):
            grad[unsafe_offset=i] = 0.0
        r.render(off + CHUNK, off + 2 * CHUNK, img,
                ADIO(resid, grad, np, fw, False))
        lr *= 0.99
        var bad = 0
        for i in range(np):
            var g = grad[unsafe_offset=i]
            if not (g == g and abs(g) < Float32(1e30)):
                g = 0.0
                bad += 1
            m1[unsafe_offset=i] = 0.9 * m1[unsafe_offset=i] + 0.1 * g
            m2[unsafe_offset=i] = 0.999 * m2[unsafe_offset=i] + 0.001 * g * g
            var mh = m1[unsafe_offset=i] / (1.0 - Float32(0.9) ** Float32(it))
            var vh = m2[unsafe_offset=i] / (1.0 - Float32(0.999) ** Float32(it))
            var p = params[unsafe_offset=i] - lr * mh / (sqrt(vh) + 1e-12)
            params[unsafe_offset=i] = Float32(0.001) if p < 0.001 else (hi if p > hi else p)
        _set_albedos(r, params, nmat)
        if it > iterations - 50:
            for i in range(np):
                avg[unsafe_offset=i] += params[unsafe_offset=i]
            n_avg += 1
        if it == 1 or it % 20 == 0:
            var line = String("it ", it, " mse ", mse / Float32(n3), " nonfinite ", bad)
            for m in range(nmat):
                line += String(" | ", m, " ", params[unsafe_offset=3 * m], " ", params[unsafe_offset=3 * m + 1], " ",
                               params[unsafe_offset=3 * m + 2])
            print(line)
    for i in range(np):
        avg[unsafe_offset=i] /= Float32(max(n_avg, 1))
    for m in range(nmat):
        print("averaged mat", m, avg[unsafe_offset=3 * m], avg[unsafe_offset=3 * m + 1], avg[unsafe_offset=3 * m + 2],
              "| target", target_params[unsafe_offset=3 * m], target_params[unsafe_offset=3 * m + 1],
              target_params[unsafe_offset=3 * m + 2])
    print("target: mat", a, target_params[unsafe_offset=3 * a], target_params[unsafe_offset=3 * a + 1],
          target_params[unsafe_offset=3 * a + 2], "| mat", b, target_params[unsafe_offset=3 * b],
          target_params[unsafe_offset=3 * b + 1], target_params[unsafe_offset=3 * b + 2])


def _compose(fb: Pointer[Float32, MutUntrackedOrigin], target: Pointer[Float32, MutUntrackedOrigin],
             cur: Pointer[Float32, MutUntrackedOrigin], tp: Pointer[Float32, MutUntrackedOrigin],
             cp: Pointer[Float32, MutUntrackedOrigin], nmat: Int, fw: Int, fh: Int, k: Int, gap: Int, strip: Int):
    """Target | estimate, each scaled k times, over a strip of their albedos."""
    var W = 2 * fw * k + gap
    var H = fh * k + strip
    for i in range(3 * W * H):
        fb[unsafe_offset=i] = 0.02
    for side in range(2):
        var src = target if side == 0 else cur
        var alb = tp if side == 0 else cp
        var x0 = side * (fw * k + gap)
        for y in range(fh * k):
            for x in range(fw * k):
                var s3 = 3 * ((y // k) * fw + x // k)
                var d3 = 3 * (y * W + x0 + x)
                for c in range(3):
                    fb[unsafe_offset=d3 + c] = src[unsafe_offset=s3 + c]
        var sw = fw * k // nmat
        for y in range(fh * k + 4, H - 4):
            for x in range(fw * k):
                var m = min(x // sw, nmat - 1)
                if x % sw < 3:
                    continue
                var d3 = 3 * (y * W + x0 + x)
                for c in range(3):
                    fb[unsafe_offset=d3 + c] = alb[unsafe_offset=3 * m + c]


def optimize_live[R: AlbedoRenderer](mut r: R, nmat: Int, total: Int, fw: Int, fh: Int, a: Int, b: Int) raises:
    """Live inverse rendering in the viewer: T draws new target colours for materials a and b,
    R resets the estimate to the scene, Esc quits."""
    var np = 3 * nmat
    var n3 = 3 * fw * fh
    var target_spp = atol(getenv("GONZALES_TARGET_SPP", "512"))
    var CHUNK = atol(getenv("GONZALES_OPTIMIZE_SPP", "16"))
    var span = total - target_spp
    if span < 4 * CHUNK:
        raise Error("optimize: --spp must exceed the target spp by several renders")
    var k = atol(getenv("GONZALES_LIVE_SCALE", "2"))
    var gap = 8
    var strip = 24
    var W = 2 * fw * k + gap
    var H = fh * k + strip
    var start = unsafe_alloc[Float32](np)
    var params = unsafe_alloc[Float32](np)
    var target_params = unsafe_alloc[Float32](np)
    var grad = unsafe_alloc[Float32](np)
    var m1 = unsafe_alloc[Float32](np)
    var m2 = unsafe_alloc[Float32](np)
    var target = unsafe_alloc[Float32](n3)
    var img = unsafe_alloc[Float32](n3)
    var disp = unsafe_alloc[Float32](n3)
    var resid = unsafe_alloc[Float32](n3)
    var fb = unsafe_alloc[Float32](3 * W * H)
    for m in range(nmat):
        var alb = r.materials()[unsafe_offset=m].albedo
        start[unsafe_offset=3 * m] = alb.r
        start[unsafe_offset=3 * m + 1] = alb.g
        start[unsafe_offset=3 * m + 2] = alb.b
    for i in range(np):
        params[unsafe_offset=i] = start[unsafe_offset=i]
        target_params[unsafe_offset=i] = start[unsafe_offset=i]
    for c in range(3):
        target_params[unsafe_offset=3 * a + c] = start[unsafe_offset=3 * b + c]
        target_params[unsafe_offset=3 * b + c] = start[unsafe_offset=3 * a + c]
    var title = unsafe_alloc[UInt8](32)
    var name = "gonzales inverse rendering"
    var nb = name.as_bytes()
    for i in range(len(nb)):
        title[unsafe_offset=i] = nb[i]
    title[unsafe_offset=len(nb)] = 0
    var v = viewer_create(Int32(W), Int32(H), title, Int32(0))
    title.unsafe_free()
    if Int(v) == 0:
        raise Error("optimize: no viewer window")
    print("Live inverse rendering: T = new target colours, R = reset estimate, Esc = quit")
    seed()
    var retarget = True
    var t = 0
    var it = 0
    while viewer_should_close(v) == 0:
        viewer_poll_events(v)
        var key = Int(viewer_take_key(v))
        if key == 84:   # T
            for c in range(3):
                target_params[unsafe_offset=3 * a + c] = Float32(0.05 + 0.85 * random_float64())
                target_params[unsafe_offset=3 * b + c] = Float32(0.05 + 0.85 * random_float64())
            retarget = True
        elif key == 82:   # R
            for i in range(np):
                params[unsafe_offset=i] = start[unsafe_offset=i]
            _set_albedos(r, params, nmat)
            t = 0
        if retarget:
            _set_albedos(r, target_params, nmat)
            r.render(0, target_spp, target, adio_none())
            _set_albedos(r, params, nmat)
            retarget = False
            t = 0
        if t == 0:
            for i in range(np):
                m1[unsafe_offset=i] = 0.0
                m2[unsafe_offset=i] = 0.0
        t += 1
        it += 1
        var off = target_spp + (2 * CHUNK * it) % (span - 2 * CHUNK)
        r.render(off, off + CHUNK, img, adio_none())
        var mse = Float32(0)
        for i in range(n3):
            var d = img[unsafe_offset=i] - target[unsafe_offset=i]
            mse += d * d
            resid[unsafe_offset=i] = 2.0 * d / Float32(n3) / Float32(CHUNK)
            disp[unsafe_offset=i] = img[unsafe_offset=i] if it == 1 else disp[unsafe_offset=i] + 0.2 * (img[unsafe_offset=i] - disp[unsafe_offset=i])
        for i in range(np):
            grad[unsafe_offset=i] = 0.0
        r.render(off + CHUNK, off + 2 * CHUNK, img, ADIO(resid, grad, np, fw, False))
        for i in range(np):
            var g = grad[unsafe_offset=i]
            if not (g == g and abs(g) < Float32(1e30)):
                g = 0.0
            m1[unsafe_offset=i] = 0.9 * m1[unsafe_offset=i] + 0.1 * g
            m2[unsafe_offset=i] = 0.999 * m2[unsafe_offset=i] + 0.001 * g * g
            var mh = m1[unsafe_offset=i] / (1.0 - Float32(0.9) ** Float32(t))
            var vh = m2[unsafe_offset=i] / (1.0 - Float32(0.999) ** Float32(t))
            var p = params[unsafe_offset=i] - Float32(0.02) * mh / (sqrt(vh) + 1e-12)
            params[unsafe_offset=i] = Float32(0.001) if p < 0.001 else (Float32(1.0) if p > 1.0 else p)
        _set_albedos(r, params, nmat)
        _compose(fb, target, disp, target_params, params, nmat, fw, fh, k, gap, strip)
        viewer_update_framebuffer(v, fb, Int32(W), Int32(H))
        if it % 25 == 0:
            print("it", it, "mse", mse / Float32(n3),
                  "| mat", a, params[unsafe_offset=3 * a], params[unsafe_offset=3 * a + 1], params[unsafe_offset=3 * a + 2],
                  "target", target_params[unsafe_offset=3 * a], target_params[unsafe_offset=3 * a + 1], target_params[unsafe_offset=3 * a + 2],
                  "| mat", b, params[unsafe_offset=3 * b], params[unsafe_offset=3 * b + 1], params[unsafe_offset=3 * b + 2],
                  "target", target_params[unsafe_offset=3 * b], target_params[unsafe_offset=3 * b + 1], target_params[unsafe_offset=3 * b + 2])
    viewer_destroy(v)
