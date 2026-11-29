# Inverse rendering: change materials to make a target, then recover it from the original scene by
# gradient descent, on the CPU or the GPU path tracer. GONZALES_OPTIMIZE_SWAP=a,b swaps two materials'
# albedos (a == b: none); GONZALES_OPTIMIZE_ROUGH=m,alpha gives conductor m another GGX alpha.
# The scene's spp bounds the sample budget.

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
from gonzales.transport.ad_record import AD_NPARAM
from gonzales.transport.render_state import TileResult

comptime P = AD_NPARAM   # per material: albedo rgb, GGX alpha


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
        """Makes changed materials() visible to the renderer."""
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


def _get_params[R: AlbedoRenderer](r: R, params: Pointer[Float32, MutUntrackedOrigin], nmat: Int):
    for m in range(nmat):
        var mat = r.materials()[unsafe_offset=m]
        params[unsafe_offset=P * m] = mat.albedo.r
        params[unsafe_offset=P * m + 1] = mat.albedo.g
        params[unsafe_offset=P * m + 2] = mat.albedo.b
        params[unsafe_offset=P * m + 3] = mat.roughU


def _set_params[R: AlbedoRenderer](mut r: R, params: Pointer[Float32, MutUntrackedOrigin], nmat: Int) raises:
    for m in range(nmat):
        r.materials()[unsafe_offset=m].albedo = RGB(params[unsafe_offset=P * m], params[unsafe_offset=P * m + 1],
                                                    params[unsafe_offset=P * m + 2])
        r.materials()[unsafe_offset=m].roughU = params[unsafe_offset=P * m + 3]
        r.materials()[unsafe_offset=m].roughV = params[unsafe_offset=P * m + 3]
    r.upload()


struct Problem:
    """Which parameters change in the target and which the optimizer moves."""
    var a: Int
    var b: Int
    var rough_mat: Int   # -1: none

    def __init__(out self, a: Int, b: Int) raises:
        self.a = a
        self.b = b
        self.rough_mat = -1
        var rough = getenv("GONZALES_OPTIMIZE_ROUGH")
        if rough != "":
            self.rough_mat = atol(rough.split(",")[0])

    def target(self, start: Pointer[Float32, MutUntrackedOrigin], tp: Pointer[Float32, MutUntrackedOrigin], np: Int) raises:
        for i in range(np):
            tp[unsafe_offset=i] = start[unsafe_offset=i]
        for c in range(3):
            tp[unsafe_offset=P * self.a + c] = start[unsafe_offset=P * self.b + c]
            tp[unsafe_offset=P * self.b + c] = start[unsafe_offset=P * self.a + c]
        if self.rough_mat >= 0:
            tp[unsafe_offset=P * self.rough_mat + 3] = Float32(atof(getenv("GONZALES_OPTIMIZE_ROUGH").split(",")[1]))

    def moves(self, i: Int) -> Bool:
        if i % P == 3:
            return i // P == self.rough_mat
        return self.a != self.b

    def label(self, i: Int) -> String:
        return String("mat ", i // P, " ", "alpha" if i % P == 3 else String("ch ", i % P))


def _clamp(i: Int, p: Float32, hi: Float32) -> Float32:
    if i % P == 3:
        return min(max(p, Float32(0.01)), Float32(1.0))
    return min(max(p, Float32(0.001)), hi)


def optimize_swap_cpu(psc: Pointer[ParsedScene_Mojo, MutUntrackedOrigin], sd: Pointer[SceneView, MutUntrackedOrigin],
                      sobol_matrices: Pointer[UInt32, MutUntrackedOrigin], fw: Int32, fh: Int32,
                      a: Int, b: Int, iterations: Int) raises:
    var r = CpuAlbedoRenderer(psc, sd, sobol_matrices, fw, fh)
    optimize_swap(r, Int(sd[].materialCount), Int(psc[].samples_per_pixel), Int(fw), Int(fh), a, b, iterations)


def optimize_swap[R: AlbedoRenderer](mut r: R, nmat: Int, total: Int, fw: Int, fh: Int,
                                     a: Int, b: Int, iterations: Int) raises:
    var pr = Problem(a, b)
    var np = P * nmat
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
    _get_params(r, params, nmat)
    pr.target(params, target_params, np)
    for i in range(np):
        m1[unsafe_offset=i] = 0.0
        m2[unsafe_offset=i] = 0.0
    _set_params(r, target_params, nmat)
    r.render(0, target_spp, target, adio_none())
    _set_params(r, params, nmat)
    print("optimize: materials", a, "and", b, "swapped, rough mat", pr.rough_mat, ";", nmat, "materials,",
          target_spp, "target spp,", CHUNK, "spp per render")
    var span = total - target_spp
    var hi = Float32(atof(getenv("GONZALES_OPTIMIZE_MAX", "1.0")))
    if span < 4 * CHUNK:
        raise Error("optimize: --spp must exceed the target spp by several renders, else every iteration reuses the same samples")

    if getenv("GONZALES_ZEROGRAD") != "":
        # At the target the expected gradient is zero; a component far from zero in standard errors is bias.
        _set_params(r, target_params, nmat)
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
        for i in range(np):
            if not pr.moves(i):
                continue
            var mean = sum[unsafe_offset=i] / Float64(n)
            var var_ = sum2[unsafe_offset=i] / Float64(n) - mean * mean
            var se = sqrt(var_ / Float64(n)) if var_ > 0 else 1e-30
            print("zerograd", pr.label(i), "mean", mean, "z", mean / se)
        return

    if getenv("GONZALES_GRADCHECK") != "":
        # Replay gradient of F(params) = sum_px r * I(params) against central differences on the same samples.
        # Albedo moves no sampling decision, so the two agree per sample; alpha moves GGX sampling, so they
        # agree in expectation only: use many spp (GONZALES_OPTIMIZE_SPP).
        r.render(target_spp, target_spp + CHUNK, img, adio_none())
        for i in range(n3):
            resid[unsafe_offset=i] = 2.0 * (img[unsafe_offset=i] - target[unsafe_offset=i]) / Float32(n3) / Float32(CHUNK)
        for i in range(np):
            grad[unsafe_offset=i] = 0.0
        var no_rr = ADIO(resid, grad, 0, fw, True)
        r.render(target_spp + CHUNK, target_spp + 2 * CHUNK, img, ADIO(resid, grad, np, fw, True))
        for j in range(np):
            if not pr.moves(j) or (j // P != a and j // P != b and j // P != pr.rough_mat):
                continue
            var p0 = params[unsafe_offset=j]
            var h = Float32(atof(getenv("GONZALES_GRADCHECK_H", "1e-3")))
            var f = SIMD[DType.float64, 2](0)
            for side in range(2):
                params[unsafe_offset=j] = p0 + (h if side == 0 else -h)
                _set_params(r, params, nmat)
                r.render(target_spp + CHUNK, target_spp + 2 * CHUNK, img, no_rr)
                var acc = Float64(0)
                for i in range(n3):
                    acc += Float64(resid[unsafe_offset=i]) * Float64(CHUNK) * Float64(img[unsafe_offset=i])
                f[side] = acc
            params[unsafe_offset=j] = p0
            _set_params(r, params, nmat)
            print("grad", pr.label(j), "PRB", grad[unsafe_offset=j], "FD", (f[0] - f[1]) / (2.0 * Float64(h)))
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
        r.render(off + CHUNK, off + 2 * CHUNK, img, ADIO(resid, grad, np, fw, False))
        lr *= 0.99
        var bad = 0
        for i in range(np):
            if not pr.moves(i):
                continue
            var g = grad[unsafe_offset=i]
            if not (g == g and abs(g) < Float32(1e30)):
                g = 0.0
                bad += 1
            m1[unsafe_offset=i] = 0.9 * m1[unsafe_offset=i] + 0.1 * g
            m2[unsafe_offset=i] = 0.999 * m2[unsafe_offset=i] + 0.001 * g * g
            var mh = m1[unsafe_offset=i] / (1.0 - Float32(0.9) ** Float32(it))
            var vh = m2[unsafe_offset=i] / (1.0 - Float32(0.999) ** Float32(it))
            params[unsafe_offset=i] = _clamp(i, params[unsafe_offset=i] - lr * mh / (sqrt(vh) + 1e-12), hi)
        _set_params(r, params, nmat)
        if it > iterations - 50:
            for i in range(np):
                avg[unsafe_offset=i] += params[unsafe_offset=i]
            n_avg += 1
        if it == 1 or it % 20 == 0:
            var line = String("it ", it, " mse ", mse / Float32(n3), " nonfinite ", bad)
            for m in range(nmat):
                line += String(" | ", m, " ", params[unsafe_offset=P * m], " ", params[unsafe_offset=P * m + 1], " ",
                               params[unsafe_offset=P * m + 2])
                if m == pr.rough_mat:
                    line += String(" alpha ", params[unsafe_offset=P * m + 3])
            print(line)
    for i in range(np):
        avg[unsafe_offset=i] /= Float32(max(n_avg, 1))
    for m in range(nmat):
        print("averaged mat", m, avg[unsafe_offset=P * m], avg[unsafe_offset=P * m + 1], avg[unsafe_offset=P * m + 2],
              "alpha", avg[unsafe_offset=P * m + 3],
              "| target", target_params[unsafe_offset=P * m], target_params[unsafe_offset=P * m + 1],
              target_params[unsafe_offset=P * m + 2], "alpha", target_params[unsafe_offset=P * m + 3])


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
                    fb[unsafe_offset=d3 + c] = alb[unsafe_offset=P * m + c]


def optimize_live[R: AlbedoRenderer](mut r: R, nmat: Int, total: Int, fw: Int, fh: Int, a: Int, b: Int) raises:
    """Live inverse rendering in the viewer: T draws new targets, R resets the estimate to the scene, Esc quits."""
    var pr = Problem(a, b)
    var np = P * nmat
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
    _get_params(r, start, nmat)
    for i in range(np):
        params[unsafe_offset=i] = start[unsafe_offset=i]
    pr.target(start, target_params, np)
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
    print("Live inverse rendering: T = new targets, R = reset estimate, Esc = quit")
    seed()
    var retarget = True
    var t = 0
    var it = 0
    while viewer_should_close(v) == 0:
        viewer_poll_events(v)
        var key = Int(viewer_take_key(v))
        if key == 84:   # T
            for i in range(np):
                if pr.moves(i):
                    target_params[unsafe_offset=i] = Float32(0.03 + 0.5 * random_float64()) if i % P == 3 \
                                                     else Float32(0.05 + 0.85 * random_float64())
            retarget = True
        elif key == 82:   # R
            for i in range(np):
                params[unsafe_offset=i] = start[unsafe_offset=i]
            _set_params(r, params, nmat)
            t = 0
        if retarget:
            _set_params(r, target_params, nmat)
            r.render(0, target_spp, target, adio_none())
            _set_params(r, params, nmat)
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
            if not pr.moves(i):
                continue
            var g = grad[unsafe_offset=i]
            if not (g == g and abs(g) < Float32(1e30)):
                g = 0.0
            m1[unsafe_offset=i] = 0.9 * m1[unsafe_offset=i] + 0.1 * g
            m2[unsafe_offset=i] = 0.999 * m2[unsafe_offset=i] + 0.001 * g * g
            var mh = m1[unsafe_offset=i] / (1.0 - Float32(0.9) ** Float32(t))
            var vh = m2[unsafe_offset=i] / (1.0 - Float32(0.999) ** Float32(t))
            params[unsafe_offset=i] = _clamp(i, params[unsafe_offset=i] - Float32(0.02) * mh / (sqrt(vh) + 1e-12), Float32(1.0))
        _set_params(r, params, nmat)
        _compose(fb, target, disp, target_params, params, nmat, fw, fh, k, gap, strip)
        viewer_update_framebuffer(v, fb, Int32(W), Int32(H))
        if it % 25 == 0:
            var line = String("it ", it, " mse ", mse / Float32(n3))
            for i in range(np):
                if pr.moves(i) and (i // P == a or i // P == b or i // P == pr.rough_mat):
                    line += String(" | ", pr.label(i), " ", params[unsafe_offset=i], " -> ", target_params[unsafe_offset=i])
            print(line)
    viewer_destroy(v)
