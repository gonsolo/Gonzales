from std.ffi import external_call
from std.math import sqrt, cos, sin
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc
from std.sys import argv

comptime W = 64
comptime H = 64
comptime MAXD = 5
comptime NPARAM = 15  # 5 walls x RGB: left, right, floor, ceiling, back
comptime LE = 12.0
comptime Color = SIMD[DType.float64, 4]
comptime FPtr = Pointer[Float64, MutUntrackedOrigin]


def mix(x: UInt64) -> UInt64:
    var z = x + UInt64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> 31)


def rnd(key: UInt64, d: Int) -> Float64:
    var h = mix(key ^ (UInt64(d) * UInt64(0x632BE59BD9B4E019)))
    return Float64(h >> 11) * (1.0 / 9007199254740992.0)


@fieldwise_init
struct Ray(Copyable, Movable):
    var ox: Float64
    var oy: Float64
    var oz: Float64
    var dx: Float64
    var dy: Float64
    var dz: Float64
    var sgn: Float64


def camera_ray(px: Int, py: Int, key: UInt64, mut r: Ray) -> Bool:
    var dx = ((Float64(px) + rnd(key, 0)) / Float64(W) - 0.5) * 0.8
    var dy = (0.5 - (Float64(py) + rnd(key, 1)) / Float64(H)) * 0.8
    var inv = 1.0 / sqrt(dx * dx + dy * dy + 1.0)
    r.dx = dx * inv
    r.dy = dy * inv
    r.dz = inv
    # Camera at (0.5, 0.5, -1.4); enter the box through its open front z = 0.
    var t0 = 1.4 / r.dz
    r.ox = 0.5 + t0 * r.dx
    r.oy = 0.5 + t0 * r.dy
    r.oz = 0.0
    return r.ox >= 0.0 and r.ox <= 1.0 and r.oy >= 0.0 and r.oy <= 1.0


def hit(mut r: Ray, mut axis: Int) -> Int:
    """Moves r to its exit point from the box; returns the wall, -1 for the open front, 5 for the light."""
    var tx = ((1.0 if r.dx > 0.0 else 0.0) - r.ox) / r.dx
    var ty = ((1.0 if r.dy > 0.0 else 0.0) - r.oy) / r.dy
    var tz = ((1.0 if r.dz > 0.0 else 0.0) - r.oz) / r.dz
    axis = 0
    var t = tx
    if ty < t:
        axis = 1
        t = ty
    if tz < t:
        axis = 2
        t = tz
    r.ox += t * r.dx
    r.oy += t * r.dy
    r.oz += t * r.dz
    if axis == 0:
        r.sgn = 1.0 if r.dx < 0.0 else -1.0
        return 0 if r.dx < 0.0 else 1
    if axis == 1:
        r.sgn = 1.0 if r.dy < 0.0 else -1.0
        if r.dy < 0.0:
            return 2
        if r.ox > 0.35 and r.ox < 0.65 and r.oz > 0.35 and r.oz < 0.65:
            return 5
        return 3
    if r.dz < 0.0:
        return -1
    r.sgn = -1.0
    return 4


def bounce(mut r: Ray, axis: Int, key: UInt64, depth: Int):
    # Cosine-weighted: cos/pdf cancels the 1/pi of the Lambertian BRDF, so f/p = albedo.
    var r1 = rnd(key, 2 + 2 * depth)
    var r2 = rnd(key, 3 + 2 * depth)
    var sr = sqrt(r2)
    var a = 6.283185307179586 * r1
    var la = cos(a) * sr
    var lb = sin(a) * sr
    var ln = sqrt(1.0 - r2) * r.sgn
    if axis == 0:
        r.dx = ln
        r.dy = la
        r.dz = lb
        r.ox += r.sgn * 1e-7
    elif axis == 1:
        r.dx = la
        r.dy = ln
        r.dz = lb
        r.oy += r.sgn * 1e-7
    else:
        r.dx = la
        r.dy = lb
        r.dz = ln
        r.oz += r.sgn * 1e-7


def bsdf_weight(params: FPtr, wall: Int) -> Color:
    return Color(params[3 * wall], params[3 * wall + 1], params[3 * wall + 2], 0.0)


def trace(params: FPtr, px: Int, py: Int, key: UInt64) -> Color:
    var r = Ray(0, 0, 0, 0, 0, 0, 0)
    var axis = 0
    var L = Color(0)
    if not camera_ray(px, py, key, r):
        return L
    var thr = Color(1.0, 1.0, 1.0, 0.0)
    for depth in range(MAXD):
        var wall = hit(r, axis)
        if wall < 0:
            break
        if wall == 5:
            L += thr * LE
            break
        thr *= bsdf_weight(params, wall)
        bounce(r, axis, key, depth)
    return L


@export
def vertex_term(params: FPtr, wall: Int, adj: FPtr) abi("C") -> Float64:
    var f = bsdf_weight(params, wall)
    return adj[0] * f[0] + adj[1] * f[1] + adj[2] * f[2]


def replay(params: FPtr, dparams: FPtr, px: Int, py: Int, key: UInt64, L: Color, adj: Color,
           buf: FPtr, dbuf: FPtr):
    """PRB: walk the same path again; Lrest = radiance still to come, times throughput."""
    var r = Ray(0, 0, 0, 0, 0, 0, 0)
    var axis = 0
    if not camera_ray(px, py, key, r):
        return
    var Lrest = L
    var thr = Color(1.0, 1.0, 1.0, 0.0)
    for depth in range(MAXD):
        var wall = hit(r, axis)
        if wall < 0:
            break
        if wall == 5:
            Lrest -= thr * LE  # Le has no parameters; only remove its share
            break
        var w = bsdf_weight(params, wall)
        # Lrest = thr * w * Lo_next, so dL/dw = thr * Lo_next = Lrest / w.
        for c in range(3):
            buf[c] = adj[c] * Lrest[c] / w[c] if w[c] != 0.0 else 0.0
        external_call["__enzyme_autodiff_vertex", NoneType](vertex_term, params, dparams, wall, buf, dbuf)
        thr *= w
        bounce(r, axis, key, depth)


def pixel_key(px: Int, py: Int, s: Int, seed: Int) -> UInt64:
    return mix(UInt64(seed) * UInt64(0x100000001B3) ^ UInt64(((py * W + px) << 16) + s))


def render(params: FPtr, img: FPtr, seed: Int, spp: Int):
    for py in range(H):
        for px in range(W):
            var c = Color(0)
            for s in range(spp):
                c += trace(params, px, py, pixel_key(px, py, s, seed))
            c /= Float64(spp)
            var i = 3 * (py * W + px)
            img[i] = c[0]
            img[i + 1] = c[1]
            img[i + 2] = c[2]


@export
def lin(params: FPtr, resid: FPtr, seed: Int, spp: Int) abi("C") -> Float64:
    var acc = 0.0
    for py in range(H):
        for px in range(W):
            var c = Color(0)
            for s in range(spp):
                c += trace(params, px, py, pixel_key(px, py, s, seed))
            c /= Float64(spp)
            var i = 3 * (py * W + px)
            acc += resid[i] * c[0] + resid[i + 1] * c[1] + resid[i + 2] * c[2]
    return acc


def grad_tape(params: FPtr, dparams: FPtr, resid: FPtr, dresid: FPtr, seed: Int, spp: Int):
    external_call["__enzyme_autodiff_tape", NoneType](lin, params, dparams, resid, dresid, seed, spp)


def grad_prb(params: FPtr, dparams: FPtr, resid: FPtr, buf: FPtr, seed: Int, spp: Int):
    for py in range(H):
        for px in range(W):
            var i = 3 * (py * W + px)
            var adj = Color(resid[i], resid[i + 1], resid[i + 2], 0.0) / Float64(spp)
            for s in range(spp):
                var key = pixel_key(px, py, s, seed)
                var L = trace(params, px, py, key)
                replay(params, dparams, px, py, key, L, adj, buf, buf + 3)


def mse(a: FPtr, b: FPtr) -> Float64:
    var acc = 0.0
    for i in range(3 * W * H):
        acc += (a[i] - b[i]) ** 2
    return acc / Float64(3 * W * H)


def write_ppm(path: String, img: FPtr) raises:
    var s = String("P3\n", W, " ", H, "\n255\n")
    for i in range(3 * W * H):
        var v = img[i]
        v = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
        s += String(Int(255.0 * v ** (1.0 / 2.2) + 0.5), " ")
    with open(path, "w") as f:
        f.write(s)


def set_scene(p: FPtr, flipped: Bool):
    var red = Color(0.63, 0.065, 0.05, 0.0)
    var green = Color(0.14, 0.45, 0.091, 0.0)
    var l = green if flipped else red
    var r = red if flipped else green
    for c in range(3):
        p[c] = l[c]
        p[3 + c] = r[c]
        p[6 + c] = 0.725
        p[9 + c] = 0.725
        p[12 + c] = 0.725


def residual(params: FPtr, img: FPtr, target: FPtr, seed: Int, spp: Int):
    render(params, img, seed, spp)
    for i in range(3 * W * H):
        img[i] = 2.0 * (img[i] - target[i]) / Float64(3 * W * H)


def zero(p: FPtr, n: Int):
    for i in range(n):
        p[i] = 0.0


def main() raises:
    var args = argv()
    var mode = String(args[1]) if len(args) > 1 else String("prb")
    var params = unsafe_alloc[Float64](NPARAM)
    var dparams = unsafe_alloc[Float64](NPARAM)
    var dtape = unsafe_alloc[Float64](NPARAM)
    var m = unsafe_alloc[Float64](NPARAM)
    var v = unsafe_alloc[Float64](NPARAM)
    var buf = unsafe_alloc[Float64](6)
    var target = unsafe_alloc[Float64](3 * W * H)
    var dtarget = unsafe_alloc[Float64](3 * W * H)
    var img = unsafe_alloc[Float64](3 * W * H)

    set_scene(params, True)
    render(params, target, 999, 256)
    set_scene(params, False)

    if mode == "check":
        residual(params, img, target, 7, 4)
        zero(dtape, NPARAM)
        zero(dparams, NPARAM)
        grad_tape(params, dtape, img, dtarget, 8, 4)
        grad_prb(params, dparams, img, buf, 8, 4)
        var worst = 0.0
        for i in range(NPARAM):
            var rel = abs(dparams[i] - dtape[i]) / abs(dtape[i])
            worst = max(worst, rel)
            print("grad", i, "tape", dtape[i], "prb", dparams[i], "rel", rel)
        print("worst relative difference:", worst)
        var worst_fd = 0.0
        for i in range(NPARAM):
            var p0 = params[i]
            params[i] = p0 + 1e-5
            var up = lin(params, img, 8, 4)
            params[i] = p0 - 1e-5
            var down = lin(params, img, 8, 4)
            params[i] = p0
            var fd = (up - down) / 2e-5
            worst_fd = max(worst_fd, abs(fd - dtape[i]) / abs(dtape[i]))
        print("worst relative difference to finite differences:", worst_fd)
        return
    if mode == "memtape" or mode == "memprb":
        residual(params, img, target, 7, 4)
        zero(dparams, NPARAM)
        if mode == "memtape":
            grad_tape(params, dparams, img, dtarget, 8, 64)
        else:
            grad_prb(params, dparams, img, buf, 8, 64)
        print(mode, "left-red gradient", dparams[0])
        return

    write_ppm("target.ppm", target)
    render(params, img, 999, 64)
    write_ppm("initial.ppm", img)
    zero(m, NPARAM)
    zero(v, NPARAM)
    var lr = 0.03
    var b1 = 0.9
    var b2 = 0.999
    for it in range(1, 201):
        zero(dparams, NPARAM)
        lr *= 0.98
        residual(params, img, target, 2 * it, 4)
        if mode == "tape":
            grad_tape(params, dparams, img, dtarget, 2 * it + 1, 4)
        else:
            grad_prb(params, dparams, img, buf, 2 * it + 1, 4)
        for i in range(NPARAM):
            var g = dparams[i]
            m[i] = b1 * m[i] + (1.0 - b1) * g
            v[i] = b2 * v[i] + (1.0 - b2) * g * g
            var mh = m[i] / (1.0 - b1 ** Float64(it))
            var vh = v[i] / (1.0 - b2 ** Float64(it))
            var p = params[i] - lr * mh / (sqrt(vh) + 1e-12)
            params[i] = 1e-3 if p < 1e-3 else (1.0 if p > 1.0 else p)
        if it == 1 or it % 50 == 0:
            render(params, img, 999, 64)
            print("it", it, "mse64", mse(img, target),
                  "left", params[0], params[1], params[2],
                  "right", params[3], params[4], params[5],
                  "floor", params[6], params[7], params[8])
    render(params, img, 999, 64)
    write_ppm("final.ppm", img)
