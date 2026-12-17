# Displaced Catmull-Clark meshes from a displacement Ptex (its cage in the meta data): patches, height chains and
# nodes from src/oiio/disp.cc, sub-square levels per patch, the welded corner grid (displaced_patches.mojo).

from std.ffi import external_call
from std.os import getenv
from std.time import perf_counter_ns
from std.sys.info import size_of
from max.gpu.host import DeviceBuffer, DeviceContext
from gonzales.scene.accel.dev_buf import dev_buf
from std.math import max, min, sqrt
from std.memory.alloc import unsafe_alloc
from max.algorithm import parallelize
from gonzales.core.geometry import Vec3f, Point2f, Bounds2f, dot
from gonzales.scene.shapes.patches import BezierPatch
from gonzales.scene.shapes.displaced_patches import DispSurface, SubdivSurface, Levels, LEVELS, make_levels, patch_box, \
    corner_off, corner_step, corner_grid, weld_corner_grid, sub_base_error


@fieldwise_init
struct DispOptions(TrivialRegisterPassable):
    """The camera (eye, pixel angle; pixel 0: none) and the level choices: height levels kept down to `lod` pixels
    (0: all), sub-squares about `tps` texels a side but no smaller than `pps` pixels (0: off), at least level `lmin`;
    `grid` >= 0 fixes the level. Outside the view cone (axis `fwd`, cosine `cos_cone`; < -1: none) a patch counts as `far`
    times farther away."""
    var eye: Vec3f
    var fwd: Vec3f
    var cos_cone: Float32
    var far: Float32
    var pixel: Float32
    var lod: Float32
    var pps: Float32
    var tps: Float32
    var lmin: Int
    var grid: Int
    var weld: Bool
    var eps: Float32      # > 0: patches refine until their bilinear base is within eps / 2 pixels of the limit surface
    var hscale: Float32   # world units per height byte, for that bound


@fieldwise_init
struct DispMesh(Copyable, Movable):
    """One displaced mesh's host data, patches sorted by sub-square level."""
    var np: Int
    var nf: Int
    var npyr: Int
    var nchain: Int
    var ncg: Int
    var texels: Int
    var patches: Pointer[BezierPatch, MutUntrackedOrigin]
    var sq: Pointer[Float32, MutUntrackedOrigin]
    var face: Pointer[Int32, MutUntrackedOrigin]
    var hdr: Pointer[Int32, MutUntrackedOrigin]
    var pyr: Pointer[UInt8, MutUntrackedOrigin]
    var chain_off: Pointer[Int32, MutUntrackedOrigin]
    var chain: Pointer[UInt8, MutUntrackedOrigin]
    var fm: Pointer[Float32, MutUntrackedOrigin]
    var greg: Pointer[UInt8, MutUntrackedOrigin]
    var corners: Pointer[Float32, MutUntrackedOrigin]
    var face_off: Pointer[Int32, MutUntrackedOrigin]     # per Ptex face its patches in face_patch (nf + 1)
    var face_patch: Pointer[Int32, MutUntrackedOrigin]
    var lv: Levels
    var lvp: Pointer[Levels, MutUntrackedOrigin]   # a copy for its surfaces
    var lo: Vec3f
    var hi: Vec3f

    def surface(self, scale: Float32, cam: Vec3f, pixel: Float32, leaf_mode: Int32) -> DispSurface:
        return DispSurface(self.patches, self.sq, self.face, self.hdr, self.pyr, scale, cam, pixel, self.chain_off, self.chain,
                           self.fm, self.greg, self.lvp, leaf_mode, self.corners)

    def subdiv(self, scale: Float32, cam: Vec3f, pixel: Float32) -> SubdivSurface:
        return SubdivSurface(self.surface(scale, cam, pixel, Int32(5)), self.face_off, self.face_patch, Int64(self.nf),
                             Int64(self.npyr), Int64(self.nchain))

    def prims(self) -> Int:
        return Int(self.lv.prim[LEVELS])

    def free(self):
        self.patches.unsafe_free(); self.sq.unsafe_free(); self.face.unsafe_free(); self.hdr.unsafe_free(); self.pyr.unsafe_free()
        self.chain_off.unsafe_free(); self.chain.unsafe_free(); self.fm.unsafe_free(); self.greg.unsafe_free(); self.corners.unsafe_free()
        self.face_off.unsafe_free(); self.face_patch.unsafe_free(); self.lvp.unsafe_free()


def empty_disp_mesh() -> DispMesh:
    """A mesh that failed to load: no patches."""
    var lv = Levels(SIMD[DType.int32, 8](0), SIMD[DType.int32, 8](0), SIMD[DType.int32, 8](0))
    return DispMesh(0, 0, 0, 0, 0, 0, Pointer[BezierPatch, MutUntrackedOrigin].unsafe_dangling(), Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(), Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling(), Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling(), Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling(), Pointer[Float32, MutUntrackedOrigin].unsafe_dangling(),
                    Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(), Pointer[Int32, MutUntrackedOrigin].unsafe_dangling(), lv,
                    Pointer[Levels, MutUntrackedOrigin].unsafe_dangling(), Vec3f(0, 0, 0), Vec3f(0, 0, 0))


def _put[T: AnyType](ctx: DeviceContext, mut bufs: List[DeviceBuffer[DType.uint8]], src: Pointer[T, MutUntrackedOrigin],
                     n: Int) raises -> Pointer[T, MutUntrackedOrigin]:
    """n elements to the device (dev_buf: in GONZALES_GPU_LOG's table), kept alive in bufs."""
    var buf = dev_buf(ctx, max(n, 1) * size_of[T]())
    if n > 0:
        ctx.enqueue_copy(buf, src.unsafe_bitcast[UInt8]())
    var p = buf.unsafe_ptr().unsafe_bitcast[T]().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    bufs.append(buf^)
    return p


def upload_surface(ctx: DeviceContext, mut bufs: List[DeviceBuffer[DType.uint8]], d: DispSurface, nf: Int, npyr: Int,
                   nchain: Int) raises -> DispSurface:
    """Host surface d with its arrays on the device; scale, camera and leaf mode as they are."""
    var np = Int(d.lv[].patch[LEVELS]); var ncg = Int(d.lv[].corner[LEVELS])
    return DispSurface(_put(ctx, bufs, d.patches, np), _put(ctx, bufs, d.sq, 3 * np), _put(ctx, bufs, d.face, np),
                       _put(ctx, bufs, d.hdr, 3 * nf), _put(ctx, bufs, d.pyr, npyr), d.scale, d.cam, d.pixel,
                       _put(ctx, bufs, d.chain_off, nf), _put(ctx, bufs, d.chain, nchain), _put(ctx, bufs, d.fm, 12 * np),
                       _put(ctx, bufs, d.greg, np), _put(ctx, bufs, d.lv, 1), d.leaf_mode, _put(ctx, bufs, d.corners, ncg))


def upload_subdiv(ctx: DeviceContext, mut bufs: List[DeviceBuffer[DType.uint8]], s: SubdivSurface) raises -> SubdivSurface:
    """A host SubdivSurface on the device."""
    var nf = Int(s.nf); var np = Int(s.d.lv[].patch[LEVELS])
    return SubdivSurface(upload_surface(ctx, bufs, s.d, nf, Int(s.npyr), Int(s.nchain)), _put(ctx, bufs, s.face_off, nf + 1),
                         _put(ctx, bufs, s.face_patch, np), s.nf, s.npyr, s.nchain)


def _cstr(s: String) -> Pointer[UInt8, MutUntrackedOrigin]:
    var c = unsafe_alloc[UInt8](s.byte_length() + 1)
    for i in range(s.byte_length()):
        c[unsafe_offset=i] = s.unsafe_ptr()[unsafe_offset=i]
    c[unsafe_offset=s.byte_length()] = UInt8(0)
    return c


def in_cone(eye: Vec3f, fwd: Vec3f, cos_cone: Float32, c: Vec3f, r: Float32) -> Bool:
    """Whether the sphere (c, r) reaches into the view cone from eye along fwd with half-angle cosine cos_cone (< -1: no cone)."""
    if cos_cone < Float32(-1):
        return True
    var v = c - eye; var d = sqrt(dot(v, v))
    if d <= r:
        return True
    var sa = r / d; var ca = sqrt(max(Float32(1) - sa * sa, Float32(0)))
    var sh = sqrt(max(Float32(1) - cos_cone * cos_cone, Float32(0)))
    return dot(v, fwd) / d >= cos_cone * ca - sh * sa


def disp_bounds(ptx: String) raises -> Tuple[Vec3f, Vec3f]:
    """The cage's box, from the meta data only."""
    var c = _cstr(ptx); var bb = unsafe_alloc[Float32](6)
    var ok = external_call["disp_bounds", Int32](c, bb)
    var r = (Vec3f(bb[unsafe_offset=0], bb[unsafe_offset=1], bb[unsafe_offset=2]), Vec3f(bb[unsafe_offset=3], bb[unsafe_offset=4], bb[unsafe_offset=5]))
    c.unsafe_free(); bb.unsafe_free()
    if ok == 0:
        raise Error("cannot read " + ptx)
    return r


def disp_levels(np: Int, patches: Pointer[BezierPatch, MutUntrackedOrigin], sq: Pointer[Float32, MutUntrackedOrigin],
                face: Pointer[Int32, MutUntrackedOrigin], hdr: Pointer[Int32, MutUntrackedOrigin], fdrop: Pointer[UInt8, MutUntrackedOrigin],
                o: DispOptions, dt: DispSurface) -> List[Int]:
    """Each patch's sub-square level, from its full Ptex resolution (dropped height levels keep the grid); with o.eps, finer
    until every sub-square's bilinear base is within eps / 2 pixels of the limit surface (dt: the surface for that bound).
    Half: a finer patch's edge to a coarser one follows the coarser side's points, which are within eps / 2 themselves."""
    var lev = List[Int](length=np, fill=0)
    var lp = lev.unsafe_ptr()
    var capped = List[UInt8](length=np, fill=0)
    var cp = capped.unsafe_ptr()
    var qerr = Float32(0)
    if o.eps > Float32(0):   # the corner grid's 16-bit positions (disp_build.load_disp_mesh)
        var pext = Float32(0)
        for p in range(np):
            var b = patch_box(dt, p)
            pext = max(pext, max(b[1].x - b[0].x, max(b[1].y - b[0].y, b[1].z - b[0].z)))
        qerr = Float32(0.8660254) * corner_step(pext)
    def one(p: Int) {imm}:
        var l = 0
        if o.grid >= 0:
            l = min(o.grid, LEVELS - 1)
        else:
            var f = Int(face[unsafe_offset=p])
            var side = sq[unsafe_offset=3 * p + 2] * Float32(1 << (max(Int(hdr[unsafe_offset=3 * f + 1]), Int(hdr[unsafe_offset=3 * f + 2])) + Int(fdrop[unsafe_offset=f])))
            while l < LEVELS - 1 and Float32(1 << (l + 1)) * o.tps <= side * Float32(1.41421356):
                l += 1
            if o.pps > Float32(0) and o.pixel > Float32(0):   # the patch's control box in pixels at its nearest point to the eye
                var b = patches[unsafe_offset=p]
                var lo = Vec3f(b.x.reduce_min(), b.y.reduce_min(), b.z.reduce_min()); var hi = Vec3f(b.x.reduce_max(), b.y.reduce_max(), b.z.reduce_max())
                var dx = max(max(lo.x - o.eye.x, o.eye.x - hi.x), Float32(0)); var dy = max(max(lo.y - o.eye.y, o.eye.y - hi.y), Float32(0))
                var dz = max(max(lo.z - o.eye.z, o.eye.z - hi.z), Float32(0)); var e = hi - lo; var ext = sqrt(dot(e, e))
                var px = ext / (o.pixel * max(sqrt(dx * dx + dy * dy + dz * dz), Float32(1e-3) * ext))
                if not in_cone(o.eye, o.fwd, o.cos_cone, (lo + hi) * Float32(0.5), Float32(0.5) * ext):
                    px /= o.far
                while l > 0 and px / Float32(1 << l) < o.pps:
                    l -= 1
            l = max(l, min(o.lmin, LEVELS - 1))
            if o.eps > Float32(0) and o.pixel > Float32(0):
                var err = _level_error_px(dt, p, l, o, qerr)
                while l < LEVELS - 1 and err > Float32(0.5) * o.eps:
                    l += 1
                    err = _level_error_px(dt, p, l, o, qerr)
                if err > Float32(0.5) * o.eps:
                    cp[unsafe_offset=p] = UInt8(1)
        lp[unsafe_offset=p] = l
    parallelize(one, np)
    if o.eps > Float32(0) and o.pixel > Float32(0):
        var k = 0
        for p in range(np):
            k += Int(capped[p])
        print("subdiv displacement: bilinear base within", o.eps, "px of the limit surface except", k, "of", np, "patches at the finest level")
    return lev^


def _level_error_px(dt: DispSurface, p: Int, l: Int, o: DispOptions, qerr: Float32) -> Float32:
    """The largest bilinear-base error bound (sub_base_error, plus the corners' quantization) of patch p's level-l
    sub-squares, in pixels at each one's nearest point to the eye."""
    var n = 1 << l; var w = Float32(1) / Float32(n); var worst = Float32(0)
    for j in range(n):
        for i in range(n):
            var r = sub_base_error(dt, p, Bounds2f(Point2f(Float32(i) * w, Float32(j) * w), Point2f(Float32(i + 1) * w, Float32(j + 1) * w)))
            var lo = r[2]; var hi = r[3]
            var dx = max(max(lo.x - o.eye.x, o.eye.x - hi.x), Float32(0)); var dy = max(max(lo.y - o.eye.y, o.eye.y - hi.y), Float32(0))
            var dz = max(max(lo.z - o.eye.z, o.eye.z - hi.z), Float32(0))
            worst = max(worst, (r[0] + r[1] + qerr) / (o.pixel * max(sqrt(dx * dx + dy * dy + dz * dz), Float32(1e-6))))
    return worst


def load_disp_mesh(ptx: String, o: DispOptions, corners: Int = 0, cache: Int = 0, drops: Int = 0) raises -> DispMesh:
    """The displaced mesh of `ptx` for options `o`; corners (an address, 0: the Ptex's own cage): the mesh's positions, 12
    floats a Ptex face in its (u, v) corner order, for a pose of the cage (src/oiio/disp.cc disp_open); drops (an address, with
    a cache): each face's dropped finest levels, 1 Int32 a face, instead of the view's."""
    var tm = List[Int](); tm.append(Int(perf_counter_ns()))   # DISP_TIMES=1: the phases in ms
    var c = _cstr(ptx)
    var counts = unsafe_alloc[Int64](4)
    var view = unsafe_alloc[Float32](10)
    view[unsafe_offset=0] = o.eye.x; view[unsafe_offset=1] = o.eye.y; view[unsafe_offset=2] = o.eye.z
    view[unsafe_offset=3] = o.pixel; view[unsafe_offset=4] = o.lod if o.pixel > Float32(0) else Float32(0)
    view[unsafe_offset=5] = o.fwd.x; view[unsafe_offset=6] = o.fwd.y; view[unsafe_offset=7] = o.fwd.z
    view[unsafe_offset=8] = o.cos_cone; view[unsafe_offset=9] = o.far
    var hd: Int
    if cache != 0 and drops != 0:
        hd = external_call["disp_cache_drops", Int](cache, counts, drops)
    elif cache != 0:
        hd = external_call["disp_cache_view", Int](cache, counts, view)
    else:
        hd = external_call["disp_open", Int](c, Int32(2), counts, view, corners)
    tm.append(Int(perf_counter_ns()))
    c.unsafe_free(); view.unsafe_free()
    if hd == 0:
        raise Error("cannot read " + ptx)
    var np = Int(counts[unsafe_offset=0]); var nf = Int(counts[unsafe_offset=1]); var npyr = Int(counts[unsafe_offset=2]); var nchain = Int(counts[unsafe_offset=3])
    counts.unsafe_free()
    var cpf = unsafe_alloc[Float32](48 * np)
    var sq = unsafe_alloc[Float32](3 * np); var face = unsafe_alloc[Int32](np)
    var hdr = unsafe_alloc[Int32](3 * nf); var pyr = unsafe_alloc[UInt8](max(npyr, 1)); var cbox = unsafe_alloc[Float32](6)
    var chain_off = unsafe_alloc[Int32](nf); var chain = unsafe_alloc[UInt8](max(nchain, 1))
    external_call["disp_take_chains", NoneType](hd, chain_off, chain)
    var fm = unsafe_alloc[Float32](12 * np); var greg = unsafe_alloc[UInt8](np)
    external_call["disp_take_gregory", NoneType](hd, fm, greg)
    var fdrop = unsafe_alloc[UInt8](nf)
    external_call["disp_take_drop", NoneType](hd, fdrop)
    external_call["disp_take", NoneType](hd, cpf, sq, face, hdr, pyr, cbox)
    var patches = unsafe_alloc[BezierPatch](np)
    for p in range(np):
        var x = SIMD[DType.float32, 16](0); var y = SIMD[DType.float32, 16](0); var z = SIMD[DType.float32, 16](0)
        for k in range(16):
            x[k] = cpf[unsafe_offset=48 * p + 3 * k]; y[k] = cpf[unsafe_offset=48 * p + 3 * k + 1]; z[k] = cpf[unsafe_offset=48 * p + 3 * k + 2]
        patches[unsafe_offset=p] = BezierPatch(x, y, z)
    cpf.unsafe_free()
    var dt = DispSurface(patches, sq, face, hdr, pyr, o.hscale, o.eye, o.pixel, chain_off, chain, fm, greg,
                         Pointer[Levels, MutUntrackedOrigin].unsafe_dangling(), Int32(5), Pointer[Float32, MutUntrackedOrigin].unsafe_dangling())
    tm.append(Int(perf_counter_ns()))
    var plev = disp_levels(np, patches, sq, face, hdr, fdrop, o, dt)
    tm.append(Int(perf_counter_ns()))
    fdrop.unsafe_free()
    # Patches sorted by level: a primitive's patch follows from its index (prim_patch).
    var p2 = unsafe_alloc[BezierPatch](np); var sq2 = unsafe_alloc[Float32](3 * np); var face2 = unsafe_alloc[Int32](np)
    var fm2 = unsafe_alloc[Float32](12 * np); var greg2 = unsafe_alloc[UInt8](np); var slev = List[Int](capacity=np)
    var i = 0
    for l in range(LEVELS):
        for p in range(np):
            if plev[p] != l:
                continue
            p2[unsafe_offset=i] = patches[unsafe_offset=p]; face2[unsafe_offset=i] = face[unsafe_offset=p]; greg2[unsafe_offset=i] = greg[unsafe_offset=p]
            for k in range(3):
                sq2[unsafe_offset=3 * i + k] = sq[unsafe_offset=3 * p + k]
            for k in range(12):
                fm2[unsafe_offset=12 * i + k] = fm[unsafe_offset=12 * p + k]
            slev.append(l); i += 1
    patches.unsafe_free(); sq.unsafe_free(); face.unsafe_free(); fm.unsafe_free(); greg.unsafe_free()
    var lv = make_levels(slev)
    var texels = 0
    for f in range(nf):
        texels += (1 << Int(hdr[unsafe_offset=3 * f + 1])) * (1 << Int(hdr[unsafe_offset=3 * f + 2]))
    var ncg = Int(lv.corner[LEVELS])
    var cg = unsafe_alloc[Float32](max(ncg, 1))
    var foff = unsafe_alloc[Int32](nf + 1); var fpat = unsafe_alloc[Int32](max(np, 1))   # patches by Ptex face
    for f in range(nf + 1):
        foff[unsafe_offset=f] = Int32(0)
    for p in range(np):
        foff[unsafe_offset=Int(face2[unsafe_offset=p]) + 1] += 1
    for f in range(nf):
        foff[unsafe_offset=f + 1] += foff[unsafe_offset=f]
    var fill_at = List[Int32](length=nf, fill=Int32(0))
    for p in range(np):
        var f = Int(face2[unsafe_offset=p])
        fpat[unsafe_offset=Int(foff[unsafe_offset=f]) + Int(fill_at[f])] = Int32(p); fill_at[f] += 1
    var lvp = unsafe_alloc[Levels](1)
    lvp[unsafe_offset=0] = lv
    var m = DispMesh(np, nf, npyr, nchain, ncg, texels, p2, sq2, face2, hdr, pyr, chain_off, chain, fm2, greg2, cg, foff, fpat, lv, lvp,
                     Vec3f(cbox[unsafe_offset=0], cbox[unsafe_offset=1], cbox[unsafe_offset=2]), Vec3f(cbox[unsafe_offset=3], cbox[unsafe_offset=4], cbox[unsafe_offset=5]))
    cbox.unsafe_free()
    tm.append(Int(perf_counter_ns()))
    var d = m.surface(Float32(0), Vec3f(0, 0, 0), Float32(0), Int32(5))
    var plo = List[Vec3f](capacity=np); var pext = Float32(0)
    for p in range(np):
        var b = patch_box(d, p); plo.append(b[0])
        pext = max(pext, max(b[1].x - b[0].x, max(b[1].y - b[0].y, b[1].z - b[0].z)))
    var cst = corner_step(pext)
    def fill(p: Int) {imm}:
        corner_grid(d, p, plo[p], cst, cg.unsafe_offset(corner_off(lv, p)))
    parallelize(fill, np)
    tm.append(Int(perf_counter_ns()))
    if o.weld:
        weld_corner_grid(np, lv, cg)
    tm.append(Int(perf_counter_ns()))
    if getenv("DISP_TIMES") == "1":
        print("load_disp_mesh ms: open", Float64(tm[1] - tm[0]) * 1e-6, "take", Float64(tm[2] - tm[1]) * 1e-6, "levels", Float64(tm[3] - tm[2]) * 1e-6,
              "sort", Float64(tm[4] - tm[3]) * 1e-6, "corners", Float64(tm[5] - tm[4]) * 1e-6, "weld", Float64(tm[6] - tm[5]) * 1e-6)
    return m^
