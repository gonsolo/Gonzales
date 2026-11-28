from std.math import ceildiv
from std.memory.alloc import unsafe_alloc
from std.time import perf_counter_ns
from max.gpu import global_idx
from max.gpu.host import DeviceContext

from cornell import (
    Color, FPtr, H, NPARAM, W, grad_prb, pixel_key, render, replay, residual,
    set_scene, trace, zero,
)


def prb_kernel(params: FPtr, dparams: FPtr, resid: FPtr, scratch: FPtr, seed64: Int64, spp64: Int64):
    var seed = Int(seed64)
    var spp = Int(spp64)
    var pix = Int(global_idx.x)
    if pix >= W * H:
        return
    var px = pix % W
    var py = pix // W
    var i = 3 * pix
    var adj = Color(resid[i], resid[i + 1], resid[i + 2], 0.0) / Float64(spp)
    var buf = scratch + 6 * pix
    for s in range(spp):
        var key = pixel_key(px, py, s, seed)
        var L = trace(params, px, py, key)
        replay(params, dparams, px, py, key, L, adj, buf, buf + 3)


def main() raises:
    var ctx = DeviceContext(api="level_zero")
    print("device:", ctx.name())
    var params = unsafe_alloc[Float64](NPARAM)
    var target = unsafe_alloc[Float64](3 * W * H)
    var img = unsafe_alloc[Float64](3 * W * H)
    var cpu = unsafe_alloc[Float64](NPARAM)
    var buf = unsafe_alloc[Float64](6)
    set_scene(params, True)
    render(params, target, 999, 256)
    set_scene(params, False)
    residual(params, img, target, 7, 4)

    var t0 = perf_counter_ns()
    zero(cpu, NPARAM)
    grad_prb(params, cpu, img, buf, 8, 64)
    var t1 = perf_counter_ns()

    var d_params = ctx.enqueue_create_buffer[DType.float64](NPARAM)
    var d_grad = ctx.enqueue_create_buffer[DType.float64](NPARAM)
    var d_resid = ctx.enqueue_create_buffer[DType.float64](3 * W * H)
    var d_scratch = ctx.enqueue_create_buffer[DType.float64](6 * W * H)
    with d_params.map_to_host() as h:
        for i in range(NPARAM):
            h[i] = params[i]
    with d_grad.map_to_host() as h:
        for i in range(NPARAM):
            h[i] = 0.0
    with d_resid.map_to_host() as h:
        for i in range(3 * W * H):
            h[i] = img[i]
    var t2 = perf_counter_ns()
    ctx.enqueue_function[prb_kernel](
        d_params.unsafe_ptr(), d_grad.unsafe_ptr(),
        d_resid.unsafe_ptr(), d_scratch.unsafe_ptr(), Int64(8), Int64(64),
        grid_dim=ceildiv(W * H, 64), block_dim=64,
    )
    ctx.synchronize()
    var t3 = perf_counter_ns()
    var worst = 0.0
    with d_grad.map_to_host() as h:
        for i in range(NPARAM):
            var rel = abs(h[i] - cpu[i]) / abs(cpu[i])
            worst = max(worst, rel)
            if i < 3:
                print("grad", i, "cpu", cpu[i], "gpu", h[i])
    print("worst relative difference GPU vs CPU:", worst)
    var t4 = perf_counter_ns()
    for _ in range(10):
        ctx.enqueue_function[prb_kernel](
            d_params.unsafe_ptr(), d_grad.unsafe_ptr(), d_resid.unsafe_ptr(),
            d_scratch.unsafe_ptr(), Int64(8), Int64(64),
            grid_dim=ceildiv(W * H, 64), block_dim=64,
        )
    ctx.synchronize()
    var t5 = perf_counter_ns()
    print("64 spp PRB gradient: CPU", Float64(t1 - t0) / 1e6, "ms; GPU first launch",
          Float64(t3 - t2) / 1e6, "ms, warm", Float64(t5 - t4) / 1e7, "ms")
