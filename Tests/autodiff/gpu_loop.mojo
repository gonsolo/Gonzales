from std.autodiff import autodiff
from std.math import ceildiv
from max.gpu import global_idx
from max.gpu.host import DeviceContext


def g(x: Float32, n: Int) -> Float32:
    var acc: Float32 = 0.0
    var y = x
    for _ in range(n):
        if y > 10.0:
            break
        acc += y * y
        y = y * 1.5
    return acc


def dg(xs: UnsafePointer[Float32, MutAnyOrigin], res: UnsafePointer[Float32, MutAnyOrigin], n: Int64):
    var i = global_idx.x
    if Int64(i) < n:
        res[i] = autodiff[g, Float32](xs[i], 5)


def main() raises:
    comptime N = 256
    var ctx = DeviceContext(api="level_zero")
    var xs = ctx.enqueue_create_buffer[DType.float32](N)
    var res = ctx.enqueue_create_buffer[DType.float32](N)
    with xs.map_to_host() as h:
        for i in range(N):
            h[i] = Float32(i) * 0.02
    ctx.enqueue_function[dg](xs.unsafe_ptr(), res.unsafe_ptr(), Int64(N), grid_dim=ceildiv(N, 64), block_dim=64)
    var wrong = 0
    with res.map_to_host() as h:
        for i in range(N):
            var x = Float32(i) * 0.02
            # d/dx sum_k (1.5^k x)^2 over the iterations that stay below 10
            var expect: Float32 = 0.0
            var y = x
            var s: Float32 = 1.0
            for _ in range(5):
                if y > 10.0:
                    break
                expect += 2.0 * s * s * x
                y = y * 1.5
                s = s * 1.5
            if abs(h[i] - expect) > 1e-3 * (abs(expect) + 1.0):
                wrong += 1
        print("g'(2) on GPU:", h[100], " expected 78.8125 |", wrong, "wrong of", N)
