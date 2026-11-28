from std.autodiff import autodiff
from std.math import ceildiv
from max.gpu import global_idx
from max.gpu.host import DeviceContext


def cube(x: Float32) -> Float32:
    return x * x * x + 2.0 * x


def dcube(xs: UnsafePointer[Float32, MutAnyOrigin], res: UnsafePointer[Float32, MutAnyOrigin], n: Int64):
    var i = global_idx.x
    if Int64(i) < n:
        res[i] = autodiff[cube, Float32](xs[i])


def main() raises:
    comptime N = 1000
    var ctx = DeviceContext(api="level_zero")
    print("device:", ctx.name())
    var xs = ctx.enqueue_create_buffer[DType.float32](N)
    var res = ctx.enqueue_create_buffer[DType.float32](N)
    with xs.map_to_host() as h:
        for i in range(N):
            h[i] = Float32(i) * 0.01
    ctx.enqueue_function[dcube](xs.unsafe_ptr(), res.unsafe_ptr(), Int64(N), grid_dim=ceildiv(N, 64), block_dim=64)
    var wrong = 0
    with res.map_to_host() as h:
        for i in range(N):
            var x = Float32(i) * 0.01
            if abs(h[i] - (3.0 * x * x + 2.0)) > 1e-3 * (3.0 * x * x + 2.0):
                wrong += 1
        print("d/dx(x^3+2x) at x=9.99:", h[N - 1], " expected", 3.0 * 9.99 * 9.99 + 2.0, "|", wrong, "wrong of", N)
