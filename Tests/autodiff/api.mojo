from std.autodiff import autodiff, detach, grad
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc

comptime FPtr = Pointer[Float64, MutUntrackedOrigin]


def cube(x: Float64) -> Float64:
    return x * x * x + 2.0 * x


def g(x: Float64, n: Int) -> Float64:
    var acc = 0.0
    var y = x
    for _ in range(n):
        if y > 10.0:
            break
        acc += y * y
        y = y * 1.5
    return acc


def dot(p: FPtr, q: FPtr) -> Float64:
    return p[0] * q[0] + p[1] * q[1]


def main():
    print("grad[cube](3) =", grad[cube](3.0), " expected 29")
    print("dg/dx =", autodiff[g, Float64](2.0, 5), " expected 78.8125")
    var p = unsafe_alloc[Float64](2)
    var dp = unsafe_alloc[Float64](2)
    var q = unsafe_alloc[Float64](2)
    var dq = unsafe_alloc[Float64](2)
    p[0] = 1.0
    p[1] = 2.0
    q[0] = 3.0
    q[1] = 4.0
    dp[0] = 0.0
    dp[1] = 0.0
    dq[0] = 0.0
    dq[1] = 0.0
    autodiff[dot](p, dp, q, dq)
    print("dp =", dp[0], dp[1], " dq =", dq[0], dq[1], " expected 3 4, 1 2")
    detach_const_pointer()


def scaled_dot(p: FPtr, table: FPtr) -> Float64:
    return p[0] * table[0] + p[1] * table[1]


def detach_const_pointer():
    var p = unsafe_alloc[Float64](2)
    var dp = unsafe_alloc[Float64](2)
    var t = unsafe_alloc[Float64](2)
    p[0] = 1.0
    p[1] = 2.0
    t[0] = 5.0
    t[1] = 7.0
    dp[0] = 0.0
    dp[1] = 0.0
    autodiff[scaled_dot](p, dp, detach(t))
    print("const table: dp =", dp[0], dp[1], " expected 5 7")
