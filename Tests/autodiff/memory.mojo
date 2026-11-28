from std.ffi import external_call
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc

comptime FPtr = Pointer[Float64, MutUntrackedOrigin]
comptime Color = SIMD[DType.float64, 4]


def weight(p: FPtr, w: Int) -> Color:
    return Color(p[3 * w], p[3 * w + 1], p[3 * w + 2], 0.0)


@export
def term(p: FPtr, w: Int, adj: FPtr) abi("C") -> Float64:
    var f = weight(p, w)
    return adj[0] * f[0] + adj[1] * f[1] + adj[2] * f[2]


def main():
    var p = unsafe_alloc[Float64](6)
    var dp = unsafe_alloc[Float64](6)
    var adj = unsafe_alloc[Float64](3)
    var dadj = unsafe_alloc[Float64](3)
    for i in range(6):
        p[i] = Float64(i + 1)
        dp[i] = 0.0
    for i in range(3):
        adj[i] = Float64(i) + 0.5
        dadj[i] = 0.0
    external_call["__enzyme_autodiff", NoneType](term, p, dp, 1, adj, dadj)
    print("dp  ", dp[0], dp[1], dp[2], dp[3], dp[4], dp[5], " expected 0 0 0 0.5 1.5 2.5")
    print("dadj", dadj[0], dadj[1], dadj[2], " expected 4 5 6")
