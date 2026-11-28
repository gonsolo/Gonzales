from std.ffi import external_call


@export
def h(x: Float64) abi("C") -> Float64:
    if x > 1.0:
        return x * x
    return 3.0 * x


@export
def g(x: Float64, n: Int) abi("C") -> Float64:
    var acc = 0.0
    var y = x
    for _ in range(n):
        if y > 10.0:
            break
        acc += y * y
        y = y * 1.5
    return acc


def main():
    var dh2 = external_call["__enzyme_autodiff_h", Float64](h, Float64(2.0))
    var dh0 = external_call["__enzyme_autodiff_h", Float64](h, Float64(0.5))
    print("h'(2) =", dh2, " expected 4;  h'(0.5) =", dh0, " expected 3")
    var dg = external_call["__enzyme_autodiff_g", Float64](g, Float64(2.0), 5)
    print("g(2,5) =", g(2.0, 5), " g' =", dg, " expected 78.8125 78.8125")
