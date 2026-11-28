from std.ffi import external_call

@export
def f(x: Float64) abi("C") -> Float64:
    return x * x * x + 2.0 * x

def main():
    var x = Float64(3.0)
    var dfdx = external_call["__enzyme_autodiff", Float64](f, x)
    print("f(3) =", f(x), " df/dx(3) =", dfdx, " expected 29")
