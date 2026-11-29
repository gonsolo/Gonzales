from std.autodiff import grad, register_vjp


@no_inline
def scale[k: Int](x: Float64) -> Float64:
    register_vjp[scale_vjp[k]]()
    return Float64(k) * x * x


def scale_vjp[k: Int](x: Float64, dret: Float64) -> Float64:
    return 1000.0 * Float64(k) * dret  # deliberately not 2kx, to see it is used


def uses_both(x: Float64) -> Float64:
    return scale[2](x) + scale[3](x)


def main():
    print("generic registered vjps: d/dx =", grad[uses_both](1.0), " expected 5000")
    print("primal unchanged:", uses_both(2.0), " expected 20")
