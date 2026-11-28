from std.autodiff import autodiff, detach, grad, with_vjp


def half_detached(x: Float64) -> Float64:
    return x * detach(x)


def square(x: Float64) -> Float64:
    return x * x


def square_vjp(x: Float64, dret: Float64) -> Float64:
    return 100.0 * dret  # deliberately not 2x, to see it is used


def uses_square(x: Float64) -> Float64:
    return with_vjp[square, square_vjp, Float64](x) + 3.0 * x


def main():
    print("d/dx x*detach(x) at 3 =", grad[half_detached](3.0), " expected 3")
    print("custom vjp: d/dx (square + 3x) =", grad[uses_square](3.0), " expected 103")
    print("primal still squares:", uses_square(3.0), " expected 18")
