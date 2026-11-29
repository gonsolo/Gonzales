from std.autodiff import autodiff


@fieldwise_init
struct Material(TrivialRegisterPassable):
    var r: Float64
    var g: Float64
    var b: Float64


def luminance(m: Material) -> Float64:
    return 0.2126 * m.r * m.r + 0.7152 * m.g + 0.0722 * m.b * m.g


def main():
    var m = Material(0.5, 0.25, 2.0)
    var dm = autodiff[luminance, Material](m)
    print("d luminance / d material =", dm.r, dm.g, dm.b, " expected 0.2126", 0.7152 + 0.0722 * 2.0, 0.0722 * 0.25)
