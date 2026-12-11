from std.memory.alloc import unsafe_alloc
from std.math import sqrt, cos
from gonzales.scene.description.lexer import (PbrtScanner, scanner_parse_quoted_string, _psc_collect_params,
                    _psc_streq)
from gonzales.scene.description.parse_types import SceneParseState, scene_path
from gonzales.core.geometry import RGB
from gonzales.scene.appearance.media import blackbody_peak_luminance
from gonzales.core.transform import transform_points

def _psc_handle_area_light_source(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                                 s: Pointer[SceneParseState, MutUntrackedOrigin]):
    var sbuf = unsafe_alloc[UInt8](64)
    _ = scanner_parse_quoted_string(handle, sbuf, 64)
    sbuf.unsafe_free()
    var params = _psc_collect_params(handle)
    s[unsafe_offset=0].cur_attr.is_alight = True
    var rgb = params.get_rgb_or_blackbody("L", RGB(Float32(1)))
    var scale = params.get_float("scale", Float32(1.0))
    s[unsafe_offset=0].cur_attr.al_rgb = rgb * scale
    s[unsafe_offset=0].cur_attr.al_two_sided = params.get_bool("twosided", False)

def handle_light_source(handle: Pointer[PbrtScanner, MutUntrackedOrigin],
                             s: Pointer[SceneParseState, MutUntrackedOrigin]):
    var ltype = unsafe_alloc[UInt8](64)
    _ = scanner_parse_quoted_string(handle, ltype, 64)
    var params = _psc_collect_params(handle)

    # pbrt convention: "point" lights use "I" (intensity), "distant"/
    # "infinite" use "L" (radiance) -- but check both unconditionally
    # (whichever is present wins, "I" as the final override) rather than
    # gating on light type, matching every light type accepting either name.
    var rgb = params.get_rgb_or_blackbody("L", RGB(Float32(1)))
    rgb = params.get_rgb_or_blackbody("I", rgb)
    var scale = params.get_float("scale", Float32(1.0))
    var xyz = params.get_rgb("from", RGB(Float32(0), Float32(0), Float32(0)))  # pbrt: a point light sits at its origin
    var filename = params.get_string("filename", "")

    if _psc_streq(ltype, "distant"):
        # pbrt defines a distant light by TWO points: "from" (default 0,0,0)
        # and "to" (default 0,0,1); light travels along normalize(to - from),
        # and both points are transformed by the CTM. This used to read only
        # "from", ignore "to" entirely, and default "from" to (0,0,1000) --
        # so any scene that aims its sun the normal way, with "to", got a
        # direction that had nothing to do with what it asked for.
        # disney-cloud gives ONLY "to": pbrt lit it along
        # (-0.583,-0.766,-0.272) while gonzales lit it along (0,0,-1), which
        # is why that cloud came out dim and wrongly shaded.
        var dfrom = params.get_rgb("from", RGB(Float32(0), Float32(0), Float32(0)))
        var dto   = params.get_rgb("to",   RGB(Float32(0), Float32(0), Float32(1)))
        var draw = unsafe_alloc[Float32](8)
        draw[unsafe_offset=0] = dfrom.r; draw[unsafe_offset=1] = dfrom.g; draw[unsafe_offset=2] = dfrom.b; draw[unsafe_offset=3] = Float32(1)
        draw[unsafe_offset=4] = dto.r;   draw[unsafe_offset=5] = dto.g;   draw[unsafe_offset=6] = dto.b;   draw[unsafe_offset=7] = Float32(1)
        var dfin = unsafe_alloc[Float32](8)
        transform_points(s[unsafe_offset=0].ctm.unsafe_ptr(), draw, Int32(2), dfin)
        var ddx = dfin[unsafe_offset=4] - dfin[unsafe_offset=0]
        var ddy = dfin[unsafe_offset=5] - dfin[unsafe_offset=1]
        var ddz = dfin[unsafe_offset=6] - dfin[unsafe_offset=2]
        draw.unsafe_free(); dfin.unsafe_free()
        var dlen = sqrt(ddx*ddx + ddy*ddy + ddz*ddz)
        if dlen < Float32(0.0001):
            ddx = Float32(0); ddy = Float32(0); ddz = Float32(1); dlen = Float32(1)
        # stored as the direction of TRAVEL; _sample_distant_light_nee negates
        # it to get the direction toward the light.
        s[unsafe_offset=0].distant_dirs.append(ddx / dlen)
        s[unsafe_offset=0].distant_dirs.append(ddy / dlen)
        s[unsafe_offset=0].distant_dirs.append(ddz / dlen)
        s[unsafe_offset=0].distant_rgbs.append(rgb.r * scale)
        s[unsafe_offset=0].distant_rgbs.append(rgb.g * scale)
        s[unsafe_offset=0].distant_rgbs.append(rgb.b * scale)
    elif _psc_streq(ltype, "point") or _psc_streq(ltype, "spot"):
        var spot = _psc_streq(ltype, "spot")
        var to = params.get_rgb("to", RGB(Float32(0), Float32(0), Float32(1)))
        # position and the point the cone aims at, both through the CTM
        var raw = unsafe_alloc[Float32](8)
        raw[unsafe_offset=0] = xyz.r; raw[unsafe_offset=1] = xyz.g; raw[unsafe_offset=2] = xyz.b; raw[unsafe_offset=3] = Float32(1)
        raw[unsafe_offset=4] = to.r;  raw[unsafe_offset=5] = to.g;  raw[unsafe_offset=6] = to.b;  raw[unsafe_offset=7] = Float32(1)
        var fin = unsafe_alloc[Float32](8)
        transform_points(s[unsafe_offset=0].ctm.unsafe_ptr(), raw, Int32(2), fin)
        s[unsafe_offset=0].point_pos.append(fin[unsafe_offset=0])
        s[unsafe_offset=0].point_pos.append(fin[unsafe_offset=1])
        s[unsafe_offset=0].point_pos.append(fin[unsafe_offset=2])
        var ax = fin[unsafe_offset=4] - fin[unsafe_offset=0]
        var ay = fin[unsafe_offset=5] - fin[unsafe_offset=1]
        var az = fin[unsafe_offset=6] - fin[unsafe_offset=2]
        var alen = sqrt(ax*ax + ay*ay + az*az)
        if alen > Float32(0):
            ax /= alen; ay /= alen; az /= alen
        else:
            ax = Float32(0); ay = Float32(0); az = Float32(1)
        var cos_start = Float32(-2)
        var cos_end = Float32(-2)
        var solid = Float32(12.566370614359172)
        if spot:
            var cone = params.get_float("coneangle", Float32(30))
            var delta = params.get_float("conedeltaangle", Float32(5))
            var deg = Float32(0.017453292519943295)
            cos_start = cos((cone - delta) * deg)
            cos_end = cos(cone * deg)
            solid = Float32(6.283185307179586) * ((Float32(1) - cos_start) + Float32(0.5) * (cos_start - cos_end))
        var power = params.get_float("power", Float32(-1))
        if power > Float32(0) and solid > Float32(0):
            scale *= power / solid
        s[unsafe_offset=0].point_rgbs.append(rgb.r * scale)
        s[unsafe_offset=0].point_rgbs.append(rgb.g * scale)
        s[unsafe_offset=0].point_rgbs.append(rgb.b * scale)
        s[unsafe_offset=0].point_spot.append(ax); s[unsafe_offset=0].point_spot.append(ay); s[unsafe_offset=0].point_spot.append(az)
        s[unsafe_offset=0].point_spot.append(cos_start); s[unsafe_offset=0].point_spot.append(cos_end)
        raw.unsafe_free(); fin.unsafe_free()
    elif _psc_streq(ltype, "infinite"):
        if filename != "":
            var file_str = scene_path(s[unsafe_offset=0].scene_dir, filename, "environment map")
            s[unsafe_offset=0].tex_names.append(String("__inf"))
            s[unsafe_offset=0].tex_files.append(file_str)
            s[unsafe_offset=0].inf_tex_idx.append(Int32(len(s[unsafe_offset=0].tex_names) - 1))
        else:
            s[unsafe_offset=0].inf_tex_idx.append(Int32(-1))
        var portal_f = params.get_floats("portal")
        var bb = params.get_floats("L")
        if len(portal_f) == 12 and filename == "" and len(bb) == 1:
            scale *= blackbody_peak_luminance(bb[0])   # pbrt's portal path skips the photometric normalisation
        s[unsafe_offset=0].inf_rgb.append(rgb.r * scale)
        s[unsafe_offset=0].inf_rgb.append(rgb.g * scale)
        s[unsafe_offset=0].inf_rgb.append(rgb.b * scale)
        # Store the light's CTM for env-map direction transform
        for ci in range(16):
            s[unsafe_offset=0].inf_ctm.append(s[unsafe_offset=0].ctm[ci])
        # Portal: 4 world-space points; pbrt does not apply the light's CTM to them (lights.cpp RenderFromWorld).
        if len(portal_f) == 12:
            for v in portal_f:
                s[unsafe_offset=0].inf_portal.append(v)
            s[unsafe_offset=0].inf_has_portal.append(Int32(1))
        else:
            for _ in range(12):
                s[unsafe_offset=0].inf_portal.append(Float32(0))
            s[unsafe_offset=0].inf_has_portal.append(Int32(0))
    else:
        print('Warning: LightSource "' + String(unsafe_from_utf8_ptr=ltype.as_imm()) + '" is not supported; the light is ignored.')

    ltype.unsafe_free()
