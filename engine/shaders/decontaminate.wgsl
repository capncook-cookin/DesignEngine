struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct DeconParams {
    decontaminate: f32,
    texel_w: f32,
    texel_h: f32,
    pad: f32,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    let p = positions[vi];
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var matte_tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> u: DeconParams;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let src = textureSample(src_tex, samp, in.uv);
    let a = clamp(textureSample(matte_tex, samp, in.uv).r, 0.0, 1.0);
    if u.decontaminate < 0.5 || a >= 0.999 {
        return vec4<f32>(src.rgb, a);
    }
    var bg_sum = vec3<f32>(0.0);
    var bg_n = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let off = vec2<f32>(f32(dx) * u.texel_w, f32(dy) * u.texel_h);
            let na = textureSample(matte_tex, samp, in.uv + off).r;
            if na < 0.05 {
                bg_sum = bg_sum + textureSample(src_tex, samp, in.uv + off).rgb;
                bg_n = bg_n + 1.0;
            }
        }
    }
    if bg_n < 0.5 || a < 0.05 {
        return vec4<f32>(src.rgb, a);
    }
    let bg_est = bg_sum / bg_n;
    let fg = clamp((src.rgb - vec3<f32>(1.0 - a) * bg_est) / max(a, 0.05), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(fg, a);
}
