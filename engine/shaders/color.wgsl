struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct ColorParams {
    exposure: f32,
    gamma: f32,
    contrast: f32,
    saturation: f32,
    tint_r: f32,
    tint_g: f32,
    tint_b: f32,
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
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> u: ColorParams;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let src = textureSample(src_tex, src_sampler, in.uv);
    var rgb = src.rgb * exp2(u.exposure) * vec3<f32>(u.tint_r, u.tint_g, u.tint_b);
    rgb = max((rgb - vec3<f32>(0.5)) * u.contrast + vec3<f32>(0.5), vec3<f32>(0.0));
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    rgb = max(mix(vec3<f32>(luma), rgb, u.saturation), vec3<f32>(0.0));
    rgb = pow(rgb, vec3<f32>(1.0 / max(u.gamma, 0.1)));
    return vec4<f32>(rgb, src.a);
}
