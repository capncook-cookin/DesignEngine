struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct BlurParams {
    radius: f32,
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
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> u: BlurParams;

fn sample_pm(uv: vec2<f32>) -> vec4<f32> {
    let c = textureSample(src_tex, src_sampler, uv);
    return vec4<f32>(c.rgb * c.a, c.a);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r = clamp(u.radius, 0.0, 32.0);
    let step_uv = max(r / 16.0, 0.0001) * u.texel_w;
    let sigma = max(r * 0.5, 0.25);
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var k = -16; k <= 16; k = k + 1) {
        let d = f32(k) * (r / 16.0);
        let w = exp(-0.5 * (d * d) / (sigma * sigma));
        acc = acc + sample_pm(in.uv + vec2<f32>(f32(k) * step_uv, 0.0)) * w;
        wsum = wsum + w;
    }
    acc = acc / max(wsum, 0.00001);
    let a = clamp(acc.a, 0.0, 1.0);
    let rgb = select(vec3<f32>(0.0), acc.rgb / max(a, 0.00001), a > 0.00001);
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), a);
}
