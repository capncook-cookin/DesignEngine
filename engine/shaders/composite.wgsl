struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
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

@group(0) @binding(0) var fg_tex: texture_2d<f32>;
@group(0) @binding(1) var bg_tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let fg = textureSample(fg_tex, samp, in.uv);
    let bg = textureSample(bg_tex, samp, in.uv);
    let a = clamp(fg.a, 0.0, 1.0);
    let ba = clamp(bg.a, 0.0, 1.0);
    let out_a = clamp(a + ba * (1.0 - a), 0.0, 1.0);
    let out_rgb = fg.rgb * a + bg.rgb * (1.0 - a);
    return vec4<f32>(out_rgb, out_a);
}
