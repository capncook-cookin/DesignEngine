struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct RefineParams {
    temporal_blend: f32,
    has_prev: f32,
    radius_uv_x: f32,
    radius_uv_y: f32,
    gate_on: f32,
    gate_step_x: f32,
    gate_step_y: f32,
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

@group(0) @binding(0) var mask_tex: texture_2d<f32>;
@group(0) @binding(1) var prev_tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> u: RefineParams;
@group(0) @binding(4) var gate_tex: texture_2d<f32>;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(mask_tex, samp, in.uv).r;
    let l = textureSample(mask_tex, samp, in.uv - vec2<f32>(u.radius_uv_x, 0.0)).r;
    let r = textureSample(mask_tex, samp, in.uv + vec2<f32>(u.radius_uv_x, 0.0)).r;
    let up = textureSample(mask_tex, samp, in.uv - vec2<f32>(0.0, u.radius_uv_y)).r;
    let dn = textureSample(mask_tex, samp, in.uv + vec2<f32>(0.0, u.radius_uv_y)).r;
    let blurred = (l + r + up + dn) * 0.25;
    let cur = mix(c, blurred, 0.35);
    var gated = cur;
    if (u.gate_on > 0.5) {
        let dx = vec2<f32>(u.gate_step_x, 0.0);
        let dy = vec2<f32>(0.0, u.gate_step_y);
        var g = textureSample(gate_tex, samp, in.uv).r;
        g = max(g, textureSample(gate_tex, samp, in.uv + dx).r);
        g = max(g, textureSample(gate_tex, samp, in.uv - dx).r);
        g = max(g, textureSample(gate_tex, samp, in.uv + dy).r);
        g = max(g, textureSample(gate_tex, samp, in.uv - dy).r);
        g = max(g, textureSample(gate_tex, samp, in.uv + dx + dy).r);
        g = max(g, textureSample(gate_tex, samp, in.uv - dx + dy).r);
        g = max(g, textureSample(gate_tex, samp, in.uv + dx - dy).r);
        g = max(g, textureSample(gate_tex, samp, in.uv - dx - dy).r);
        gated = cur * clamp(g, 0.0, 1.0);
    }
    let prev = textureSample(prev_tex, samp, in.uv).r;
    let out_m = select(gated, mix(gated, prev, clamp(u.temporal_blend, 0.0, 1.0)), u.has_prev > 0.5);
    let m = clamp(out_m, 0.0, 1.0);
    return vec4<f32>(m, m, m, 1.0);
}
