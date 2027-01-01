struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct TransformParams {
    out_w: f32,
    out_h: f32,
    scale_x: f32,
    scale_y: f32,
    cos_r: f32,
    sin_r: f32,
    tx: f32,
    ty: f32,
    transparent_outside: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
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
@group(0) @binding(2) var<uniform> u: TransformParams;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let shift = vec2<f32>(u.tx / max(u.out_w, 1.0), u.ty / max(u.out_h, 1.0));
    let centered = in.uv - vec2<f32>(0.5) - shift;
    let rotated = vec2<f32>(
        u.cos_r * centered.x + u.sin_r * centered.y,
        -u.sin_r * centered.x + u.cos_r * centered.y,
    );
    let src_uv = vec2<f32>(
        rotated.x / max(u.scale_x, 0.0001),
        rotated.y / max(u.scale_y, 0.0001),
    ) + vec2<f32>(0.5);
    if (u.transparent_outside > 0.5 && (src_uv.x < 0.0 || src_uv.x > 1.0 || src_uv.y < 0.0 || src_uv.y > 1.0)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    return textureSample(src_tex, src_sampler, src_uv);
}
