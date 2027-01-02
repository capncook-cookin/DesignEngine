struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct PreviewParams {
    mode: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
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
@group(0) @binding(2) var<uniform> u: PreviewParams;

// mode 0: rgb over black; mode 1: R8 mask shown as white on black;
// mode 2: rgba alpha-composited over black.
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(src_tex, src_sampler, in.uv);
    var rgb = c.rgb;
    if (u.mode == 1u) {
        rgb = vec3<f32>(c.r, c.r, c.r);
    } else if (u.mode == 2u) {
        rgb = c.rgb * c.a;
    }
    return vec4<f32>(rgb, 1.0);
}
