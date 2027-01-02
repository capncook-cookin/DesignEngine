struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct OverlayParams {
    resolution: vec2<f32>,
    point_count: u32,
    bone_count: u32,
    show_source: f32,
    points: array<vec4<f32>, 42>,
    bones: array<vec4<f32>, 42>,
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
@group(0) @binding(2) var<uniform> u: OverlayParams;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let base = textureSample(src_tex, src_sampler, in.uv);
    var color = mix(vec3<f32>(0.0, 0.0, 0.0), base.rgb, clamp(u.show_source, 0.0, 1.0));
    let pos = in.uv * u.resolution;
    let bone_color = vec3<f32>(0.08, 0.62, 0.22);
    let point_color = vec3<f32>(1.0, 0.78, 0.08);

    for (var i = 0u; i < 42u; i = i + 1u) {
        if (i >= u.bone_count) { break; }
        let b = u.bones[i];
        let a = b.xy * u.resolution;
        let c = b.zw * u.resolution;
        let pa = pos - a;
        let ba = c - a;
        let denom = max(dot(ba, ba), 1e-6);
        let h = clamp(dot(pa, ba) / denom, 0.0, 1.0);
        let d = length(pa - ba * h);
        let alpha = 1.0 - smoothstep(1.0, 2.5, d);
        color = mix(color, bone_color, alpha);
    }
    for (var i = 0u; i < 42u; i = i + 1u) {
        if (i >= u.point_count) { break; }
        let pt = u.points[i].xy * u.resolution;
        let d = length(pos - pt);
        let alpha = 1.0 - smoothstep(3.0, 5.0, d);
        color = mix(color, point_color, alpha);
    }
    return vec4<f32>(color, 1.0);
}
