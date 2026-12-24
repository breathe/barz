#include <metal_stdlib>
using namespace metal;

struct MirrorUniforms {
    // Normalized destination rect inside the view: (originX, originY, width, height) in [0, 1].
    float4 drawRect;
    // Overlay patch grid dimensions: (widthPatches, heightPatches).
    float2 patchGrid;
    // Clicked patch center in source-image UV [0, 1]^2 (when hasQuery > 0.5).
    float2 selectedUV;
    // Blend weight [0, 1] for semantic overlay in Overlay mode.
    float blend;
    // 0 = Overlay, 1 = Semantic only, 2 = Camera only.
    uint viewMode;
    // 1 if horizontally mirrored (front camera mirror), 0 otherwise.
    uint mirrored;
    // 1 if an overlay texture is ready, 0 before first frame.
    uint hasOverlay;
    // 1 if a click similarity texture is active, 0 otherwise.
    uint hasQuery;
    // Fade factor [0, 1] for the clicked-patch ring (fades out ~1s after click).
    float ringAlpha;
};

struct VertexOut {
    float4 position [[position]];
    float2 viewUV;
};

vertex VertexOut mirrorVertex(uint vid [[vertex_id]]) {
    constexpr float2 pos[4] = {
        float2(-1.0,  1.0),
        float2( 1.0,  1.0),
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
    };
    constexpr float2 uv[4] = {
        float2(0.0, 0.0),
        float2(1.0, 0.0),
        float2(0.0, 1.0),
        float2(1.0, 1.0),
    };
    VertexOut out;
    out.position = float4(pos[vid], 0.0, 1.0);
    out.viewUV = uv[vid];
    return out;
}

// Catmull-Rom cubic basis weights for fractional offset t in [0, 1].
static inline float4 catmullRomWeights(float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return float4(
        -0.5 * t + t2 - 0.5 * t3,
         1.0 - 2.5 * t2 + 1.5 * t3,
         0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3
    );
}

// 16-tap Catmull-Rom bicubic sampling on a small (widthPatches x heightPatches) texture,
// clamping texel indices at edges and clamping the reconstructed output to [0, 1] so
// Catmull-Rom overshoot never wraps or produces out-of-range colours.
static inline float4 sampleCatmullRom(texture2d<float> tex, float2 uv) {
    int w = int(tex.get_width());
    int h = int(tex.get_height());
    if (w <= 0 || h <= 0) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    float2 coord = uv * float2(w, h) - 0.5;
    float2 base = floor(coord);
    float2 f = coord - base;
    float4 wx = catmullRomWeights(f.x);
    float4 wy = catmullRomWeights(f.y);

    float4 accum = float4(0.0);
    int bx = int(base.x);
    int by = int(base.y);
    for (int j = 0; j < 4; ++j) {
        int ty = clamp(by + j - 1, 0, h - 1);
        float4 row = float4(0.0);
        for (int i = 0; i < 4; ++i) {
            int tx = clamp(bx + i - 1, 0, w - 1);
            row += tex.read(uint2(tx, ty)) * wx[i];
        }
        accum += row * wy[j];
    }
    return clamp(accum, 0.0, 1.0);
}

fragment float4 mirrorFragment(
    VertexOut in [[stage_in]],
    constant MirrorUniforms &u [[buffer(0)]],
    texture2d<float> cameraTex [[texture(0)]],
    texture2d<float> semanticTex [[texture(1)]],
    texture2d<float> simTex [[texture(2)]]
) {
    // Map viewUV into image UV inside drawRect; letterbox/pillarbox bars render dark grey.
    float2 rel = (in.viewUV - u.drawRect.xy) / max(u.drawRect.zw, float2(1e-6));
    if (rel.x < 0.0 || rel.x > 1.0 || rel.y < 0.0 || rel.y > 1.0) {
        return float4(0.06, 0.06, 0.07, 1.0);
    }
    float2 imgUV = float2(u.mirrored != 0 ? (1.0 - rel.x) : rel.x, rel.y);

    constexpr sampler linSampler(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float3 cam = cameraTex.sample(linSampler, imgUV).rgb;

    float3 color = cam;
    if (u.hasOverlay != 0) {
        float3 sem = sampleCatmullRom(semanticTex, imgUV).rgb;
        if (u.viewMode == 1) {
            color = sem;
        } else if (u.viewMode == 0) {
            color = mix(cam, sem, clamp(u.blend, 0.0, 1.0));
        }

        if (u.hasQuery != 0 && u.viewMode != 2) {
            float sim = sampleCatmullRom(simTex, imgUV).r;
            // Smoothstep highlight: gently dim non-matching regions (0.70) and light up matches.
            float highlight = smoothstep(0.15, 0.85, sim);
            float3 glow = float3(1.0, 0.92, 0.35);
            color = mix(color * 0.70, mix(color, glow, 0.50 * highlight), highlight);

            // Fading ring around the clicked patch center (fades out ~1 s after click).
            if (u.ringAlpha > 0.001) {
                float2 delta = (imgUV - u.selectedUV) * u.patchGrid;
                float dist = length(delta);
                if (dist >= 0.45 && dist <= 0.72) {
                    color = mix(color, float3(1.0, 1.0, 1.0), 0.9 * u.ringAlpha);
                }
            }
        }
    }
    return float4(clamp(color, 0.0, 1.0), 1.0);
}
