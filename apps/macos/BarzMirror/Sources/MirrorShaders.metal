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
    // 1 if trail persistence texture should be composited, 0 when Trails are off.
    uint hasTrails;
    // Trail composite strength [0, 1].
    float trailIntensity;
    // 1 if current feature-change texture is bound (for wake attenuation in unselected trails).
    uint hasChange;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct TrailUpdateUniforms {
    // Frame-rate-independent exponential decay factor exp2(-dt / halfLife), or 0.0 to clear.
    float decay;
    // 0 = decay only (repeated/stalled/suppressed frame), 1 = inject similarity, 2 = inject feature_change.
    uint mode;
    uint _pad0;
    uint _pad1;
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

// Updates the fixed-size RGBA16Float trail persistence buffer on every display tick.
// Decays by `u.decay = exp2(-dt / halfLife)` on every tick, and injects new colour ONLY
// when `u.mode != 0` (once per new source frame ID). When `u.decay == 0` and `u.mode == 0`,
// clears cleanly to zero on GPU with no CPU/GPU race.
kernel void trailUpdateKernel(
    constant TrailUpdateUniforms &u [[buffer(0)]],
    texture2d<float, access::read> trailIn [[texture(0)]],
    texture2d<float, access::write> trailOut [[texture(1)]],
    texture2d<float> semanticTex [[texture(2)]],
    texture2d<float> simTex [[texture(3)]],
    texture2d<float> changeTex [[texture(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = trailOut.get_width();
    uint h = trailOut.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    float4 prev = (u.decay > 0.0) ? (trailIn.read(gid) * u.decay) : float4(0.0);
    if (prev.a < 1e-4) {
        prev = float4(0.0);
    }

    float4 outVal = prev;
    if (u.mode != 0) {
        float2 uv = (float2(gid) + 0.5) / float2(w, h);
        float strength = 0.0;
        if (u.mode == 1) {
            // Click-selected region similarity (already mapped [0.45, 0.95] -> [0, 1]).
            float sim = sampleCatmullRom(simTex, uv).r;
            strength = smoothstep(0.20, 0.85, sim);
        } else if (u.mode == 2) {
            // Unselected feature change (1 - cos, already noise-floored in Rust).
            strength = sampleCatmullRom(changeTex, uv).r;
        }
        if (strength > 0.001) {
            float3 sem = sampleCatmullRom(semanticTex, uv).rgb;
            float3 tint = mix(sem, float3(1.0, 0.96, 0.84), 0.30);
            float3 srcColor = tint * strength;
            outVal = float4(max(prev.rgb, srcColor), max(prev.a, strength));
        }
    }
    trailOut.write(clamp(outVal, 0.0, 1.0), gid);
}

fragment float4 mirrorFragment(
    VertexOut in [[stage_in]],
    constant MirrorUniforms &u [[buffer(0)]],
    texture2d<float> cameraTex [[texture(0)]],
    texture2d<float> semanticTex [[texture(1)]],
    texture2d<float> simTex [[texture(2)]],
    texture2d<float> trailTex [[texture(3)]],
    texture2d<float> changeTex [[texture(4)]]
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

        float currentSim = 0.0;
        if (u.hasQuery != 0 && u.viewMode != 2) {
            currentSim = sampleCatmullRom(simTex, imgUV).r;
            // Smoothstep highlight: gently dim non-matching regions (0.70) and light up matches.
            float highlight = smoothstep(0.15, 0.85, currentSim);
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

        if (u.hasTrails != 0 && u.viewMode != 2) {
            // `tr.rgb` is already premultiplied by strength in trailUpdateKernel and decays at
            // the 0.35 s half-life; composite once (never multiply by tr.a again). Attenuate
            // where the object currently sits so the wake behind it glows without washing out
            // the moving object itself.
            float4 tr = trailTex.sample(linSampler, imgUV);
            float wakeMask = 1.0;
            if (u.hasQuery != 0) {
                wakeMask = 1.0 - 0.85 * smoothstep(0.25, 0.78, currentSim);
            } else if (u.hasChange != 0) {
                float curChange = sampleCatmullRom(changeTex, imgUV).r;
                wakeMask = 1.0 - 0.40 * smoothstep(0.45, 0.92, curChange);
            }
            float3 glow = clamp(tr.rgb * (u.trailIntensity * wakeMask), 0.0, 0.90);
            color = 1.0 - (1.0 - color) * (1.0 - glow);
        }
    }
    return float4(clamp(color, 0.0, 1.0), 1.0);
}
