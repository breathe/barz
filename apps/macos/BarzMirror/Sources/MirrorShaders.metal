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
    // Background brightness factor when a click/target selection is active, in [0.25, 1.0].
    float dimBackground;
    uint _pad1;
    uint _pad2;
};

struct TrailUpdateUniforms {
    // Optional RGB tint override in `.xyz`; `.w > 0.5` uses `.xyz`, else semantic colour.
    float4 trailTint;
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
            float3 tint = (u.trailTint.w > 0.5)
                ? u.trailTint.rgb
                : mix(sem, float3(1.0, 0.96, 0.84), 0.30);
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
            // Smoothstep highlight: dim non-matching regions by `u.dimBackground` (default 0.70).
            float highlight = smoothstep(0.15, 0.85, currentSim);
            float3 glow = float3(1.0, 0.92, 0.35);
            color = mix(color * clamp(u.dimBackground, 0.25, 1.0), mix(color, glow, 0.50 * highlight), highlight);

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

// MARK: - Click-Only Region-Attracted Particles (Mirror v2 Commit 2)

struct Particle {
    float2 pos;
    float2 vel;
    float alpha;
    float phase;
    uint seed;
    float life;
};

struct ParticleUpdateUniforms {
    // Clamped display-clock step in seconds (<= 0.05).
    float dt;
    // Post-EMA max cosine similarity of the current overlay (0.0 when no query is active).
    float peakSim;
    // Absolute peak cosine similarity floor below which the region is treated as gone.
    float simFloor;
    // Maximum UV displacement allowed in one display tick.
    float maxStep;
    uint count;
    // 1 to deterministically re-seed/scatter and zero alpha (toggle/gen/grid/gap/new click).
    uint reset;
    // 1 when a click query is active; 0 hides/resets particles.
    uint hasQuery;
    uint seedSalt;
    // LiftFeat fine-detail gradient pull strength in [0, 1] (0.0 disables detail pull).
    float detailPull;
    // 1 when a valid, current-epoch LiftFeat detail gradient texture is bound; 0 otherwise.
    uint hasDetailField;
    // LiftFeat in-region motion carry strength in [0, 1] (0.0 disables motion carry).
    float motionCarryWeight;
    // 1 when a fresh composed motion carry delta should be applied once on this tick.
    uint hasMotionCarry;
    // Composed UV displacement `(du, dv)` applied once per new LiftFeat motion step.
    float2 motionCarryDelta;
    uint _pad0;
    uint _pad1;
};

struct ParticleDrawUniforms {
    float4 drawRect;
    // Optional RGB tint override in `.xyz`; `.w > 0.5` uses `.xyz`, else semantic colour.
    float4 particleTint;
    float2 viewportSize;
    uint mirrored;
    float baseRadiusPx;
};

static inline uint hashUint(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static inline float hashFloat01(uint x) {
    return float(hashUint(x) & 0x00ffffffu) / float(0x01000000u);
}

static inline float2 particleHomePos(uint gid, uint count, uint seedSalt, thread uint &outSeed) {
    uint cols = 64u;
    uint rows = max(1u, (count + cols - 1u) / cols);
    uint gx = gid % cols;
    uint gy = gid / cols;
    uint s = hashUint(gid * 1664525u + 1013904223u + seedSalt);
    float jx = hashFloat01(s ^ 0x13579bdfu);
    float jy = hashFloat01(s ^ 0x2468ace1u);
    outSeed = s;
    return float2(
        0.04 + 0.92 * ((float(gx) + jx) / float(cols)),
        0.04 + 0.92 * ((float(gy) + jy) / float(rows))
    );
}

kernel void particleUpdateKernel(
    constant ParticleUpdateUniforms &u [[buffer(0)]],
    device Particle *particles [[buffer(1)]],
    texture2d<float> simTex [[texture(0)]],
    texture2d<float> detailGradTex [[texture(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= u.count) {
        return;
    }

    uint homeSeed = 0u;
    float2 homePos = particleHomePos(gid, u.count, u.seedSalt, homeSeed);

    if (u.reset != 0 || u.hasQuery == 0) {
        Particle p;
        p.pos = homePos;
        p.vel = float2(0.0, 0.0);
        p.alpha = 0.0;
        p.phase = hashFloat01(homeSeed ^ 0x9e3779b9u) * 6.2831853;
        p.seed = homeSeed;
        p.life = hashFloat01(homeSeed ^ 0xabcdef01u);
        particles[gid] = p;
        return;
    }

    Particle p = particles[gid];
    float dt = clamp(u.dt, 0.0, 0.05);
    if (dt <= 0.0) {
        return;
    }

    // Soft absolute presence gate: fades smoothly from 0 at (simFloor - 0.04 = 0.58) to 1 at
    // (simFloor + 0.08 = 0.70), so absent regions disperse and dim rather than climbing noise.
    float regionPresent = smoothstep(u.simFloor - 0.04, u.simFloor + 0.08, u.peakSim);
    float s0 = sampleCatmullRom(simTex, p.pos).r;

    if (regionPresent > 0.01) {
        // Staggered lifecycle (~3.2 s per particle) that smoothly fades particles out and
        // rejection-samples uniform new positions across high-similarity territory (`s >= 0.45`)
        // so broad regions stay evenly covered without relying on forces to spread them.
        float lifeRate = 0.25 + 0.14 * hashFloat01(p.seed ^ 0x71c3a9d5u);
        p.life += dt * lifeRate;
        if (p.life >= 1.0) {
            p.life = fract(p.life);
            p.seed = hashUint(p.seed ^ 0x9e3779b9u);
            bool found = false;
            float2 candidate = homePos;
            uint probeState = p.seed;
            for (uint k = 0u; k < 12u; ++k) {
                probeState = hashUint(probeState + 0x9e3779b9u + k * 2654435761u);
                float rx = 0.04 + 0.92 * hashFloat01(probeState ^ 0x13579bdfu);
                float ry = 0.04 + 0.92 * hashFloat01(probeState ^ 0x2468ace1u);
                float2 probePos = float2(rx, ry);
                if (sampleCatmullRom(simTex, probePos).r >= 0.45) {
                    candidate = probePos;
                    found = true;
                    break;
                }
            }
            p.pos = found ? candidate : homePos;
            p.vel = float2(0.0, 0.0);
            p.alpha = 0.0;
            p.phase = hashFloat01(p.seed ^ 0x3c6ef372u) * 6.2831853;
            particles[gid] = p;
            return;
        }

        // Optional LiftFeat in-region motion carry: applied once per composed LiftFeat step,
        // separate from `p.vel * dt` and `u.maxStep` so 30 Hz and 60 Hz carry particles the
        // exact same distance. Tests region support at BOTH old and carried positions so a narrow
        // fast-moving patch never strands its cloud when DINOv3 lags one frame behind, then
        // resamples `s0` at the carried position before computing region forces and Detail pull.
        if (u.hasMotionCarry != 0 && u.motionCarryWeight > 0.001) {
            float2 carriedPos = clamp(p.pos + u.motionCarryDelta, 0.015, 0.985);
            float sCarried = sampleCatmullRom(simTex, carriedPos).r;
            float sSupport = max(s0, sCarried);
            float carryMask = smoothstep(0.20, 0.52, sSupport);
            float carryApplied = clamp(u.motionCarryWeight, 0.0, 1.0) * carryMask;
            float2 carry = u.motionCarryDelta * carryApplied;
            p.pos = clamp(p.pos + carry, 0.015, 0.985);
            // Retain carried region support when DINOv3's overlay lags 1 frame behind LiftFeat
            // so the old mask neither pulls carried particles backward nor zeroes Detail/alpha
            // at the carried position.
            s0 = max(sampleCatmullRom(simTex, p.pos).r, sSupport * carryApplied);
        }

        // Edge-only inward attraction: active outside and at the boundary (`s0 < 0.58`), dropping
        // strictly to 0.0 well inside the matching region (`s0 >= 0.58`) so particles never
        // collapse onto a single central peak.
        float inwardWeight = 1.0 - smoothstep(0.28, 0.58, s0);
        float2 pullAccel = float2(0.0);
        float gradLen = 0.0;
        if (inwardWeight > 0.001) {
            constexpr float h1 = 0.035;
            constexpr float h2 = 0.10;
            float2 g1 = float2(
                sampleCatmullRom(simTex, clamp(p.pos + float2(h1, 0.0), 0.0, 1.0)).r -
                sampleCatmullRom(simTex, clamp(p.pos - float2(h1, 0.0), 0.0, 1.0)).r,
                sampleCatmullRom(simTex, clamp(p.pos + float2(0.0, h1), 0.0, 1.0)).r -
                sampleCatmullRom(simTex, clamp(p.pos - float2(0.0, h1), 0.0, 1.0)).r
            ) / (2.0 * h1);
            float2 g2 = float2(
                sampleCatmullRom(simTex, clamp(p.pos + float2(h2, 0.0), 0.0, 1.0)).r -
                sampleCatmullRom(simTex, clamp(p.pos - float2(h2, 0.0), 0.0, 1.0)).r,
                sampleCatmullRom(simTex, clamp(p.pos + float2(0.0, h2), 0.0, 1.0)).r -
                sampleCatmullRom(simTex, clamp(p.pos - float2(0.0, h2), 0.0, 1.0)).r
            ) / (2.0 * h2);
            float2 grad = g1 * 0.55 + g2 * 0.45;
            gradLen = length(grad);
            if (gradLen > 1e-4) {
                float2 dir = grad / gradLen;
                pullAccel = dir * (min(gradLen, 2.5) * 0.48 * inwardWeight);
            }
        }

        // Gentle organic wander & swirl inside the matching region (no central sink).
        float swirlSign = ((p.seed & 1u) != 0u) ? 1.0 : -1.0;
        float2 flow = float2(
            sin(p.pos.y * 12.0 + p.phase * swirlSign),
            cos(p.pos.x * 12.0 - p.phase * swirlSign)
        ) * (0.14 * smoothstep(0.18, 0.60, s0));

        // Optional LiftFeat fine-detail pull strictly inside the matching DINOv3 region.
        // At `detailPull == 0.0` or without a current-epoch detail field, contributes 0.0 so
        // particles match region-only behaviour identically.
        float2 detailAccel = float2(0.0);
        if (u.detailPull > 0.001 && u.hasDetailField != 0) {
            constexpr sampler detailSampler(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
            float2 dgrad = detailGradTex.sample(detailSampler, p.pos).rg;
            float insideRegion = smoothstep(0.22, 0.58, s0);
            detailAccel = dgrad * (0.62 * clamp(u.detailPull, 0.0, 1.0) * insideRegion);
        }

        float2 accel = (pullAccel + flow + detailAccel) * regionPresent;
        if (s0 < 0.08 && gradLen < 0.08) {
            accel += (homePos - p.pos) * 0.75;
        }
        p.vel += accel * dt;

        // Smooth fade-in/fade-out over each particle's lifecycle, gated by both global region
        // presence and local absolute similarity (`s0 > 0.16`).
        float lifeEnv = smoothstep(0.0, 0.14, p.life) * (1.0 - smoothstep(0.84, 1.0, p.life));
        float localMatch = smoothstep(0.16, 0.58, s0);
        float targetAlpha = regionPresent * localMatch * lifeEnv;
        float alphaDecay = exp2(-dt / 0.10);
        p.alpha = mix(targetAlpha, p.alpha, alphaDecay);
        if (p.alpha < 1e-3 && targetAlpha < 1e-3) {
            p.alpha = 0.0;
        }
    } else {
        // Region has gone: zero attraction, smooth dispersion back toward the uniform home grid,
        // and smooth fade-out.
        float2 drift = float2(cos(p.phase), sin(p.phase)) * 0.18;
        p.vel += ((homePos - p.pos) * 1.4 + drift) * dt;
        p.alpha *= exp2(-dt / 0.16);
        if (p.alpha < 1e-3) {
            p.alpha = 0.0;
        }
    }

    // Damping, speed cap, and strict per-tick displacement cap.
    p.vel *= exp2(-dt / 0.22);
    float speed = length(p.vel);
    if (speed > 0.55) {
        p.vel *= (0.55 / speed);
    }
    float2 step = p.vel * dt;
    float stepLen = length(step);
    if (stepLen > u.maxStep && stepLen > 1e-6) {
        step *= (u.maxStep / stepLen);
    }
    p.pos += step;

    if (p.pos.x < 0.015) { p.pos.x = 0.015; p.vel.x = abs(p.vel.x) * 0.4; }
    if (p.pos.x > 0.985) { p.pos.x = 0.985; p.vel.x = -abs(p.vel.x) * 0.4; }
    if (p.pos.y < 0.015) { p.pos.y = 0.015; p.vel.y = abs(p.vel.y) * 0.4; }
    if (p.pos.y > 0.985) { p.pos.y = 0.985; p.vel.y = -abs(p.vel.y) * 0.4; }

    p.phase = fmod(p.phase + dt * 1.8, 6.2831853);
    particles[gid] = p;
}

struct ParticleVertOut {
    float4 position [[position]];
    float2 quadUV;
    float3 color;
    float alpha;
};

vertex ParticleVertOut particleVertex(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    constant ParticleDrawUniforms &u [[buffer(0)]],
    const device Particle *particles [[buffer(1)]],
    texture2d<float> semanticTex [[texture(0)]]
) {
    ParticleVertOut out;
    Particle p = particles[iid];
    if (p.alpha < 0.015) {
        out.position = float4(2.0, 2.0, 0.0, 1.0);
        out.quadUV = float2(0.0);
        out.color = float3(0.0);
        out.alpha = 0.0;
        return out;
    }

    constexpr float2 corners[4] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0,  1.0),
    };
    float2 c = corners[vid];

    float2 rel = float2(u.mirrored != 0 ? (1.0 - p.pos.x) : p.pos.x, p.pos.y);
    float2 viewUV = u.drawRect.xy + rel * u.drawRect.zw;
    float2 ndc = float2(viewUV.x * 2.0 - 1.0, 1.0 - viewUV.y * 2.0);

    float sizeScale = 0.72 + 0.50 * hashFloat01(p.seed ^ 0x55aa55aau);
    float radiusPx = u.baseRadiusPx * sizeScale * (0.65 + 0.35 * p.alpha);
    float2 ndcOffset = c * (2.0 * radiusPx / max(u.viewportSize, float2(1.0)));

    // Keep most of each particle in the region's semantic colour (or the active VisualProgram
    // tint override), lifted/clamped cleanly so overlapping particles stay crisp without white
    // burnout.
    float3 bodyColor;
    if (u.particleTint.w > 0.5) {
        bodyColor = clamp(u.particleTint.rgb * 0.88, 0.0, 0.88);
    } else {
        float3 sem = sampleCatmullRom(semanticTex, p.pos).rgb;
        bodyColor = clamp(mix(sem, max(sem, float3(0.22)) * 1.15, 0.35), 0.0, 0.88);
    }
    out.position = float4(ndc + ndcOffset, 0.0, 1.0);
    out.quadUV = c;
    out.color = bodyColor;
    out.alpha = clamp(p.alpha, 0.0, 1.0);
    return out;
}

fragment float4 particleFragment(ParticleVertOut in [[stage_in]]) {
    float r2 = dot(in.quadUV, in.quadUV);
    if (r2 > 1.0) {
        discard_fragment();
    }
    float halo = exp(-3.6 * r2);
    float core = exp(-24.0 * r2);
    float3 rgb = mix(in.color, float3(0.96, 0.94, 0.86), 0.38 * core);
    float a = clamp(in.alpha * (0.62 * halo + 0.25 * core), 0.0, 0.78);
    return float4(rgb, a);
}
