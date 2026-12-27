# Standalone true-float64 check of Gemma 4 E2B's USM Conformer + embed_audio against the
# float32 reference (`gemma4-e2b-audio-reference.nix`), plus `quiet_tone` layer-11
# perturbation sensitivity. Kept out of the reference derivation (it is run on demand to
# reproduce the conditioning numbers in docs/decisions.md).
#
# Note: transformers 5.27.1 hardcodes `.float()` in Gemma4RMSNorm and
# Gemma4AudioAttention, so this script runs the identical math in pure torch.float64 without
# those downcasts.
#
# Usage:
#   python3 nix/testdata/check_gemma4_e2b_audio_f64.py MODEL_DIR REF_DIR [OUT_DIR]
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers.masking_utils import create_bidirectional_mask
from transformers.models.gemma4.modeling_gemma4 import sliding_window_mask_function

if len(sys.argv) not in (3, 4):
    sys.exit("usage: check_gemma4_e2b_audio_f64.py MODEL_DIR REF_DIR [OUT_DIR]")

model_dir = Path(sys.argv[1])
ref_dir = Path(sys.argv[2])
out_dir = Path(sys.argv[3]) if len(sys.argv) == 4 else None
if out_dir is not None:
    out_dir.mkdir(parents=True, exist_ok=True)

torch.set_grad_enabled(False)
torch.set_num_threads(8)

model = transformers.Gemma4ForConditionalGeneration.from_pretrained(
    model_dir, dtype=torch.float32, attn_implementation="eager", use_kernels=False
).eval()
tower_f32 = model.model.audio_tower
embed_f32 = model.model.embed_audio
ac = model.config.audio_config


def rms(x):
    return math.sqrt(float((x.astype(np.float64) ** 2).mean()))


def compare_np(got, want):
    """Returns (max_rel_rms, worst_row_cos, max_abs, worst_row)."""
    got = got.astype(np.float64)
    want = want.astype(np.float64)
    max_rel = 0.0
    worst_cos = 1.0
    max_abs = 0.0
    worst_row = 0
    for r in range(want.shape[0]):
        diff = np.abs(got[r] - want[r])
        rmax = float(diff.max())
        max_abs = max(max_abs, rmax)
        wrms = rms(want[r])
        rel = rmax / wrms
        if rel > max_rel:
            max_rel = rel
            worst_row = r
        cos = float(np.dot(got[r], want[r]) / (np.linalg.norm(got[r]) * np.linalg.norm(want[r])))
        worst_cos = min(worst_cos, cos)
    return max_rel, worst_cos, max_abs, worst_row


sd = {k: v.detach().to(torch.float64) for k, v in tower_f32.state_dict().items()}
emb_w64 = embed_f32.embedding_projection.weight.detach().to(torch.float64)
eps = float(ac.rms_norm_eps)
grad_clip = float(ac.gradient_clipping)
res_w = float(ac.residual_weight)
chunk = int(ac.attention_chunk_size)
past = int(ac.attention_context_left) - 1
ctx = chunk + past
heads = int(ac.num_attention_heads)
hidden = int(ac.hidden_size)
hd = hidden // heads
softcap = float(ac.attention_logit_cap)
inv_val = float(ac.attention_invalid_logits_value)
q_scale = (hd**-0.5) / math.log(2.0)
k_scale = math.log(1.0 + math.e) / math.log(2.0)

pos_len = ctx // 2 + 1
half = hidden // 2
log_inc = math.log(10000.0) / max(half - 1, 1)
inv_ts = torch.exp(torch.arange(half, dtype=torch.float64) * -log_inc)
pos_ids = torch.arange(ctx // 2, -1, -1, dtype=torch.float64)[:, None]
angles = pos_ids * inv_ts[None, :]
rel_pos64 = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


def rms_norm64(x, w=None):
    ms = (x * x).mean(dim=-1, keepdim=True) + eps
    y = x * torch.pow(ms, -0.5)
    return y * w if w is not None else y


def clipped_lin64(x, pfx):
    x = torch.clamp(x, sd[f"{pfx}.input_min"], sd[f"{pfx}.input_max"])
    y = F.linear(x, sd[f"{pfx}.linear.weight"])
    return torch.clamp(y, sd[f"{pfx}.output_min"], sd[f"{pfx}.output_max"])


def ff64(x, pfx):
    res = x
    h = torch.clamp(x, -grad_clip, grad_clip)
    h = rms_norm64(h, sd[f"{pfx}.pre_layer_norm.weight"])
    h = clipped_lin64(h, f"{pfx}.ffw_layer_1")
    h = F.silu(h)
    h = clipped_lin64(h, f"{pfx}.ffw_layer_2")
    h = torch.clamp(h, -grad_clip, grad_clip)
    h = rms_norm64(h, sd[f"{pfx}.post_layer_norm.weight"])
    return res + h * res_w


def run_conformer_f64(mel_np, mask_np):
    x = torch.from_numpy(mel_np.astype(np.float64))[None, None, :, :]
    m = torch.from_numpy(mask_np.astype(np.bool_))[None, :]
    x = x * m[:, None, :, None]
    x = F.conv2d(x, sd["subsample_conv_projection.layer0.conv.weight"], stride=2, padding=1)
    x = F.relu(
        F.layer_norm(
            x.permute(0, 2, 3, 1),
            (128,),
            sd["subsample_conv_projection.layer0.norm.weight"],
            None,
            eps,
        )
    ).permute(0, 3, 1, 2)
    m = m[:, ::2]
    x = x * m[:, None, :, None]
    x = F.conv2d(x, sd["subsample_conv_projection.layer1.conv.weight"], stride=2, padding=1)
    x = F.relu(
        F.layer_norm(
            x.permute(0, 2, 3, 1),
            (32,),
            sd["subsample_conv_projection.layer1.norm.weight"],
            None,
            eps,
        )
    ).permute(0, 3, 1, 2)
    m = m[:, ::2]
    seq_len = x.shape[2]
    h = F.linear(
        x.permute(0, 2, 3, 1).reshape(1, seq_len, hidden),
        sd["subsample_conv_projection.input_proj_linear.weight"],
    )
    sscp = h[0].numpy().copy()

    num_blocks = (seq_len + chunk - 1) // chunk
    pad_q = num_blocks * chunk - seq_len
    m_list = m[0].tolist()
    inv = torch.zeros((1, 1, num_blocks, chunk, ctx), dtype=torch.bool)
    for b in range(num_blocks):
        for r in range(chunk):
            q = b * chunk + r
            for c in range(ctx):
                k = b * chunk + c - past
                valid = q < seq_len and 0 <= k < seq_len and m_list[k] and k <= q and (q - k) < past
                inv[0, 0, b, r, c] = not valid

    layers = []
    for idx in range(int(ac.num_hidden_layers)):
        lp = f"layers.{idx}"
        h = ff64(h, f"{lp}.feed_forward1")
        res = h
        pre = rms_norm64(torch.clamp(h, -grad_clip, grad_clip), sd[f"{lp}.norm_pre_attn.weight"])
        ap = f"{lp}.self_attn"
        q = clipped_lin64(pre, f"{ap}.q_proj").view(1, seq_len, heads, hd)
        k = clipped_lin64(pre, f"{ap}.k_proj").view(1, seq_len, heads, hd)
        v = clipped_lin64(pre, f"{ap}.v_proj").view(1, seq_len, heads, hd)
        q = q * q_scale * F.softplus(sd[f"{ap}.per_dim_scale"])
        k = k * k_scale

        q_b = F.pad(q, (0, 0, 0, 0, 0, pad_q)).reshape(1, num_blocks, chunk, heads, hd).permute(0, 3, 1, 2, 4)
        k_c = F.pad(k, (0, 0, 0, 0, past, chunk - 1)).unfold(1, ctx, chunk).movedim(-1, 2)
        v_c = F.pad(v, (0, 0, 0, 0, past, chunk - 1)).unfold(1, ctx, chunk).movedim(-1, 2)
        ac_m = q_b @ k_c.permute(0, 3, 1, 4, 2)

        rk = F.linear(rel_pos64, sd[f"{ap}.relative_k_proj.weight"]).view(pos_len, heads, hd)
        bd = q_b.reshape(1, heads, -1, hd) @ rk.permute(1, 2, 0)
        bd = bd.reshape(1, heads, num_blocks, chunk, pos_len)
        bd = (
            F.pad(bd, (0, ctx + 1 - pos_len))
            .view(1, heads, num_blocks, chunk * (ctx + 1))[..., : chunk * ctx]
            .view(1, heads, num_blocks, chunk, ctx)
        )

        scores = torch.tanh((ac_m + bd) / softcap) * softcap
        scores = scores.masked_fill(inv, inv_val)
        w_attn = F.softmax(scores, dim=-1)
        out = (
            (w_attn @ v_c.permute(0, 3, 1, 2, 4))
            .permute(0, 2, 3, 1, 4)
            .reshape(1, num_blocks * chunk, hidden)[:, :seq_len]
        )
        out = clipped_lin64(out, f"{ap}.post")
        out = rms_norm64(torch.clamp(out, -grad_clip, grad_clip), sd[f"{lp}.norm_post_attn.weight"])
        h = res + out

        cp = f"{lp}.lconv1d"
        res_c = h
        hc = rms_norm64(h, sd[f"{cp}.pre_layer_norm.weight"])
        hc = F.glu(clipped_lin64(hc, f"{cp}.linear_start"), dim=-1)
        hc = F.pad(hc.transpose(1, 2), (int(ac.conv_kernel_size) - 1, 0))
        hc = F.conv1d(hc, sd[f"{cp}.depthwise_conv1d.weight"], groups=hidden).transpose(1, 2)
        hc = F.silu(rms_norm64(torch.clamp(hc, -grad_clip, grad_clip), sd[f"{cp}.conv_norm.weight"]))
        h = res_c + clipped_lin64(hc, f"{cp}.linear_end")

        h = ff64(h, f"{lp}.feed_forward2")
        h = rms_norm64(torch.clamp(h, -grad_clip, grad_clip), sd[f"{lp}.norm_out.weight"])
        layers.append(h[0].numpy().copy())

    proj = F.linear(h, sd["output_proj.weight"], sd["output_proj.bias"])
    emb = F.linear(rms_norm64(proj[m]), emb_w64)
    return sscp, layers, proj[0].numpy().copy(), emb.numpy().copy()


idx = json.load(open(ref_dir / "index.json"))
target_clips = ("andrew_keen", "silence_zero", "quiet_tone", "chord_c_major", "max_480000", "chirp_sweep")
for p in idx["processed"]:
    name = p["clip"]
    if name not in target_clips:
        continue
    mel = np.fromfile(ref_dir / p["mel"], dtype="<f4").reshape(p["num_mel_frames"], 128)
    mask = np.fromfile(ref_dir / p["mel_mask"], dtype=np.uint8).astype(np.bool_)
    ref_emb = np.fromfile(ref_dir / p["embeddings"], dtype="<f4").reshape(p["num_tokens"], 1536)

    _, layers64, _, emb64 = run_conformer_f64(mel, mask)
    if out_dir is not None:
        emb64.astype("<f8").tofile(out_dir / f"{name}_emb_f64.bin")
    rel, cos, mx, r = compare_np(ref_emb, emb64)
    print(f"PyTorch f32 vs f64  {name:14} embed_audio: rel={rel:.3e} (row {r}) cos={cos:.8f} max={mx:.3e}", flush=True)

    if p.get("layer_dumps") is not None:
        ld = p["layer_dumps"]
        t = ld["enc_frames"]
        for i in (10, 11):
            l_ref = np.fromfile(ref_dir / ld["layers"][i], dtype="<f4").reshape(t, 1024)
            rl, cl, ml, rrow = compare_np(l_ref, layers64[i])
            print(f"  PT f32 vs f64 {name} layer_{i:02}: rel={rl:.3e} (row {rrow}) cos={cl:.8f} max={ml:.3e}", flush=True)
        if out_dir is not None:
            layers64[11].astype("<f8").tofile(out_dir / f"{name}_l11_f64.bin")

# Perturbation sensitivity on quiet_tone only: perturb PyTorch's layer_10 output and run PyTorch layer_11.
qt = [p for p in idx["processed"] if p["clip"] == "quiet_tone"][0]
ld = qt["layer_dumps"]
t = ld["enc_frames"]
l10 = torch.from_numpy(np.fromfile(ref_dir / ld["layers"][10], dtype="<f4").reshape(1, t, 1024).copy())
l11_ref = np.fromfile(ref_dir / ld["layers"][11], dtype="<f4").reshape(t, 1024)
out_mask = torch.ones((1, t), dtype=torch.bool)
pos_emb = tower_f32.rel_pos_enc(l10)
attn_mask = create_bidirectional_mask(
    config=tower_f32.config,
    inputs_embeds=l10,
    attention_mask=out_mask,
    and_mask_function=sliding_window_mask_function((past, 0)),
)
attn_mask = tower_f32._convert_4d_mask_to_blocked_5d(attn_mask)
base_l11 = tower_f32.layers[11](l10, attention_mask=attn_mask, position_embeddings=pos_emb)[0].numpy()
assert float(np.abs(base_l11 - l11_ref).max()) == 0.0
rng = np.random.default_rng(0)
for mag in (1e-5, 4e-5, 1e-4, 3e-4):
    noise = torch.from_numpy(rng.normal(0.0, mag, size=l10.shape).astype(np.float32))
    pert_l11 = tower_f32.layers[11](l10 + noise, attention_mask=attn_mask, position_embeddings=pos_emb)[0].numpy()
    rl, cl, ml, rrow = compare_np(pert_l11, base_l11)
    print(
        f"PT layer_11 sensitivity to N(0, {mag:.0e}) on quiet_tone l10: "
        f"rel={rl:.3e} (row {rrow}) cos={cl:.8f} max={ml:.3e}",
        flush=True,
    )
