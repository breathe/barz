//! Paired evaluation harness for sharper still photos in `barz-camera`.
//!
//! Compares `480x640` (simulated live video frame) against `1440x1920` (sharper still photo)
//! through `barz-camera`'s exact `SYSTEM` prompt, `detect_objects` -> `Ask::detect` path, greedy
//! decoding, and Gemma 4 image preprocessing (`budget = 280`, plus controlled `280` vs `560`
//! on MLX as a separate diagnostic). While the frozen manifest's `evaluation_protocol` names
//! `barz_camera::Camera::send`, this harness drives `barz_agent::Assistant::send` directly with
//! `barz-camera`'s copied `SYSTEM` prompt and `detect_objects` tool, a stub `track_objects`, and
//! a `CurrentTurnOnly` `History` strategy so every case runs in isolation with zero leaked context.
//!
//! The frozen manifest (`apps/camera/core/testdata/sharper-photo-manifest.json`, SHA-256
//! `4831fb6639644f902cc803e09808d579dc90fef4c58a39a051a602b909719228`) holds the 25 Wikimedia
//! Commons CC0 titles/URLs, questions, boxes, and scoring rules; the images themselves stay
//! local outside Git (three object scenes contain people). Pass `--images-dir DIR` pointing at
//! the directory containing `sharp_1440x1920/` and `small_480x640/` (or copy the manifest beside
//! those directories and omit `--images-dir`).
//!
//! Also supports:
//! - `--synthetic`: separate 6-case deterministic synthetic 3:4 small-text chart suite (5x7
//!   bitmap codes at heights 14, 21, 28, 35 px @ 1920; diagnostic only, separate from the
//!   real-photo ship bar).
//! - `--track-parity`: cross-resolution LiftFeat parity checking `reference(area_shrink(1440x1920))`
//!   against `reference(480x640)` on all 14 object scenes across identity, shifted, and scaled frames.
//!
//! Usage:
//!   cargo run --release -p barz-camera --example sharper_photo_eval -- \
//!     --eval apps/camera/core/testdata/sharper-photo-manifest.json --images-dir IMAGES_DIR \
//!     --model MODEL_PATH --budget 280 [--out RAW.jsonl]
//!   cargo run --release -p barz-camera --example sharper_photo_eval -- \
//!     --synthetic --model MODEL_PATH --budget 280
//!   cargo run --release -p barz-camera --example sharper_photo_eval -- \
//!     --track-parity apps/camera/core/testdata/sharper-photo-manifest.json \
//!     --images-dir IMAGES_DIR --tracker LIFTFEAT_TFLITE

use barz_agent::assistant::{self, Assistant};
use barz_agent::history::{Entry, History, Room};
use barz_agent::{Ask, Image, LabelledBox};
use barz_gen::chat::{Role, Tool};
use barz_track::liftfeat::ImageTracker;
use barz_track::{By, Rect};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

/// Same system prompt as `apps/camera/core/src/lib.rs`.
const SYSTEM: &str = "You look at one photo with the user. To find, show or point at things, call detect_objects \
                      with what to look for. To track or follow things, call track_objects with what to follow. \
                      Act without asking the user first.";

/// Isolated single-turn history so each benchmark case starts with zero prior photos or turns.
struct CurrentTurnOnly;

impl History for CurrentTurnOnly {
    fn fit(&mut self, window: &mut Vec<Entry>, _room: &mut Room<'_>) -> Result<bool, barz_agent::Error> {
        let keep_from = window.iter().rposition(|e| e.message.role == Role::User).unwrap_or(0);
        if keep_from > 0 {
            window.drain(..keep_from);
            return Ok(true);
        }
        Ok(false)
    }
}

/// Minimal standard FIPS 180-4 SHA-256 (avoids adding external crate dependencies).
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (hv, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hv = hv.wrapping_add(v);
        }
    }
    let mut out = String::with_capacity(64);
    for v in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{v:08x}");
    }
    out
}

fn decode_rgb_png(path: &Path) -> Result<(Vec<u8>, usize, usize), String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| format!("{}: {e}", path.display()))?;
    let mut buf = vec![0u8; reader.output_buffer_size().ok_or("png buffer size overflow")?];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let bytes = &buf[..info.buffer_size()];
    let (w, h) = (info.width as usize, info.height as usize);
    let rgb = match info.color_type {
        png::ColorType::Rgb => bytes.to_vec(),
        png::ColorType::Rgba => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[1], c[2]])
            .collect(),
        png::ColorType::Grayscale => bytes.iter().flat_map(|&g| [g, g, g]).collect(),
        other => return Err(format!("{}: unsupported png color type {other:?}", path.display())),
    };
    Ok((rgb, w, h))
}

/// Area-averaged RGB8 downscale (exact continuous box-overlap average, candidate shrink
/// evaluated before `tracker.reference`).
fn area_shrink_rgb(rgb: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return rgb.to_vec();
    }
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let scale_x = src_w as f64 / dst_w as f64;
    let scale_y = src_h as f64 / dst_h as f64;
    for dy in 0..dst_h {
        let sy0 = dy as f64 * scale_y;
        let sy1 = (dy + 1) as f64 * scale_y;
        let iy0 = sy0.floor() as usize;
        let iy1 = (sy1.ceil() as usize).min(src_h);
        for dx in 0..dst_w {
            let sx0 = dx as f64 * scale_x;
            let sx1 = (dx + 1) as f64 * scale_x;
            let ix0 = sx0.floor() as usize;
            let ix1 = (sx1.ceil() as usize).min(src_w);
            let mut sum = [0.0f64; 3];
            let mut area = 0.0f64;
            for sy in iy0..iy1 {
                let wy = (sy1.min((sy + 1) as f64) - sy0.max(sy as f64)).max(0.0);
                if wy == 0.0 {
                    continue;
                }
                for sx in ix0..ix1 {
                    let wx = (sx1.min((sx + 1) as f64) - sx0.max(sx as f64)).max(0.0);
                    let w = wx * wy;
                    let off = (sy * src_w + sx) * 3;
                    sum[0] += w * f64::from(rgb[off]);
                    sum[1] += w * f64::from(rgb[off + 1]);
                    sum[2] += w * f64::from(rgb[off + 2]);
                    area += w;
                }
            }
            let dst_off = (dy * dst_w + dx) * 3;
            for c in 0..3 {
                out[dst_off + c] = (sum[c] / area.max(1e-12)).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn norm_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        let mapped = match ch {
            '\u{2019}' | '\u{2018}' => '\'',
            '\u{2013}' | '\u{2014}' => '-',
            c if c.is_whitespace() => ' ',
            c => c,
        };
        for lc in mapped.to_lowercase() {
            if lc == ' ' {
                if !prev_space {
                    out.push(' ');
                    prev_space = true;
                }
            } else {
                out.push(lc);
                prev_space = false;
            }
        }
    }
    out.trim().to_string()
}

fn is_alnum(b: u8) -> bool {
    b.is_ascii_alphanumeric()
}

fn has_word(haystack: &str, needle: &str) -> bool {
    let needle = norm_text(needle);
    if needle.is_empty() {
        return false;
    }
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(&needle) {
        let abs = start + pos;
        let end = abs + nb.len();
        let left_ok = abs == 0 || !is_alnum(hb[abs - 1]);
        let right_ok = end == hb.len() || !is_alnum(hb[end]);
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Canonical decimal key scaled to 10^-6 integer units (exact for prices/percentages/dates,
/// so `"36"` == `"36.00"` while `"36.50"` != `"36.00"` and `"11.80"` != `"1.80"`).
fn parse_scaled_number(tok: &str) -> Option<i64> {
    if tok.is_empty() {
        return None;
    }
    let mut parts = tok.split('.');
    let int_part = parts.next()?;
    let frac_part = parts.next();
    if parts.next().is_some() || int_part.is_empty() || !int_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let whole: i64 = int_part.parse().ok()?;
    let frac: i64 = match frac_part {
        None => 0,
        Some(f) => {
            if f.is_empty() || f.len() > 6 || !f.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let mut padded = String::from(f);
            while padded.len() < 6 {
                padded.push('0');
            }
            padded.parse().ok()?
        }
    };
    whole.checked_mul(1_000_000)?.checked_add(frac)
}

fn split_alnum_dot_tokens(s: &str, keep_dot: bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        let keep = ch.is_ascii_alphanumeric() || (keep_dot && ch == '.');
        if keep {
            cur.push(ch);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn strip_ordinal_suffix(tok: &str) -> &str {
    for suf in ["st", "nd", "rd", "th"] {
        if let Some(stem) = tok.strip_suffix(suf)
            && !stem.is_empty()
            && stem.bytes().all(|b| b.is_ascii_digit())
        {
            return stem;
        }
    }
    tok
}

fn score_text_case(answer: &str, case: &Value) -> bool {
    let n = norm_text(answer);
    if let Some(forbids) = case["forbid_any_of"].as_array() {
        for b in forbids {
            if let Some(s) = b.as_str()
                && has_word(&n, s)
            {
                return false;
            }
        }
    }
    if let Some(groups) = case["accept_all_of"].as_array() {
        for g in groups {
            let opts = g.as_array().expect("accept_all_of group array");
            if !opts.iter().any(|o| o.as_str().is_some_and(|s| has_word(&n, s))) {
                return false;
            }
        }
    }
    match case["score_kind"].as_str().unwrap_or("") {
        kind @ ("numeric_exact" | "date_exact" | "numeric_and_words") => {
            let want = parse_scaled_number(case["expected_number"].as_str().unwrap()).unwrap();
            let mut allowed = BTreeSet::new();
            allowed.insert(want);
            if let Some(opts) = case.get("optional_numbers").and_then(Value::as_array) {
                for o in opts {
                    if let Some(v) = o.as_str().and_then(parse_scaled_number) {
                        allowed.insert(v);
                    }
                }
            }
            let digit_toks: Vec<String> = split_alnum_dot_tokens(&n, true)
                .into_iter()
                .map(|t| t.trim_matches('.').to_string())
                .filter(|t| t.bytes().any(|b| b.is_ascii_digit()))
                .collect();
            if digit_toks.is_empty() {
                return false;
            }
            let mut found = BTreeSet::new();
            for tok in &digit_toks {
                let cleaned = if kind == "date_exact" {
                    strip_ordinal_suffix(tok)
                } else {
                    tok.as_str()
                };
                let Some(val) = parse_scaled_number(cleaned) else {
                    return false;
                };
                found.insert(val);
            }
            found.contains(&want) && found.is_subset(&allowed)
        }
        "code_and_word_exact" => {
            let want_code = case["expected_code"].as_str().unwrap().to_lowercase();
            let toks: Vec<String> = split_alnum_dot_tokens(&n, false)
                .into_iter()
                .filter(|t| t.bytes().any(|b| b.is_ascii_digit()))
                .collect();
            !toks.is_empty() && toks.iter().all(|t| t == &want_code)
        }
        "keyword_phrase" => true,
        other => panic!("unknown score_kind: {other}"),
    }
}

fn self_check_scorer() {
    let chablis = json!({"score_kind": "numeric_exact", "expected_number": "36.00", "accept_all_of": [], "forbid_any_of": ["29.00"]});
    assert!(score_text_case("36", &chablis));
    assert!(score_text_case("£36.00.", &chablis));
    assert!(!score_text_case("£36.50", &chablis));
    assert!(!score_text_case("£36 or £29", &chablis));
    assert!(!score_text_case("£360", &chablis));
    let orange = json!({"score_kind": "numeric_exact", "expected_number": "1.80", "accept_all_of": [], "forbid_any_of": ["1.30"]});
    assert!(score_text_case("The price is £1.80.", &orange));
    assert!(!score_text_case("11.80", &orange));
    assert!(!score_text_case("£1.80 or £1.30", &orange));
    let date = json!({"score_kind": "date_exact", "expected_number": "4", "optional_numbers": ["1936"], "accept_all_of": [["july"]], "forbid_any_of": ["june"]});
    assert!(score_text_case("4th July", &date));
    assert!(score_text_case("4th July 1936", &date));
    assert!(score_text_case("July 4, 1936", &date));
    assert!(!score_text_case("4th July 1937", &date));
    assert!(!score_text_case("14th July 1936", &date));
    let hume = json!({"score_kind": "numeric_and_words", "expected_number": "16", "accept_all_of": [["hume"], ["street", "st"]], "forbid_any_of": []});
    assert!(score_text_case("Hume Street - 16", &hume));
    assert!(!score_text_case("Hume Street 116", &hume));
    let belley = json!({"score_kind": "code_and_word_exact", "expected_code": "01300", "accept_all_of": [["belley"]], "forbid_any_of": []});
    assert!(score_text_case("01300 BELLEY", &belley));
    assert!(!score_text_case("01300X BELLEY", &belley));
    assert!(!score_text_case("1300 BELLEY", &belley));
}

fn box_iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    let ua = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0) + (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0) - inter;
    if ua > 0.0 { inter / ua } else { 0.0 }
}

fn tool_decl(name: &str, description: &str, properties: Value, required: &[&str]) -> Tool {
    serde_json::from_value(json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }))
    .expect("tool decl")
}

struct EvalHarness {
    assistant: Assistant,
    photo: Rc<RefCell<Option<Image>>>,
    detected: Rc<RefCell<Vec<LabelledBox>>>,
    detect_answer: Rc<RefCell<Option<String>>>,
    events: Rc<RefCell<Vec<Value>>>,
}

impl EvalHarness {
    fn open(model: &Path, budget: usize) -> Result<Self, String> {
        let cfg = assistant::Config::from_json(
            &json!({
                "model": model,
                "device": "gpu",
                "image_tokens": budget,
                "thinking": false,
                "max_tokens": 128,
            })
            .to_string(),
        )?;
        let events: Rc<RefCell<Vec<Value>>> = Rc::default();
        let ev_sink = events.clone();
        let mut assistant = Assistant::open(&cfg, move |line| {
            if let Ok(v) = serde_json::from_str::<Value>(line) {
                ev_sink.borrow_mut().push(v);
            }
        })?;
        assistant.agent().system(SYSTEM);
        assistant.agent().history(CurrentTurnOnly);

        let photo: Rc<RefCell<Option<Image>>> = Rc::default();
        let detected: Rc<RefCell<Vec<LabelledBox>>> = Rc::default();
        let detect_answer: Rc<RefCell<Option<String>>> = Rc::default();

        let (p_ref, d_ref, a_ref) = (photo.clone(), detected.clone(), detect_answer.clone());
        assistant.agent().tool_asking(
            tool_decl(
                "detect_objects",
                "Finds things in the photo and draws a labelled box around each one found. What it finds \
                 stays detected, for track_objects to follow.",
                json!({
                    "what": {
                        "type": "string",
                        "description": "What to look for, as the user said it: \"the cup\", \"the chairs\".",
                    },
                }),
                &["what"],
            ),
            move |arguments, model: &mut dyn Ask| {
                let what = arguments.get("what").and_then(Value::as_str).unwrap_or_default().trim();
                let Some(img) = p_ref.borrow().clone() else {
                    return json!({"detected": "nothing", "reason": "there is no photo"});
                };
                match model.detect(what, &img) {
                    Ok(det) => {
                        *a_ref.borrow_mut() = Some(det.answer.clone());
                        let labels: Vec<String> = det.boxes.iter().map(|b| b.label.clone()).collect();
                        *d_ref.borrow_mut() = det.boxes;
                        if labels.is_empty() {
                            json!({"detected": "nothing", "reason": format!("{what} was not found in the photo")})
                        } else {
                            json!({"detected": labels.join(", "), "tracking": "off; track_objects follows what is detected"})
                        }
                    }
                    Err(e) => json!({"detected": "nothing", "reason": e.to_string()}),
                }
            },
        );
        assistant.agent().tool_asking(
            tool_decl(
                "track_objects",
                "Follows things in live video: switches the camera back to live and keeps a box on each \
                 as the camera moves. It follows the detected things named, and detects first any that \
                 are not detected yet.",
                json!({
                    "what": {
                        "type": "string",
                        "description": "What to follow, by name: \"the cup\". \"everything\" for all that is detected.",
                    },
                }),
                &["what"],
            ),
            move |_args, _model| json!({"tracking": "off", "reason": "no tracker is loaded"}),
        );

        Ok(EvalHarness {
            assistant,
            photo,
            detected,
            detect_answer,
            events,
        })
    }

    fn run_text(&mut self, question: &str, img: Image) -> Result<(String, f64), String> {
        *self.photo.borrow_mut() = Some(img.clone());
        self.detected.borrow_mut().clear();
        *self.detect_answer.borrow_mut() = None;
        let from = self.events.borrow().len();
        let t0 = Instant::now();
        self.assistant.send(question, Some(img))?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let text: String = self.events.borrow()[from..]
            .iter()
            .filter(|e| e["event"] == "text")
            .filter_map(|e| e["delta"].as_str())
            .collect();
        Ok((text.trim().to_string(), ms))
    }

    fn run_detect(
        &mut self,
        prompt: &str,
        img: Image,
    ) -> Result<(Vec<LabelledBox>, Option<String>, String, f64), String> {
        *self.photo.borrow_mut() = Some(img.clone());
        self.detected.borrow_mut().clear();
        *self.detect_answer.borrow_mut() = None;
        let from = self.events.borrow().len();
        let t0 = Instant::now();
        self.assistant.send(prompt, Some(img))?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let text: String = self.events.borrow()[from..]
            .iter()
            .filter(|e| e["event"] == "text")
            .filter_map(|e| e["delta"].as_str())
            .collect();
        let boxes = self.detected.borrow().clone();
        let raw_det = self.detect_answer.borrow().clone();
        Ok((boxes, raw_det, text.trim().to_string(), ms))
    }
}

fn verify_and_decode_png(base: &Path, rel: &str, expected_sha: &str) -> Result<(Vec<u8>, usize, usize), String> {
    let path = base.join(rel);
    let raw = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let got = sha256_hex(&raw);
    if got != expected_sha {
        return Err(format!(
            "SHA-256 mismatch for {}: got {got}, expected {expected_sha}",
            path.display()
        ));
    }
    decode_rgb_png(&path)
}

fn verify_and_load_png(base: &Path, rel: &str, expected_sha: &str) -> Result<Image, String> {
    let (rgb, w, h) = verify_and_decode_png(base, rel, expected_sha)?;
    Image::from_rgb(&rgb, w, h)
}

fn cmd_eval(
    manifest_path: &Path,
    images_dir: Option<&Path>,
    model_path: &Path,
    budget: usize,
    out_jsonl: Option<&Path>,
) -> Result<(), String> {
    self_check_scorer();
    let mraw = std::fs::read(manifest_path).map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    let mhash = sha256_hex(&mraw);
    let manifest: Value = serde_json::from_slice(&mraw).map_err(|e| e.to_string())?;
    let base_dir = images_dir.unwrap_or_else(|| manifest_path.parent().unwrap_or_else(|| Path::new(".")));
    let real_text = manifest["real_text"].as_array().ok_or("missing real_text")?;
    let real_objects = manifest["real_objects"].as_array().ok_or("missing real_objects")?;

    println!("=== SHARPER PHOTO EVAL ===");
    println!("manifest: {} (sha256={mhash})", manifest_path.display());
    println!("model:    {} (budget={budget})", model_path.display());

    // Pre-verify all 56 image SHA-256 hashes before loading the model.
    let mut text_imgs = Vec::with_capacity(real_text.len());
    for c in real_text {
        let small = verify_and_load_png(
            base_dir,
            c["small_path"].as_str().unwrap(),
            c["small_sha256"].as_str().unwrap(),
        )?;
        let sharp = verify_and_load_png(
            base_dir,
            c["sharp_path"].as_str().unwrap(),
            c["sharp_sha256"].as_str().unwrap(),
        )?;
        text_imgs.push((small, sharp));
    }
    let mut obj_imgs = Vec::with_capacity(real_objects.len());
    for c in real_objects {
        let small = verify_and_load_png(
            base_dir,
            c["small_path"].as_str().unwrap(),
            c["small_sha256"].as_str().unwrap(),
        )?;
        let sharp = verify_and_load_png(
            base_dir,
            c["sharp_path"].as_str().unwrap(),
            c["sharp_sha256"].as_str().unwrap(),
        )?;
        obj_imgs.push((small, sharp));
    }
    println!(
        "verified {} text image pairs and {} object image pairs.",
        text_imgs.len(),
        obj_imgs.len()
    );

    let mut harness = EvalHarness::open(model_path, budget)?;
    let mut log_file = match out_jsonl {
        Some(p) => Some(File::create(p).map_err(|e| format!("{}: {e}", p.display()))?),
        None => None,
    };

    // --- 1. Real Text ---
    println!(
        "\n--- REAL TEXT ({} cases: 11 small_text + 3 control) ---",
        real_text.len()
    );
    let (mut t_sm_ok, mut t_sh_ok) = (0usize, 0usize);
    let (mut t_small_sm_ok, mut t_small_sh_ok) = (0usize, 0usize);
    let (mut t_ctl_sm_ok, mut t_ctl_sh_ok) = (0usize, 0usize);
    let (mut t_win, mut t_loss, mut t_both, mut t_none) = (0usize, 0usize, 0usize, 0usize);
    let (mut t_sm_ms, mut t_sh_ms) = (Vec::new(), Vec::new());

    for (c, (sm_img, sh_img)) in real_text.iter().zip(text_imgs) {
        let id = c["id"].as_str().unwrap();
        let role = c["role"].as_str().unwrap();
        let q = c["question"].as_str().unwrap();
        let gt = c["ground_truth"].as_str().unwrap();
        let cap = c["cap_height_px_1440x1920"].as_u64().unwrap_or(0);

        let (sm_ans, sm_ms) = harness.run_text(q, sm_img)?;
        let (sh_ans, sh_ms) = harness.run_text(q, sh_img)?;
        let sm_pass = score_text_case(&sm_ans, c);
        let sh_pass = score_text_case(&sh_ans, c);
        t_sm_ms.push(sm_ms);
        t_sh_ms.push(sh_ms);

        if sm_pass {
            t_sm_ok += 1;
        }
        if sh_pass {
            t_sh_ok += 1;
        }
        if role == "small_text" {
            if sm_pass {
                t_small_sm_ok += 1;
            }
            if sh_pass {
                t_small_sh_ok += 1;
            }
        } else {
            if sm_pass {
                t_ctl_sm_ok += 1;
            }
            if sh_pass {
                t_ctl_sh_ok += 1;
            }
        }
        let pair = match (sm_pass, sh_pass) {
            (false, true) => {
                t_win += 1;
                "WIN "
            }
            (true, false) => {
                t_loss += 1;
                "LOSS"
            }
            (true, true) => {
                t_both += 1;
                "BOTH"
            }
            (false, false) => {
                t_none += 1;
                "NONE"
            }
        };
        println!(
            "  {id:24} [{role:10} cap={cap:2}px] {pair} | GT={gt:?} | small({sm_pass})={sm_ans:?} | sharp({sh_pass})={sh_ans:?}"
        );
        if let Some(f) = &mut log_file {
            let rec = json!({
                "kind": "real_text", "id": id, "role": role, "cap_height_px_1440x1920": cap,
                "budget": budget, "ground_truth": gt,
                "small": {"pass": sm_pass, "answer": sm_ans, "ms": sm_ms},
                "sharp": {"pass": sh_pass, "answer": sh_ans, "ms": sh_ms},
                "paired": pair.trim(),
            });
            writeln!(f, "{rec}").map_err(|e| e.to_string())?;
        }
    }

    // --- 2. Real Objects ---
    println!("\n--- REAL OBJECTS ({} cases) ---", real_objects.len());
    let (mut o_sm_ok, mut o_sh_ok) = (0usize, 0usize);
    let (mut o_sm_iou_sum, mut o_sh_iou_sum) = (0.0f64, 0.0f64);
    let (mut o_win, mut o_loss, mut o_both, mut o_none) = (0usize, 0usize, 0usize, 0usize);
    // Area buckets: <1%, 1-2%, >2%
    let mut bucket_sm = [(0usize, 0.0f64, 0usize); 3];
    let mut bucket_sh = [(0usize, 0.0f64, 0usize); 3];
    let (mut o_sm_ms, mut o_sh_ms) = (Vec::new(), Vec::new());

    for (c, (sm_img, sh_img)) in real_objects.iter().zip(obj_imgs) {
        let id = c["id"].as_str().unwrap();
        let prompt = c["prompt"].as_str().unwrap();
        let area_pct = c["area_pct"].as_f64().unwrap();
        let b_arr = c["box"].as_array().unwrap();
        let gt_box = [
            b_arr[0].as_f64().unwrap(),
            b_arr[1].as_f64().unwrap(),
            b_arr[2].as_f64().unwrap(),
            b_arr[3].as_f64().unwrap(),
        ];

        let (sm_boxes, sm_raw_det, sm_txt, sm_ms) = harness.run_detect(prompt, sm_img)?;
        let (sh_boxes, sh_raw_det, sh_txt, sh_ms) = harness.run_detect(prompt, sh_img)?;
        o_sm_ms.push(sm_ms);
        o_sh_ms.push(sh_ms);

        let eval_boxes = |boxes: &[LabelledBox]| -> (f64, f64, usize) {
            if boxes.is_empty() {
                return (0.0, 0.0, 0);
            }
            let first = box_iou([boxes[0].x0, boxes[0].y0, boxes[0].x1, boxes[0].y1], gt_box);
            let max_any = boxes
                .iter()
                .map(|b| box_iou([b.x0, b.y0, b.x1, b.y1], gt_box))
                .fold(0.0, f64::max);
            (first, max_any, boxes.len())
        };
        let (sm_iou, sm_max_any, sm_n) = eval_boxes(&sm_boxes);
        let (sh_iou, sh_max_any, sh_n) = eval_boxes(&sh_boxes);
        let sm_pass = sm_iou >= 0.5;
        let sh_pass = sh_iou >= 0.5;
        o_sm_iou_sum += sm_iou;
        o_sh_iou_sum += sh_iou;
        if sm_pass {
            o_sm_ok += 1;
        }
        if sh_pass {
            o_sh_ok += 1;
        }
        let bi = if area_pct < 1.0 {
            0
        } else if area_pct <= 2.0 {
            1
        } else {
            2
        };
        bucket_sm[bi].0 += usize::from(sm_pass);
        bucket_sm[bi].1 += sm_iou;
        bucket_sm[bi].2 += 1;
        bucket_sh[bi].0 += usize::from(sh_pass);
        bucket_sh[bi].1 += sh_iou;
        bucket_sh[bi].2 += 1;

        let pair = match (sm_pass, sh_pass) {
            (false, true) => {
                o_win += 1;
                "WIN "
            }
            (true, false) => {
                o_loss += 1;
                "LOSS"
            }
            (true, true) => {
                o_both += 1;
                "BOTH"
            }
            (false, false) => {
                o_none += 1;
                "NONE"
            }
        };
        println!(
            "  {id:24} [area={area_pct:4.2}%] {pair} | small IoU={sm_iou:.3} (n={sm_n}, max={sm_max_any:.3}) | sharp IoU={sh_iou:.3} (n={sh_n}, max={sh_max_any:.3}) | prompt={prompt:?}"
        );
        if let Some(f) = &mut log_file {
            let rec = json!({
                "kind": "real_object", "id": id, "area_pct": area_pct, "prompt": prompt, "gt_box": gt_box,
                "budget": budget,
                "small": {"iou": sm_iou, "max_any_iou": sm_max_any, "n_boxes": sm_n, "pass": sm_pass, "raw_detect": sm_raw_det, "text": sm_txt, "ms": sm_ms},
                "sharp": {"iou": sh_iou, "max_any_iou": sh_max_any, "n_boxes": sh_n, "pass": sh_pass, "raw_detect": sh_raw_det, "text": sh_txt, "ms": sh_ms},
                "paired": pair.trim(),
            });
            writeln!(f, "{rec}").map_err(|e| e.to_string())?;
        }
    }

    let text_net = t_sh_ok as isize - t_sm_ok as isize;
    let obj_net = o_sh_ok as isize - o_sm_ok as isize;
    let n_obj = real_objects.len().max(1) as f64;
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    println!("\n=== SUMMARY (budget={budget}) ===");
    println!(
        "  REAL TEXT (14):    small={t_sm_ok}/14  sharp={t_sh_ok}/14  net={text_net:+}  (paired: win={t_win}, loss={t_loss}, both={t_both}, none={t_none})"
    );
    println!("    small_text (11): small={t_small_sm_ok}/11  sharp={t_small_sh_ok}/11");
    println!("    control    (3):  small={t_ctl_sm_ok}/3   sharp={t_ctl_sh_ok}/3");
    println!(
        "  REAL OBJECTS (14): small={o_sm_ok}/14 (meanIoU={:.4})  sharp={o_sh_ok}/14 (meanIoU={:.4})  net={obj_net:+}  (paired: win={o_win}, loss={o_loss}, both={o_both}, none={o_none})",
        o_sm_iou_sum / n_obj,
        o_sh_iou_sum / n_obj
    );
    for (bi, name) in [(0, "<1% area"), (1, "1-2% area"), (2, ">2% area")] {
        let cnt = bucket_sm[bi].2.max(1);
        println!(
            "    {name:10} (n={}): small={}/{cnt} ({:.4})  sharp={}/{cnt} ({:.4})",
            bucket_sm[bi].2,
            bucket_sm[bi].0,
            bucket_sm[bi].1 / cnt as f64,
            bucket_sh[bi].0,
            bucket_sh[bi].1 / cnt as f64,
        );
    }
    println!(
        "  Median turn ms:    text small={:.0}ms sharp={:.0}ms | obj small={:.0}ms sharp={:.0}ms",
        med(&mut t_sm_ms),
        med(&mut t_sh_ms),
        med(&mut o_sm_ms),
        med(&mut o_sh_ms)
    );
    let pass = (text_net >= 3 && obj_net >= 0) || (obj_net >= 3 && text_net >= 0);
    println!("SHIP_BAR (real 28 cases): {}", if pass { "PASS" } else { "FAIL" });
    Ok(())
}

/// Minimal 5x7 uppercase bitmap font for deterministic zero-asset synthetic charts.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b11100],
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        _ => [0; 7],
    }
}

fn draw_text_5x7(
    rgb: &mut [u8],
    size: (usize, usize),
    origin: (usize, usize),
    scale: usize,
    text: &str,
    color: [u8; 3],
) {
    let (w, h) = size;
    let (mut cx, y0) = origin;
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = y0 + ry * scale + sy;
                            if px < w && py < h {
                                let o = (py * w + px) * 3;
                                rgb[o..o + 3].copy_from_slice(&color);
                            }
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

fn cmd_synthetic(model_path: &Path, budget: usize) -> Result<(), String> {
    println!("=== SYNTHETIC CHARTS (diagnostic only, separate from real-photo ship bar) ===");
    println!("model: {} (budget={budget})", model_path.display());
    let mut harness = EvalHarness::open(model_path, budget)?;

    // 6 graded small-text charts at 1440x1920 (bitmap heights 14, 21, 28, 35 px -> scale 2, 3, 4, 5
    // plus 2x/3x denser codes) vs clean area-shrunk 480x640.
    let text_charts: &[(&str, usize, &str)] = &[
        ("synth_t1_14px", 2, "K7M4P9"),
        ("synth_t2_14px", 2, "R3W8N2"),
        ("synth_t3_21px", 3, "B5T6H4"),
        ("synth_t4_21px", 3, "F9C2V7"),
        ("synth_t5_28px", 4, "D8S3X5"),
        ("synth_t6_35px", 5, "A4G6M9"),
    ];
    let (mut sm_ok, mut sh_ok) = (0usize, 0usize);
    for &(id, scale, code) in text_charts {
        let (w, h) = (1440usize, 1920usize);
        let mut rgb = vec![235u8; w * h * 3];
        // Subtle card frame in center so it looks like a label
        let cx0 = 420;
        let cy0 = 840;
        for y in cy0..cy0 + 240 {
            for x in cx0..cx0 + 600 {
                let border = x < cx0 + 4 || x >= cx0 + 596 || y < cy0 + 4 || y >= cy0 + 236;
                let o = (y * w + x) * 3;
                rgb[o..o + 3].copy_from_slice(if border { &[60, 60, 60] } else { &[252, 252, 252] });
            }
        }
        draw_text_5x7(&mut rgb, (w, h), (cx0 + 110, cy0 + 95), scale, code, [15, 15, 15]);
        let sm_rgb = area_shrink_rgb(&rgb, w, h, 480, 640);
        let sh_img = Image::from_rgb(&rgb, w, h)?;
        let sm_img = Image::from_rgb(&sm_rgb, 480, 640)?;
        let q = "Read the six-character code printed inside the white box. Answer with just the code.";
        let (sm_ans, _) = harness.run_text(q, sm_img)?;
        let (sh_ans, _) = harness.run_text(q, sh_img)?;
        let case = json!({"score_kind": "code_and_word_exact", "expected_code": code, "accept_all_of": [], "forbid_any_of": []});
        let sp = score_text_case(&sm_ans, &case);
        let hp = score_text_case(&sh_ans, &case);
        if sp {
            sm_ok += 1;
        }
        if hp {
            sh_ok += 1;
        }
        println!(
            "  {id:16} h={}px@1920 ({:.1}@912) | GT={code} | small({sp})={sm_ans:?} | sharp({hp})={sh_ans:?}",
            scale * 7,
            (scale * 7) as f64 * 912.0 / 1920.0
        );
    }
    println!("  SYNTHETIC TEXT: small={sm_ok}/6  sharp={sh_ok}/6");
    Ok(())
}

/// Shift/scale an RGB image for synthetic camera-motion tracking parity checks.
fn warp_shift_scale(rgb: &[u8], w: usize, h: usize, dx: f64, dy: f64, scale: f64) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    let cx = w as f64 * 0.5;
    let cy = h as f64 * 0.5;
    for y in 0..h {
        for x in 0..w {
            let sx = ((x as f64 - dx - cx) / scale + cx).clamp(0.0, (w - 1) as f64);
            let sy = ((y as f64 - dy - cy) / scale + cy).clamp(0.0, (h - 1) as f64);
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let fx = sx - x0 as f64;
            let fy = sy - y0 as f64;
            let dst = (y * w + x) * 3;
            for c in 0..3 {
                let v00 = f64::from(rgb[(y0 * w + x0) * 3 + c]);
                let v10 = f64::from(rgb[(y0 * w + x1) * 3 + c]);
                let v01 = f64::from(rgb[(y1 * w + x0) * 3 + c]);
                let v11 = f64::from(rgb[(y1 * w + x1) * 3 + c]);
                let top = v00 * (1.0 - fx) + v10 * fx;
                let bot = v01 * (1.0 - fx) + v11 * fx;
                out[dst + c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn cmd_track_parity(manifest_path: &Path, images_dir: Option<&Path>, tracker_path: &Path) -> Result<(), String> {
    let mraw = std::fs::read(manifest_path).map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    let mhash = sha256_hex(&mraw);
    let manifest: Value = serde_json::from_slice(&mraw).map_err(|e| e.to_string())?;
    let base_dir = images_dir.unwrap_or_else(|| manifest_path.parent().unwrap_or_else(|| Path::new(".")));
    let real_objects = manifest["real_objects"].as_array().ok_or("missing real_objects")?;

    println!("=== CROSS-RESOLUTION TRACKING PARITY (14 real scenes) ===");
    println!("manifest: {} (sha256={mhash})", manifest_path.display());

    // Pre-verify and decode all 14 object image pairs before loading LiftFeat so a stale
    // --images-dir fails immediately before tracking.
    let mut verified_pairs = Vec::with_capacity(real_objects.len());
    for c in real_objects {
        let small = verify_and_decode_png(
            base_dir,
            c["small_path"].as_str().unwrap(),
            c["small_sha256"].as_str().unwrap(),
        )?;
        let sharp = verify_and_decode_png(
            base_dir,
            c["sharp_path"].as_str().unwrap(),
            c["sharp_sha256"].as_str().unwrap(),
        )?;
        verified_pairs.push((small, sharp));
    }
    println!("verified {} object image pairs.", verified_pairs.len());

    let mut tracker = ImageTracker::load(tracker_path, true)?;
    println!("Comparing reference(480x640) vs reference(area_shrink(1440x1920 -> 480x640)) on 480x640 live frames.");

    let mut max_ident_drift_sm = 0.0f64;
    let mut max_ident_drift_sh = 0.0f64;
    let (mut iou_sm_sum, mut iou_sh_sum) = (0.0f64, 0.0f64);
    let (mut own_sm, mut own_sh) = (0usize, 0usize);
    let (mut inl_sm_sum, mut inl_sh_sum) = (0usize, 0usize);
    let mut n_xform = 0usize;
    let mut shrink_ms_list = Vec::new();

    // Test motions in 480x640 coordinates: (dx_px, dy_px, scale)
    let motions = [(24.0, 16.0, 1.0), (-20.0, 14.0, 1.0), (10.0, -12.0, 0.94)];

    for (c, ((sm_rgb, sm_w, sm_h), (sh_rgb, sh_w, sh_h))) in real_objects.iter().zip(verified_pairs) {
        let id = c["id"].as_str().unwrap();
        let b_arr = c["box"].as_array().unwrap();
        let gt = Rect {
            x0: b_arr[0].as_f64().unwrap(),
            y0: b_arr[1].as_f64().unwrap(),
            x1: b_arr[2].as_f64().unwrap(),
            y1: b_arr[3].as_f64().unwrap(),
        };
        let t0 = Instant::now();
        let sh_shrunk = area_shrink_rgb(&sh_rgb, sh_w, sh_h, 480, 640);
        shrink_ms_list.push(t0.elapsed().as_secs_f64() * 1e3);

        // Build live frames once for this scene.
        let mut live_frames: Vec<(Vec<u8>, [f64; 4])> = Vec::new();
        for &(dx, dy, sc) in &motions {
            let warped = warp_shift_scale(&sm_rgb, sm_w, sm_h, dx, dy, sc);
            let tx = |x: f64| ((x - 0.5) * sc + 0.5 + dx / sm_w as f64).clamp(0.0, 1.0);
            let ty = |y: f64| ((y - 0.5) * sc + 0.5 + dy / sm_h as f64).clamp(0.0, 1.0);
            live_frames.push((warped, [tx(gt.x0), ty(gt.y0), tx(gt.x1), ty(gt.y1)]));
        }

        let eval_ref = |tracker: &mut ImageTracker,
                        ref_rgb: &[u8],
                        rw: usize,
                        rh: usize|
         -> Result<(f64, f64, usize, usize), String> {
            tracker.reference(ref_rgb, rw, rh)?;
            let ident = tracker.follow(&sm_rgb, sm_w, sm_h, &[gt])?;
            let drift = match &ident.boxes[0] {
                Some(f) => [
                    (f.rect.x0 - gt.x0).abs(),
                    (f.rect.y0 - gt.y0).abs(),
                    (f.rect.x1 - gt.x1).abs(),
                    (f.rect.y1 - gt.y1).abs(),
                ]
                .into_iter()
                .fold(0.0, f64::max),
                None => 1.0,
            };
            let mut iou_s = 0.0;
            let mut own_c = 0;
            let mut inl_s = 0;
            for (fr, expected) in &live_frames {
                let out = tracker.follow(fr, sm_w, sm_h, &[gt])?;
                if let Some(f) = &out.boxes[0] {
                    iou_s += box_iou([f.rect.x0, f.rect.y0, f.rect.x1, f.rect.y1], *expected);
                    if f.by == By::Own {
                        own_c += 1;
                    }
                    inl_s += f.agreed;
                }
            }
            tracker.stop();
            Ok((drift, iou_s, own_c, inl_s))
        };

        let (d_sm, i_sm, o_sm, a_sm) = eval_ref(&mut tracker, &sm_rgb, sm_w, sm_h)?;
        let (d_sh, i_sh, o_sh, a_sh) = eval_ref(&mut tracker, &sh_shrunk, 480, 640)?;
        max_ident_drift_sm = max_ident_drift_sm.max(d_sm);
        max_ident_drift_sh = max_ident_drift_sh.max(d_sh);
        iou_sm_sum += i_sm;
        iou_sh_sum += i_sh;
        own_sm += o_sm;
        own_sh += o_sh;
        inl_sm_sum += a_sm;
        inl_sh_sum += a_sh;
        n_xform += live_frames.len();
        println!(
            "  {id:24} ident_drift sm={d_sm:.4} sh={d_sh:.4} | xform meanIoU sm={:.3} sh={:.3} | own sm={o_sm}/3 sh={o_sh}/3",
            i_sm / 3.0,
            i_sh / 3.0
        );
    }
    shrink_ms_list.sort_by(|a, b| a.total_cmp(b));
    let med_shrink = shrink_ms_list[shrink_ms_list.len() / 2];
    println!(
        "\nTRACK PARITY SUMMARY ({n_xform} shifted/scaled frames across {} scenes):",
        real_objects.len()
    );
    println!(
        "  max identical-frame corner drift: small_ref={max_ident_drift_sm:.5}  area_shrunk_sharp_ref={max_ident_drift_sh:.5} (limit <= 0.01)"
    );
    println!(
        "  transformed meanIoU:              small_ref={:.4}  area_shrunk_sharp_ref={:.4}",
        iou_sm_sum / n_xform as f64,
        iou_sh_sum / n_xform as f64
    );
    println!(
        "  By::Own / mean agreed inliers:    small_ref={own_sm}/{n_xform} ({:.1})  area_shrunk_sharp_ref={own_sh}/{n_xform} ({:.1})",
        inl_sm_sum as f64 / n_xform as f64,
        inl_sh_sum as f64 / n_xform as f64
    );
    println!("  area_shrink(1440x1920->480x640):  median={med_shrink:.2} ms (Mac CPU)");
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err("pass --eval, --synthetic, or --track-parity".into());
    }
    let find_opt = |flag: &str| -> Option<PathBuf> {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .map(PathBuf::from)
    };
    let budget: usize = args
        .iter()
        .position(|a| a == "--budget")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(280);

    let images_dir = find_opt("--images-dir");
    match args[0].as_str() {
        "--eval" => {
            let manifest = Path::new(args.get(1).ok_or("missing manifest path")?);
            let model = find_opt("--model").ok_or("missing --model")?;
            let out = find_opt("--out");
            cmd_eval(manifest, images_dir.as_deref(), &model, budget, out.as_deref())
        }
        "--synthetic" => {
            let model = find_opt("--model").ok_or("missing --model")?;
            cmd_synthetic(&model, budget)
        }
        "--track-parity" => {
            let manifest = Path::new(args.get(1).ok_or("missing manifest path")?);
            let tracker = find_opt("--tracker").ok_or("missing --tracker")?;
            cmd_track_parity(manifest, images_dir.as_deref(), &tracker)
        }
        other => Err(format!("unknown mode: {other}")),
    }
}
