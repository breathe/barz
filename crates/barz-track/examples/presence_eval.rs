//! Offline evaluation harness for replacing `By::Whole` in `barz-track::liftfeat::ImageTracker`
//! with full-frame mean-centered LiftFeat dense template matching (`barz_track::dense`),
//! keeping `By::Own` bit-identical to `Tracker::follow` (`0.80 / 6 px / 6`).
//!
//! Subcommands:
//!   --split-sav <sav_val.txt>
//!       Prints the deterministic SHA-256 video-level split (`barz-sav-val-split-v1`): 77 A / 78 B.
//!   --prepare-sav <sav_val_dir> <out_dir> [--holdout A|B] [--allow-holdout-b]
//!       Converts selected SA-V videos into the manifest + PNG layout for `--extract`.
//!       Refuses `--holdout B` without `--allow-holdout-b`.
//!   --test-sav-loader
//!       Zero-model CPU self-test of the SA-V split and loader on a synthetic directory.
//!   --extract <liftfeat.tflite> <split_dir> <out_cache.bin>
//!       Runs LiftFeat once per frame on GPU and caches keypoints, descriptors, `60x80x64`
//!       unit descriptor grids, and `120x160x3` RGB thumbnails.
//!   --extract-static <liftfeat.tflite> <sharper-photo-manifest.json> <images_dir> <out_cache.bin>
//!       Extracts the 14 CC0 static scenes (ref + 3 camera motions + 3 foreign + 3 surround).
//!   --eval-b <cache.bin> [--static-cache <static.bin>] [--testdata <dir>]
//!            [--photo-stress <model.tflite> <manifest.json> <images_dir>]
//!       Frozen Holdout B evaluation (takes no tuning flags): calls `barz_track::dense` and
//!       `Tracker::follow_own_and_whole` directly, prints baseline vs. candidate metrics,
//!       video-level 95% bootstrap CIs, un-gated reports (short occlusion return, moving
//!       stratum, CC0 photometric stress), and PASS / FAIL / NOT MEASURED for all 8 marks.
//!   --moving-oracle <cache.bin>
//!       Computes the unconstrained (no-gate) frozen-template moving-object oracle ceiling
//!       recorded in `docs/decisions.md`.

#[cfg(not(feature = "litert"))]
fn main() {
    eprintln!("presence_eval requires --features litert");
    std::process::exit(1);
}

#[cfg(feature = "litert")]
fn main() -> Result<(), String> {
    eval::run()
}

#[cfg(feature = "litert")]
mod eval {
    use barz_track::dense::{
        DENSE_MIN_MARGIN, DENSE_MIN_PEAK, DENSE_MIN_PSR, DenseHit, DenseTemplate, center_desc_grid,
        pack_unit_desc_grid, prepare_centered_grid,
    };
    use barz_track::liftfeat::{Lie, LiftFeat, NET_CHANNELS, NET_HEIGHT, NET_WIDTH, net_input};
    use barz_track::{By, CELL, Features, Followed, Point, Rect, Settings, Similarity, Tracker};
    use serde_json::Value;
    use std::fs::File;
    use std::io::{BufReader, BufWriter, Read, Write};
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    const CACHE_MAGIC: &[u8; 4] = b"BTP2";
    const GRID_H: usize = NET_HEIGHT / CELL; // 60
    const GRID_W: usize = NET_WIDTH / CELL; // 80
    const RGB_H: usize = NET_HEIGHT / 4; // 120
    const RGB_W: usize = NET_WIDTH / 4; // 160
    const STATIC_MAX_DISP_PX: f64 = 12.0;

    // Minimum stratum sizes (under-populated strata report NOT MEASURED).
    const MIN_STATIC_CLIPS: usize = 8;
    const MIN_ABSENT_CLIPS: usize = 10;
    const MIN_ABSENT_FRAMES: usize = 200;
    const MIN_XSCENE_CLIPS: usize = 15;
    const MIN_XSCENE_PAIRS: usize = 100;

    // Short occlusion parameters (`delay = 0` is the reappearance frame; `< 5` is `0..=4`).
    const SHORT_OCC_MAX_FRAMES: usize = 24;
    const OCC_WINDOW_FRAMES: usize = 5;

    // SA-V deterministic split constants (`barz-sav-val-split-v1`).
    const SAV_SPLIT_TAG: &str = "barz-sav-val-split-v1";
    const SAV_VAL_EXPECTED_VIDEOS: usize = 155;
    const SAV_VAL_HOLDOUT_A_COUNT: usize = 77;
    const SAV_MIN_MASK_AREA_PX: usize = 16;
    const SAV_MIN_MASK_SIDE_PX: usize = 4;

    // Pre-registered Holdout B pass marks (fixed before opening Holdout B).
    const MARK_B_MAX_ABS_RATE: f64 = 0.12;
    const MARK_B_MAX_XSCENE_RATE: f64 = 0.01;
    const MARK_B_MIN_CORRECT_RATIO: f64 = 0.80;
    const MARK_B_MAX_WRONG_PER_MIN_RATIO: f64 = 0.30;
    const MARK_B_MIN_STATIC_RATIO: f64 = 0.80;
    const MARK_B_CC0_MIN_WGOOD: usize = 7;
    const MARK_B_TESTDATA_MAX_OWN_ERR_PX: f64 = 1.0;
    const MARK_B_TESTDATA_MAX_DENSE_ERR_PX: f64 = 2.0;
    const MARK_B_MAX_CPU_P95_MS: f64 = 1.5;

    // ---------- Minimal SHA-256 for deterministic SA-V video split ----------

    fn sha256(msg: &[u8]) -> [u8; 32] {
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
        let bit_len = (msg.len() as u64).wrapping_mul(8);
        let mut padded = Vec::with_capacity((msg.len() + 9).div_ceil(64) * 64);
        padded.extend_from_slice(msg);
        padded.push(0x80);
        while padded.len() % 64 != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in padded.as_chunks::<64>().0 {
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
            for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
                *slot = slot.wrapping_add(delta);
            }
        }
        let mut out = [0u8; 32];
        for (i, word) in h.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SavHoldout {
        A,
        B,
    }

    fn split_sav_ids_inner(mut ids: Vec<String>, a_count: usize) -> (Vec<String>, Vec<String>) {
        ids.sort();
        ids.dedup();
        let mut keyed: Vec<([u8; 32], String)> = ids
            .into_iter()
            .map(|id| {
                let mut buf = Vec::with_capacity(SAV_SPLIT_TAG.len() + 1 + id.len());
                buf.extend_from_slice(SAV_SPLIT_TAG.as_bytes());
                buf.push(b':');
                buf.extend_from_slice(id.as_bytes());
                (sha256(&buf), id)
            })
            .collect();
        keyed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let split_at = a_count.min(keyed.len());
        let a = keyed[..split_at].iter().map(|(_, id)| id.clone()).collect();
        let b = keyed[split_at..].iter().map(|(_, id)| id.clone()).collect();
        (a, b)
    }

    fn read_and_split_sav_ids(
        sav_val_txt: &Path,
        expected_total: Option<usize>,
        a_count: usize,
    ) -> Result<(Vec<String>, Vec<String>), String> {
        let raw = std::fs::read_to_string(sav_val_txt).map_err(|e| format!("{}: {e}", sav_val_txt.display()))?;
        let mut ids: Vec<String> = raw
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(str::to_owned)
            .collect();
        ids.sort();
        ids.dedup();
        if ids.is_empty() {
            return Err(format!("{} contains no video ids", sav_val_txt.display()));
        }
        if let Some(exp) = expected_total
            && ids.len() != exp
        {
            return Err(format!(
                "{} has {} unique video ids (expected {exp} for SA-V val)",
                sav_val_txt.display(),
                ids.len()
            ));
        }
        Ok(split_sav_ids_inner(ids, a_count))
    }

    fn cmd_split_sav(sav_val_txt: &Path) -> Result<(), String> {
        let (a, b) = read_and_split_sav_ids(sav_val_txt, Some(SAV_VAL_EXPECTED_VIDEOS), SAV_VAL_HOLDOUT_A_COUNT)?;
        println!(
            "SA-V deterministic split ({SAV_SPLIT_TAG}): total={} -> Holdout A={} Holdout B={}",
            a.len() + b.len(),
            a.len(),
            b.len()
        );
        for id in &a {
            println!("  A {id}");
        }
        for id in &b {
            println!("  B {id}");
        }
        Ok(())
    }

    // ---------- Pure-Rust SA-V loader & self-test ----------

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum MaskRead {
        Present([f64; 4]),
        Empty,
        Tiny,
    }

    fn decode_sav_mask_box(path: &Path, expected_w: usize, expected_h: usize) -> Result<MaskRead, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut decoder = png::Decoder::new(BufReader::new(file));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info().map_err(|e| format!("{}: {e}", path.display()))?;
        let mut buf = vec![0u8; reader.output_buffer_size().ok_or("png buffer size")?];
        let info = reader
            .next_frame(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let (w, h) = (info.width as usize, info.height as usize);
        if (w, h) != (expected_w, expected_h) {
            return Err(format!(
                "{}: mask size {w}x{h} != frame size {expected_w}x{expected_h}",
                path.display()
            ));
        }
        let bytes = &buf[..info.buffer_size()];
        let channels = match info.color_type {
            png::ColorType::Grayscale => 1,
            png::ColorType::GrayscaleAlpha => 2,
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            other => return Err(format!("{}: unsupported mask color type {other:?}", path.display())),
        };
        let (mut min_x, mut min_y) = (usize::MAX, usize::MAX);
        let (mut max_x, mut max_y) = (0usize, 0usize);
        let mut area = 0usize;
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * channels;
                let fg = match channels {
                    1 | 2 => bytes[off] > 0,
                    3 | 4 => bytes[off] > 0 || bytes[off + 1] > 0 || bytes[off + 2] > 0,
                    _ => unreachable!(),
                };
                if fg {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                    area += 1;
                }
            }
        }
        if area == 0 {
            return Ok(MaskRead::Empty);
        }
        let bw = max_x - min_x + 1;
        let bh = max_y - min_y + 1;
        if area < SAV_MIN_MASK_AREA_PX || bw < SAV_MIN_MASK_SIDE_PX || bh < SAV_MIN_MASK_SIDE_PX {
            return Ok(MaskRead::Tiny);
        }
        let wm = (w - 1).max(1) as f64;
        let hm = (h - 1).max(1) as f64;
        Ok(MaskRead::Present([
            min_x as f64 / wm,
            min_y as f64 / hm,
            max_x as f64 / wm,
            max_y as f64 / hm,
        ]))
    }

    fn convert_jpg_to_png(src_jpg: &Path, dst_png: &Path) -> Result<(), String> {
        if let Some(parent) = dst_png.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let out = std::process::Command::new("/usr/bin/sips")
            .arg("-s")
            .arg("format")
            .arg("png")
            .arg(src_jpg)
            .arg("--out")
            .arg(dst_png)
            .output()
            .map_err(|e| format!("failed to run /usr/bin/sips on {}: {e}", src_jpg.display()))?;
        if !out.status.success() {
            return Err(format!(
                "sips failed on {}: {}",
                src_jpg.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(())
    }

    #[derive(Default, Debug)]
    struct SavPrepareStats {
        videos_selected: usize,
        videos_kept: usize,
        videos_landscape: usize,
        videos_portrait: usize,
        videos_skipped_empty: usize,
        objects_kept: usize,
        skipped_late_objects: usize,
        skipped_tiny_ref_objects: usize,
        frames_converted: usize,
        present_later_masks: usize,
        absent_later_masks: usize,
        missing_later_masks: usize,
        tiny_later_masks: usize,
    }

    fn prepare_sav_inner(
        sav_root: &Path,
        out_dir: &Path,
        holdout: SavHoldout,
        allow_holdout_b: bool,
        expected_total: Option<usize>,
        a_count: usize,
    ) -> Result<SavPrepareStats, String> {
        if holdout == SavHoldout::B && !allow_holdout_b {
            return Err("Holdout B is sealed; pass --allow-holdout-b only after Holdout B freeze is approved".into());
        }
        let sav_txt = sav_root.join("sav_val.txt");
        let jpeg_root = sav_root.join("JPEGImages_24fps");
        let ann_root = sav_root.join("Annotations_6fps");
        if !jpeg_root.is_dir() || !ann_root.is_dir() {
            return Err(format!(
                "{} must contain JPEGImages_24fps/ and Annotations_6fps/",
                sav_root.display()
            ));
        }
        let (a_ids, b_ids) = read_and_split_sav_ids(&sav_txt, expected_total, a_count)?;
        let selected = match holdout {
            SavHoldout::A => a_ids,
            SavHoldout::B => b_ids,
        };
        std::fs::create_dir_all(out_dir.join("frames")).map_err(|e| format!("{}: {e}", out_dir.display()))?;

        let mut stats = SavPrepareStats {
            videos_selected: selected.len(),
            ..Default::default()
        };
        let mut manifest_clips: Vec<Value> = Vec::new();

        for vid in &selected {
            let vid_jpeg = jpeg_root.join(vid);
            let vid_ann = ann_root.join(vid);
            if !vid_jpeg.is_dir() || !vid_ann.is_dir() {
                return Err(format!(
                    "selected video {vid} missing JPEGImages_24fps/{vid} or Annotations_6fps/{vid}"
                ));
            }
            let mut obj_dirs: Vec<(String, PathBuf)> = std::fs::read_dir(&vid_ann)
                .map_err(|e| format!("{}: {e}", vid_ann.display()))?
                .filter_map(|e| e.ok())
                .filter(|e| e.path().is_dir())
                .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
                .collect();
            obj_dirs.sort_by(|a, b| a.0.cmp(&b.0));

            let mut stems_set = std::collections::BTreeSet::new();
            for (_, odir) in &obj_dirs {
                for entry in std::fs::read_dir(odir).map_err(|e| format!("{}: {e}", odir.display()))? {
                    let entry = entry.map_err(|e| e.to_string())?;
                    let p = entry.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("png")
                        && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                    {
                        stems_set.insert(stem.to_owned());
                    }
                }
            }
            let stems: Vec<String> = stems_set.into_iter().collect();
            if stems.len() < 2 {
                stats.videos_skipped_empty += 1;
                continue;
            }
            let mut rel_frames: Vec<String> = Vec::with_capacity(stems.len());
            let mut frame_dims: Option<(usize, usize)> = None;
            for stem in &stems {
                let src_jpg = vid_jpeg.join(format!("{stem}.jpg"));
                if !src_jpg.is_file() {
                    return Err(format!("missing JPEG frame {} for {vid}", src_jpg.display()));
                }
                let rel = format!("frames/{vid}/{stem}.png");
                let dst_png = out_dir.join(&rel);
                convert_jpg_to_png(&src_jpg, &dst_png)?;
                let (_, fw, fh) = decode_rgb_png(&dst_png)?;
                match frame_dims {
                    None => frame_dims = Some((fw, fh)),
                    Some(prev) if prev != (fw, fh) => {
                        return Err(format!(
                            "{vid}/{stem}: frame size {fw}x{fh} != first frame {}x{}",
                            prev.0, prev.1
                        ));
                    }
                    _ => {}
                }
                stats.frames_converted += 1;
                rel_frames.push(rel);
            }
            let (fw, fh) = frame_dims.unwrap();

            let mut objects_json: Vec<Value> = Vec::new();
            let first_stem = &stems[0];
            for (oid, odir) in &obj_dirs {
                let p0 = odir.join(format!("{first_stem}.png"));
                if !p0.is_file() {
                    stats.skipped_late_objects += 1;
                    continue;
                }
                let ref_box = match decode_sav_mask_box(&p0, fw, fh)? {
                    MaskRead::Present(b) => b,
                    MaskRead::Empty => {
                        stats.skipped_late_objects += 1;
                        continue;
                    }
                    MaskRead::Tiny => {
                        stats.skipped_tiny_ref_objects += 1;
                        continue;
                    }
                };
                let mut boxes_json: Vec<Value> = Vec::with_capacity(stems.len());
                boxes_json.push(serde_json::json!(ref_box));
                for stem in stems.iter().skip(1) {
                    let pm = odir.join(format!("{stem}.png"));
                    if !pm.is_file() {
                        stats.missing_later_masks += 1;
                        boxes_json.push(serde_json::json!("unannotated"));
                    } else {
                        match decode_sav_mask_box(&pm, fw, fh)? {
                            MaskRead::Present(b) => {
                                stats.present_later_masks += 1;
                                boxes_json.push(serde_json::json!(b));
                            }
                            MaskRead::Empty => {
                                stats.absent_later_masks += 1;
                                boxes_json.push(Value::Null);
                            }
                            MaskRead::Tiny => {
                                stats.tiny_later_masks += 1;
                                boxes_json.push(serde_json::json!("unannotated"));
                            }
                        }
                    }
                }
                stats.objects_kept += 1;
                objects_json.push(serde_json::json!({ "id": oid, "boxes": boxes_json }));
            }
            if objects_json.is_empty() {
                stats.videos_skipped_empty += 1;
                continue;
            }
            stats.videos_kept += 1;
            if fh > fw {
                stats.videos_portrait += 1;
            } else {
                stats.videos_landscape += 1;
            }
            manifest_clips.push(serde_json::json!({
                "name": vid,
                "width": fw,
                "height": fh,
                "frames": rel_frames,
                "objects": objects_json,
            }));
        }

        let holdout_name = match holdout {
            SavHoldout::A => "A",
            SavHoldout::B => "B",
        };
        let manifest = serde_json::json!({
            "source": "SA-V val",
            "split_tag": SAV_SPLIT_TAG,
            "holdout": holdout_name,
            "clips": manifest_clips,
        });
        let manifest_path = out_dir.join("manifest.json");
        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
        Ok(stats)
    }

    fn cmd_prepare_sav(
        sav_root: &Path,
        out_dir: &Path,
        holdout: SavHoldout,
        allow_holdout_b: bool,
    ) -> Result<(), String> {
        let s = prepare_sav_inner(
            sav_root,
            out_dir,
            holdout,
            allow_holdout_b,
            Some(SAV_VAL_EXPECTED_VIDEOS),
            SAV_VAL_HOLDOUT_A_COUNT,
        )?;
        println!(
            "SA-V prepare ({holdout:?}) complete -> {}\n  videos: selected={}, kept={} (landscape={}, portrait={}), skipped_empty={}\n  objects: kept={}, skipped_late={}, skipped_tiny_ref={}\n  frames converted: {} | later masks: present={}, absent(empty)={}, missing(unannotated)={}, tiny(unannotated)={}",
            out_dir.display(),
            s.videos_selected,
            s.videos_kept,
            s.videos_landscape,
            s.videos_portrait,
            s.videos_skipped_empty,
            s.objects_kept,
            s.skipped_late_objects,
            s.skipped_tiny_ref_objects,
            s.frames_converted,
            s.present_later_masks,
            s.absent_later_masks,
            s.missing_later_masks,
            s.tiny_later_masks,
        );
        Ok(())
    }

    fn write_test_png(path: &Path, w: usize, h: usize, color: png::ColorType, data: &[u8]) -> Result<(), String> {
        let f = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut enc = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
        enc.set_color(color);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().map_err(|e| e.to_string())?;
        writer.write_image_data(data).map_err(|e| e.to_string())
    }

    fn write_test_jpg(path: &Path, w: usize, h: usize, rgb: &[u8]) -> Result<(), String> {
        let tmp_png = path.with_extension("tmp.png");
        write_test_png(&tmp_png, w, h, png::ColorType::Rgb, rgb)?;
        let out = std::process::Command::new("/usr/bin/sips")
            .arg("-s")
            .arg("format")
            .arg("jpeg")
            .arg(&tmp_png)
            .arg("--out")
            .arg(path)
            .output()
            .map_err(|e| format!("sips jpeg failed: {e}"))?;
        let _ = std::fs::remove_file(&tmp_png);
        if !out.status.success() {
            return Err(format!("sips jpeg error: {}", String::from_utf8_lossy(&out.stderr)));
        }
        Ok(())
    }

    fn rect_mask_gray(w: usize, h: usize, box_px: Option<(usize, usize, usize, usize)>) -> Vec<u8> {
        let mut buf = vec![0u8; w * h];
        if let Some((x0, y0, x1, y1)) = box_px {
            for y in y0..y1 {
                for x in x0..x1 {
                    buf[y * w + x] = 255;
                }
            }
        }
        buf
    }

    fn cmd_test_sav_loader() -> Result<(), String> {
        let fake_155: Vec<String> = (0..155).map(|i| format!("sav_{i:06}")).collect();
        let (a155, b155) = split_sav_ids_inner(fake_155, SAV_VAL_HOLDOUT_A_COUNT);
        assert_eq!(a155.len(), 77);
        assert_eq!(b155.len(), 78);
        let a_set: std::collections::HashSet<&String> = a155.iter().collect();
        assert!(b155.iter().all(|id| !a_set.contains(id)), "A and B must be disjoint");

        let base = std::env::temp_dir().join(format!("barz-sav-loader-selftest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let sav_dir = base.join("sav_val");
        let out_a = base.join("out_a");
        let out_b = base.join("out_b");
        std::fs::create_dir_all(&sav_dir).map_err(|e| e.to_string())?;

        let vids = ["sav_syn_01", "sav_syn_02", "sav_syn_03", "sav_syn_04"];
        let (exp_a, exp_b) = split_sav_ids_inner(vids.iter().map(|s| (*s).to_owned()).collect(), 2);
        std::fs::write(sav_dir.join("sav_val.txt"), vids.join("\n") + "\n").map_err(|e| e.to_string())?;

        let a0 = &exp_a[0];
        let a0_j = sav_dir.join("JPEGImages_24fps").join(a0);
        let a0_o0 = sav_dir.join("Annotations_6fps").join(a0).join("000");
        let a0_o1 = sav_dir.join("Annotations_6fps").join(a0).join("001");
        let a0_o2 = sav_dir.join("Annotations_6fps").join(a0).join("002");
        for d in [&a0_j, &a0_o0, &a0_o1, &a0_o2] {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        let rgb_land = vec![120u8; 64 * 48 * 3];
        for stem in ["00000", "00004", "00008", "00012", "00016"] {
            write_test_jpg(&a0_j.join(format!("{stem}.jpg")), 64, 48, &rgb_land)?;
        }
        write_test_png(
            &a0_o0.join("00000.png"),
            64,
            48,
            png::ColorType::Grayscale,
            &rect_mask_gray(64, 48, Some((10, 8, 26, 20))),
        )?;
        let mut rgba_empty = vec![0u8; 64 * 48 * 4];
        for px in rgba_empty.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        write_test_png(&a0_o0.join("00004.png"), 64, 48, png::ColorType::Rgba, &rgba_empty)?;
        write_test_png(
            &a0_o0.join("00008.png"),
            64,
            48,
            png::ColorType::Grayscale,
            &rect_mask_gray(64, 48, Some((5, 5, 8, 8))),
        )?;
        write_test_png(
            &a0_o0.join("00016.png"),
            64,
            48,
            png::ColorType::Grayscale,
            &rect_mask_gray(64, 48, Some((12, 10, 28, 22))),
        )?;
        write_test_png(
            &a0_o1.join("00000.png"),
            64,
            48,
            png::ColorType::Grayscale,
            &rect_mask_gray(64, 48, None),
        )?;
        write_test_png(
            &a0_o1.join("00004.png"),
            64,
            48,
            png::ColorType::Grayscale,
            &rect_mask_gray(64, 48, Some((20, 10, 36, 26))),
        )?;
        write_test_png(
            &a0_o1.join("00012.png"),
            64,
            48,
            png::ColorType::Grayscale,
            &rect_mask_gray(64, 48, Some((20, 10, 36, 26))),
        )?;
        write_test_png(
            &a0_o2.join("00000.png"),
            64,
            48,
            png::ColorType::Grayscale,
            &rect_mask_gray(64, 48, Some((2, 2, 5, 5))),
        )?;

        let a1 = &exp_a[1];
        let a1_j = sav_dir.join("JPEGImages_24fps").join(a1);
        let a1_o0 = sav_dir.join("Annotations_6fps").join(a1).join("000");
        for d in [&a1_j, &a1_o0] {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        let rgb_port = vec![90u8; 48 * 64 * 3];
        for stem in ["00000", "00004"] {
            write_test_jpg(&a1_j.join(format!("{stem}.jpg")), 48, 64, &rgb_port)?;
            write_test_png(
                &a1_o0.join(format!("{stem}.png")),
                48,
                64,
                png::ColorType::Grayscale,
                &rect_mask_gray(48, 64, Some((8, 12, 20, 32))),
            )?;
        }
        for bid in &exp_b {
            let bj = sav_dir.join("JPEGImages_24fps").join(bid);
            let bo = sav_dir.join("Annotations_6fps").join(bid).join("000");
            for d in [&bj, &bo] {
                std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
            }
            for stem in ["00000", "00004"] {
                write_test_jpg(&bj.join(format!("{stem}.jpg")), 64, 48, &rgb_land)?;
                write_test_png(
                    &bo.join(format!("{stem}.png")),
                    64,
                    48,
                    png::ColorType::Grayscale,
                    &rect_mask_gray(64, 48, Some((10, 10, 30, 30))),
                )?;
            }
        }

        let refused = prepare_sav_inner(&sav_dir, &out_b, SavHoldout::B, false, Some(4), 2);
        assert!(refused.is_err(), "Holdout B without --allow-holdout-b MUST fail");

        let stats_a = prepare_sav_inner(&sav_dir, &out_a, SavHoldout::A, false, Some(4), 2)?;
        assert_eq!(stats_a.videos_selected, 2);
        assert_eq!(stats_a.videos_kept, 2);
        assert_eq!(stats_a.videos_landscape, 1);
        assert_eq!(stats_a.videos_portrait, 1);
        assert_eq!(stats_a.objects_kept, 2);
        assert_eq!(stats_a.skipped_late_objects, 1);
        assert_eq!(stats_a.skipped_tiny_ref_objects, 1);
        assert_eq!(stats_a.present_later_masks, 2);
        assert_eq!(stats_a.absent_later_masks, 1);
        assert_eq!(stats_a.tiny_later_masks, 1);
        assert_eq!(stats_a.missing_later_masks, 1);

        let stats_b = prepare_sav_inner(&sav_dir, &out_b, SavHoldout::B, true, Some(4), 2)?;
        assert_eq!(stats_b.videos_kept, 2);

        let bad_mask = sav_dir.join("Annotations_6fps").join(a1).join("000").join("00004.png");
        write_test_png(&bad_mask, 32, 32, png::ColorType::Grayscale, &vec![0u8; 32 * 32])?;
        assert!(prepare_sav_inner(&sav_dir, &base.join("out_bad"), SavHoldout::A, false, Some(4), 2).is_err());

        let _ = std::fs::remove_dir_all(&base);
        println!(
            "SA-V loader self-test PASS (155-ID split, Holdout A/B guard, mask->box, RGBA empty, tiny/missing, late skip, portrait orientation, size-mismatch refusal)"
        );
        Ok(())
    }

    // ---------- Cached frame structures & binary I/O (`BTP2`) ----------

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum GtState {
        Present(Rect),
        Absent,
        Unannotated,
    }

    struct CachedFrame {
        features: Features,
        /// Unit-normalized cell-major `[60 * 80 * 64]` LiftFeat descriptor grid.
        desc_grid: Vec<f32>,
        /// `120 x 160 x 3` u8 RGB thumbnail (`4x4` box average of `net_input`).
        rgb_small: Vec<u8>,
    }

    struct CachedClip {
        name: String,
        lie: Lie,
        gt_boxes: Vec<Vec<GtState>>,
        frames: Vec<CachedFrame>,
    }

    struct Generator(u64);

    impl Generator {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) % n as u64) as usize
        }
    }

    fn rect_iou(a: Rect, b: Rect) -> f64 {
        let ix = (a.x1.min(b.x1) - a.x0.max(b.x0)).max(0.0);
        let iy = (a.y1.min(b.y1) - a.y0.max(b.y0)).max(0.0);
        let inter = ix * iy;
        let ua = (a.x1 - a.x0).max(0.0) * (a.y1 - a.y0).max(0.0);
        let ub = (b.x1 - b.x0).max(0.0) * (b.y1 - b.y0).max(0.0);
        let union = ua + ub - inter;
        if union <= 0.0 { 0.0 } else { inter / union }
    }

    fn rect_center(r: Rect) -> Point {
        Point {
            x: 0.5 * (r.x0 + r.x1),
            y: 0.5 * (r.y0 + r.y1),
        }
    }

    fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    fn bootstrap_rate_ci(pairs: &[(usize, usize)], seed: u64) -> (f64, f64) {
        let active: Vec<(usize, usize)> = pairs.iter().copied().filter(|&(_, den)| den > 0).collect();
        if active.is_empty() {
            return (0.0, 0.0);
        }
        let mut rng = Generator(seed);
        let n = active.len();
        let mut draws = Vec::with_capacity(1000);
        for _ in 0..1000 {
            let (mut num, mut den) = (0usize, 0usize);
            for _ in 0..n {
                let (a, b) = active[rng.below(n)];
                num += a;
                den += b;
            }
            draws.push(num as f64 / den.max(1) as f64);
        }
        draws.sort_by(|a, b| a.total_cmp(b));
        (quantile_sorted(&draws, 0.025), quantile_sorted(&draws, 0.975))
    }

    fn downsample_net_rgb(net_chw: &[f32]) -> Vec<u8> {
        let plane = NET_HEIGHT * NET_WIDTH;
        let mut out = vec![0u8; RGB_H * RGB_W * 3];
        for y in 0..RGB_H {
            for x in 0..RGB_W {
                for c in 0..3 {
                    let mut sum = 0.0f32;
                    let base_c = c * plane;
                    for dy in 0..4 {
                        let row = base_c + (y * 4 + dy) * NET_WIDTH + x * 4;
                        for dx in 0..4 {
                            sum += net_chw[row + dx];
                        }
                    }
                    out[(y * RGB_W + x) * 3 + c] = ((sum / 16.0).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        out
    }

    fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
    }
    fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).map_err(|e| e.to_string())?;
        Ok(u32::from_le_bytes(b))
    }
    fn write_f64<W: Write>(w: &mut W, v: f64) -> Result<(), String> {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
    }
    fn read_f64<R: Read>(r: &mut R) -> Result<f64, String> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).map_err(|e| e.to_string())?;
        Ok(f64::from_le_bytes(b))
    }
    fn write_f32_slice<W: Write>(w: &mut W, s: &[f32]) -> Result<(), String> {
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), std::mem::size_of_val(s)) };
        w.write_all(bytes).map_err(|e| e.to_string())
    }
    fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; len];
        let bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), len * std::mem::size_of::<f32>()) };
        r.read_exact(bytes).map_err(|e| e.to_string())?;
        Ok(out)
    }

    fn save_cache(path: &Path, clips: &[CachedClip]) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let mut w = BufWriter::new(File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
        w.write_all(CACHE_MAGIC).map_err(|e| e.to_string())?;
        write_u32(&mut w, clips.len() as u32)?;
        for clip in clips {
            write_u32(&mut w, clip.name.len() as u32)?;
            w.write_all(clip.name.as_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&[u8::from(clip.lie.transposed)])
                .map_err(|e| e.to_string())?;
            write_u32(&mut w, clip.frames.len() as u32)?;
            write_u32(&mut w, clip.gt_boxes.len() as u32)?;
            for obj in &clip.gt_boxes {
                for st in obj {
                    match st {
                        GtState::Present(r) => {
                            w.write_all(&[1]).map_err(|e| e.to_string())?;
                            write_f64(&mut w, r.x0)?;
                            write_f64(&mut w, r.y0)?;
                            write_f64(&mut w, r.x1)?;
                            write_f64(&mut w, r.y1)?;
                        }
                        GtState::Absent => w.write_all(&[0]).map_err(|e| e.to_string())?,
                        GtState::Unannotated => w.write_all(&[2]).map_err(|e| e.to_string())?,
                    }
                }
            }
            for fr in &clip.frames {
                write_u32(&mut w, fr.features.points.len() as u32)?;
                for p in &fr.features.points {
                    write_f64(&mut w, p.x)?;
                    write_f64(&mut w, p.y)?;
                }
                let descs_f32: Vec<f32> = fr.features.descriptors().iter().map(|&v| v as f32).collect();
                write_f32_slice(&mut w, &descs_f32)?;
                write_f32_slice(&mut w, &fr.desc_grid)?;
                w.write_all(&fr.rgb_small).map_err(|e| e.to_string())?;
            }
        }
        w.flush().map_err(|e| e.to_string())
    }

    fn load_cache(path: &Path) -> Result<Vec<CachedClip>, String> {
        let mut r = BufReader::new(File::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != CACHE_MAGIC {
            return Err(format!("{}: unexpected cache magic {magic:?}", path.display()));
        }
        let n_clips = read_u32(&mut r)? as usize;
        let mut clips = Vec::with_capacity(n_clips);
        for _ in 0..n_clips {
            let nlen = read_u32(&mut r)? as usize;
            let mut nbuf = vec![0u8; nlen];
            r.read_exact(&mut nbuf).map_err(|e| e.to_string())?;
            let name = String::from_utf8(nbuf).map_err(|e| e.to_string())?;
            let mut t = [0u8; 1];
            r.read_exact(&mut t).map_err(|e| e.to_string())?;
            let lie = Lie { transposed: t[0] != 0 };
            let n_frames = read_u32(&mut r)? as usize;
            let n_objs = read_u32(&mut r)? as usize;
            let mut gt_boxes = Vec::with_capacity(n_objs);
            for _ in 0..n_objs {
                let mut states = Vec::with_capacity(n_frames);
                for _ in 0..n_frames {
                    let mut tag = [0u8; 1];
                    r.read_exact(&mut tag).map_err(|e| e.to_string())?;
                    let st = match tag[0] {
                        0 => GtState::Absent,
                        1 => GtState::Present(Rect {
                            x0: read_f64(&mut r)?,
                            y0: read_f64(&mut r)?,
                            x1: read_f64(&mut r)?,
                            y1: read_f64(&mut r)?,
                        }),
                        2 => GtState::Unannotated,
                        other => return Err(format!("invalid GtState tag {other}")),
                    };
                    states.push(st);
                }
                gt_boxes.push(states);
            }
            let mut frames = Vec::with_capacity(n_frames);
            for _ in 0..n_frames {
                let nk = read_u32(&mut r)? as usize;
                let mut points = Vec::with_capacity(nk);
                for _ in 0..nk {
                    points.push(Point {
                        x: read_f64(&mut r)?,
                        y: read_f64(&mut r)?,
                    });
                }
                let descs_f32 = read_f32_vec(&mut r, nk * NET_CHANNELS)?;
                let descriptors: Vec<f64> = descs_f32.into_iter().map(f64::from).collect();
                let desc_grid = read_f32_vec(&mut r, GRID_H * GRID_W * NET_CHANNELS)?;
                let mut rgb_small = vec![0u8; RGB_H * RGB_W * 3];
                r.read_exact(&mut rgb_small).map_err(|e| e.to_string())?;
                frames.push(CachedFrame {
                    features: Features::from_points(points, descriptors, NET_CHANNELS),
                    desc_grid,
                    rgb_small,
                });
            }
            clips.push(CachedClip {
                name,
                lie,
                gt_boxes,
                frames,
            });
        }
        Ok(clips)
    }

    // ---------- PNG decoding & GPU feature extraction ----------

    fn decode_rgb_png(path: &Path) -> Result<(Vec<u8>, usize, usize), String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut decoder = png::Decoder::new(BufReader::new(file));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info().map_err(|e| format!("{}: {e}", path.display()))?;
        let mut buf = vec![0u8; reader.output_buffer_size().ok_or("png buffer size")?];
        let info = reader
            .next_frame(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let (w, h) = (info.width as usize, info.height as usize);
        let bytes = &buf[..info.buffer_size()];
        let rgb = match info.color_type {
            png::ColorType::Rgb => bytes.to_vec(),
            png::ColorType::Rgba => {
                let mut out = Vec::with_capacity(w * h * 3);
                for px in bytes.as_chunks::<4>().0 {
                    out.extend_from_slice(&px[..3]);
                }
                out
            }
            png::ColorType::Grayscale => {
                let mut out = Vec::with_capacity(w * h * 3);
                for &v in bytes {
                    out.extend_from_slice(&[v, v, v]);
                }
                out
            }
            other => return Err(format!("{}: unsupported png color type {other:?}", path.display())),
        };
        Ok((rgb, w, h))
    }

    fn norm_box_to_net(b: [f64; 4], lie: Lie) -> Rect {
        let ((xa, ya), (xb, yb)) = (lie.to_net(b[0], b[1]), lie.to_net(b[2], b[3]));
        Rect {
            x0: xa.min(xb),
            y0: ya.min(yb),
            x1: xa.max(xb),
            y1: ya.max(yb),
        }
    }

    fn extract_frame(model: &mut LiftFeat, rgb: &[u8], w: usize, h: usize, lie: Lie) -> Result<CachedFrame, String> {
        let (features, raw_grid, _) = model.features_with_grid(rgb, w, h, lie)?;
        let desc_grid = pack_unit_desc_grid(&raw_grid);
        let net_chw = net_input(rgb, w, h, lie);
        let rgb_small = downsample_net_rgb(&net_chw);
        Ok(CachedFrame {
            features,
            desc_grid,
            rgb_small,
        })
    }

    fn cmd_extract(model_path: &Path, split_dir: &Path, out_path: &Path) -> Result<(), String> {
        let manifest_path = split_dir.join("manifest.json");
        let raw = std::fs::read_to_string(&manifest_path).map_err(|e| format!("{}: {e}", manifest_path.display()))?;
        let manifest: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let clips_val = manifest["clips"].as_array().ok_or("manifest missing clips[]")?;
        let mut model = LiftFeat::load(model_path, true)?;
        let mut clips = Vec::with_capacity(clips_val.len());
        let mut total_frames = 0usize;
        let t0 = Instant::now();

        for c in clips_val {
            let name = c["name"].as_str().ok_or("clip missing name")?.to_string();
            let frame_rels = c["frames"].as_array().ok_or("clip missing frames")?;
            let objs_val = c["objects"].as_array().ok_or("clip missing objects")?;
            if frame_rels.len() < 2 || objs_val.is_empty() {
                continue;
            }
            let first_path = split_dir.join(frame_rels[0].as_str().ok_or("frame path")?);
            let (_, w, h) = decode_rgb_png(&first_path)?;
            let lie = Lie::of(w, h);

            let mut gt_boxes = Vec::with_capacity(objs_val.len());
            for o in objs_val {
                let b_arr = o["boxes"].as_array().ok_or("object missing boxes")?;
                let mut states = Vec::with_capacity(frame_rels.len());
                for b in b_arr {
                    if b.is_null() {
                        states.push(GtState::Absent);
                    } else if b.as_str() == Some("unannotated") {
                        states.push(GtState::Unannotated);
                    } else if let Some(arr) = b.as_array() {
                        let norm = [
                            arr[0].as_f64().ok_or("box[0]")?,
                            arr[1].as_f64().ok_or("box[1]")?,
                            arr[2].as_f64().ok_or("box[2]")?,
                            arr[3].as_f64().ok_or("box[3]")?,
                        ];
                        states.push(GtState::Present(norm_box_to_net(norm, lie)));
                    } else {
                        return Err(format!("{name}: unexpected box entry {b}"));
                    }
                }
                gt_boxes.push(states);
            }

            let mut frames = Vec::with_capacity(frame_rels.len());
            for rel in frame_rels {
                let p = split_dir.join(rel.as_str().ok_or("frame rel")?);
                let (rgb, fw, fh) = decode_rgb_png(&p)?;
                assert_eq!((fw, fh), (w, h), "{name}: frame size changed");
                frames.push(extract_frame(&mut model, &rgb, fw, fh, lie)?);
                total_frames += 1;
            }
            eprintln!(
                "  extracted {name:24} ({} frames, {} objs)",
                frames.len(),
                gt_boxes.len()
            );
            clips.push(CachedClip {
                name,
                lie,
                gt_boxes,
                frames,
            });
        }
        save_cache(out_path, &clips)?;
        eprintln!(
            "wrote {} ({} clips, {total_frames} frames) in {:.1}s",
            out_path.display(),
            clips.len(),
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    fn warp_shift_scale(rgb: &[u8], w: usize, h: usize, dx: f64, dy: f64, scale: f64) -> Vec<u8> {
        let mut out = vec![0u8; w * h * 3];
        let (cx, cy) = (0.5 * (w - 1) as f64, 0.5 * (h - 1) as f64);
        for y in 0..h {
            let sy = ((y as f64 - dy - cy) / scale + cy).clamp(0.0, (h - 1) as f64);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(h - 1);
            let fy = sy - y0 as f64;
            for x in 0..w {
                let sx = ((x as f64 - dx - cx) / scale + cx).clamp(0.0, (w - 1) as f64);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let fx = sx - x0 as f64;
                for c in 0..3 {
                    let at = |xx: usize, yy: usize| rgb[(yy * w + xx) * 3 + c] as f64;
                    let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
                    let bot = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
                    out[(y * w + x) * 3 + c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        out
    }

    fn cmd_extract_static(
        model_path: &Path,
        manifest_path: &Path,
        images_dir: &Path,
        out_path: &Path,
    ) -> Result<(), String> {
        let raw = std::fs::read_to_string(manifest_path).map_err(|e| format!("{}: {e}", manifest_path.display()))?;
        let manifest: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let objs = manifest["real_objects"].as_array().ok_or("missing real_objects")?;
        let mut decoded = Vec::with_capacity(objs.len());
        for c in objs {
            let id = c["id"].as_str().ok_or("id")?.to_string();
            let rel = c["small_path"].as_str().ok_or("small_path")?;
            let b = c["box"].as_array().ok_or("box")?;
            let norm = [
                b[0].as_f64().unwrap(),
                b[1].as_f64().unwrap(),
                b[2].as_f64().unwrap(),
                b[3].as_f64().unwrap(),
            ];
            let (rgb, w, h) = decode_rgb_png(&images_dir.join(rel))?;
            decoded.push((id, norm, rgb, w, h));
        }

        let motions = [(24.0, 16.0, 1.0), (-20.0, 14.0, 1.0), (10.0, -12.0, 0.94)];
        let mut model = LiftFeat::load(model_path, true)?;
        let mut clips = Vec::with_capacity(decoded.len());
        for idx in 0..decoded.len() {
            let (ref id, norm, ref rgb, w, h) = decoded[idx];
            let (_, _, ref donor_rgb, dw, dh) = decoded[(idx + 7) % decoded.len()];
            assert_eq!((dw, dh), (w, h));
            let lie = Lie::of(w, h);
            let mut frames = Vec::with_capacity(10);
            let mut states = Vec::with_capacity(10);
            frames.push(extract_frame(&mut model, rgb, w, h, lie)?);
            states.push(GtState::Present(norm_box_to_net(norm, lie)));

            let mut warped_pairs = Vec::new();
            for &(dx, dy, sc) in &motions {
                let warped = warp_shift_scale(rgb, w, h, dx, dy, sc);
                let tx = |x: f64| ((x - 0.5) * sc + 0.5 + dx / w as f64).clamp(0.0, 1.0);
                let ty = |y: f64| ((y - 0.5) * sc + 0.5 + dy / h as f64).clamp(0.0, 1.0);
                let expected = [tx(norm[0]), ty(norm[1]), tx(norm[2]), ty(norm[3])];
                frames.push(extract_frame(&mut model, &warped, w, h, lie)?);
                states.push(GtState::Present(norm_box_to_net(expected, lie)));
                warped_pairs.push((warped, expected));
            }
            for (warped, expected) in &warped_pairs {
                let mut occl = warped.clone();
                let x0 = (expected[0] * (w - 1) as f64).floor() as usize;
                let y0 = (expected[1] * (h - 1) as f64).floor() as usize;
                let x1 = (expected[2] * (w - 1) as f64).ceil().min((w - 1) as f64) as usize;
                let y1 = (expected[3] * (h - 1) as f64).ceil().min((h - 1) as f64) as usize;
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let off = (y * w + x) * 3;
                        occl[off..off + 3].copy_from_slice(&donor_rgb[off..off + 3]);
                    }
                }
                frames.push(extract_frame(&mut model, &occl, w, h, lie)?);
                states.push(GtState::Absent);
            }
            for (warped, expected) in &warped_pairs {
                let mut rem = warped.clone();
                let x0 = (expected[0] * (w - 1) as f64).floor() as usize;
                let y0 = (expected[1] * (h - 1) as f64).floor() as usize;
                let x1 = (expected[2] * (w - 1) as f64).ceil().min((w - 1) as f64) as usize;
                let y1 = (expected[3] * (h - 1) as f64).ceil().min((h - 1) as f64) as usize;
                let bw = (x1 - x0 + 1).max(1);
                let bh = (y1 - y0 + 1).max(1);
                let (lm, rm, tm, bm) = (x0, w - 1 - x1, y0, h - 1 - y1);
                let (bh_max, bv_max) = (lm.max(rm), tm.max(bm));
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let (sx, sy) = if bh_max >= bv_max && bh_max >= 4 {
                            if rm >= lm {
                                let avail = rm.min(bw);
                                let dx = x - x0;
                                let step = if dx < avail {
                                    dx
                                } else {
                                    (avail - 1).saturating_sub(dx % avail)
                                };
                                ((x1 + 1 + step).min(w - 1), y)
                            } else {
                                let avail = lm.min(bw);
                                let rdx = x1 - x;
                                let step = if rdx < avail {
                                    rdx
                                } else {
                                    (avail - 1).saturating_sub(rdx % avail)
                                };
                                (x0.saturating_sub(1 + step), y)
                            }
                        } else if bv_max >= 4 {
                            if bm >= tm {
                                let avail = bm.min(bh);
                                let dy = y - y0;
                                let step = if dy < avail {
                                    dy
                                } else {
                                    (avail - 1).saturating_sub(dy % avail)
                                };
                                (x, (y1 + 1 + step).min(h - 1))
                            } else {
                                let avail = tm.min(bh);
                                let rdy = y1 - y;
                                let step = if rdy < avail {
                                    rdy
                                } else {
                                    (avail - 1).saturating_sub(rdy % avail)
                                };
                                (x, y0.saturating_sub(1 + step))
                            }
                        } else {
                            (x, y)
                        };
                        let dst = (y * w + x) * 3;
                        let src = (sy * w + sx) * 3;
                        rem[dst..dst + 3].copy_from_slice(&warped[src..src + 3]);
                    }
                }
                frames.push(extract_frame(&mut model, &rem, w, h, lie)?);
                states.push(GtState::Absent);
            }
            clips.push(CachedClip {
                name: id.clone(),
                lie,
                gt_boxes: vec![states],
                frames,
            });
        }
        save_cache(out_path, &clips)?;
        eprintln!("wrote {} ({} scenes)", out_path.display(), clips.len());
        Ok(())
    }

    // ---------- Split evaluation using `barz_track::Tracker` + `barz_track::dense` ----------

    struct EvalRecord {
        clip_idx: usize,
        obj_idx: usize,
        frame_idx: usize,
        gt: GtState,
        baseline: Option<Followed>,
        lib_own: Option<Followed>,
        lib_dense_hit: Option<DenseHit>,
        whole_tcam: Option<Similarity>,
        gt_disp_from_tcam: Option<f64>,
    }

    struct XSceneRecord {
        clip_idx: usize,
        base_any: bool,
        own_any: bool,
        dense_any: bool,
        own_bit_identical: bool,
    }

    struct EvaluatedSplit {
        clips: Vec<CachedClip>,
        records: Vec<EvalRecord>,
        xscene: Vec<XSceneRecord>,
        is_static_clip: Vec<bool>,
        cpu_p50_ms: f64,
        cpu_p95_ms: f64,
        cpu_max_ms: f64,
    }

    fn evaluate_split_with_library(clips: Vec<CachedClip>, with_xscene: bool, bench_cpu: bool) -> EvaluatedSplit {
        let settings = Settings::default();
        let n_clips = clips.len();

        let centered_grids: Vec<Vec<Vec<f32>>> = clips
            .iter()
            .map(|c| c.frames.iter().map(|f| center_desc_grid(&f.desc_grid)).collect())
            .collect();
        let templates: Vec<Vec<DenseTemplate>> = clips
            .iter()
            .enumerate()
            .map(|(ci, c)| {
                c.gt_boxes
                    .iter()
                    .map(|obj| match obj[0] {
                        GtState::Present(r) => DenseTemplate::build(&centered_grids[ci][0], r),
                        _ => panic!("{}: object missing frame-0 GT", c.name),
                    })
                    .collect()
            })
            .collect();
        let trackers: Vec<Tracker> = clips
            .iter()
            .map(|c| Tracker::new(c.frames[0].features.clone(), settings))
            .collect();

        let mut records = Vec::new();
        let mut clip_disps: Vec<Vec<f64>> = vec![Vec::new(); n_clips];
        let mut frame_wholes: Vec<Vec<Option<Similarity>>> = Vec::with_capacity(n_clips);

        for (ci, clip) in clips.iter().enumerate() {
            let ref_boxes: Vec<Rect> = clip
                .gt_boxes
                .iter()
                .map(|obj| match obj[0] {
                    GtState::Present(r) => r,
                    _ => unreachable!(),
                })
                .collect();
            let mut fw = vec![None; clip.frames.len()];
            for fi in 1..clip.frames.len() {
                let live_f = &clip.frames[fi].features;
                let baseline = trackers[ci].follow(live_f, &ref_boxes);
                let (own_boxes, whole) = trackers[ci].follow_own_and_whole(live_f, &ref_boxes);
                fw[fi] = whole;
                for oi in 0..ref_boxes.len() {
                    let gt = clip.gt_boxes[oi][fi];
                    let gt_disp = match (gt, whole) {
                        (GtState::Present(gt_r), Some(sim)) => {
                            let pred_c = sim.apply(rect_center(ref_boxes[oi]));
                            let gt_c = rect_center(gt_r);
                            let d = (pred_c.x - gt_c.x).hypot(pred_c.y - gt_c.y);
                            clip_disps[ci].push(d);
                            Some(d)
                        }
                        _ => None,
                    };
                    let dense_hit = if own_boxes[oi].is_none() {
                        Some(templates[ci][oi].search(&centered_grids[ci][fi], ref_boxes[oi], whole))
                    } else {
                        None
                    };
                    records.push(EvalRecord {
                        clip_idx: ci,
                        obj_idx: oi,
                        frame_idx: fi,
                        gt,
                        baseline: baseline[oi].clone(),
                        lib_own: own_boxes[oi].clone(),
                        lib_dense_hit: dense_hit,
                        whole_tcam: whole,
                        gt_disp_from_tcam: gt_disp,
                    });
                }
            }
            frame_wholes.push(fw);
        }

        let is_static_clip: Vec<bool> = (0..n_clips)
            .map(|ci| {
                if clip_disps[ci].is_empty() {
                    false
                } else {
                    let mut v = clip_disps[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    quantile_sorted(&v, 0.50) <= STATIC_MAX_DISP_PX
                }
            })
            .collect();

        let mut xscene = Vec::new();
        if with_xscene && n_clips >= 2 {
            let mut rng = Generator(0x5A17_C0DE);
            for (ci, clip) in clips.iter().enumerate() {
                let ref_boxes: Vec<Rect> = clip
                    .gt_boxes
                    .iter()
                    .map(|obj| match obj[0] {
                        GtState::Present(r) => r,
                        _ => unreachable!(),
                    })
                    .collect();
                let mut chosen = Vec::new();
                while chosen.len() < 5 {
                    let di = rng.below(n_clips);
                    if di == ci {
                        continue;
                    }
                    let dfi = 1 + rng.below(clips[di].frames.len().saturating_sub(1).max(1));
                    if !chosen.contains(&(di, dfi)) {
                        chosen.push((di, dfi));
                    }
                }
                for (di, dfi) in chosen {
                    let live_f = &clips[di].frames[dfi].features;
                    let base = trackers[ci].follow(live_f, &ref_boxes);
                    let (own_boxes, whole) = trackers[ci].follow_own_and_whole(live_f, &ref_boxes);
                    let mut own_id = true;
                    let mut base_any = false;
                    let mut own_any = false;
                    let mut dense_any = false;
                    for oi in 0..ref_boxes.len() {
                        let base_own = matches!(&base[oi], Some(f) if f.by == By::Own);
                        if base_own && base[oi] != own_boxes[oi] {
                            own_id = false;
                        }
                        if !base_own && own_boxes[oi].is_some() {
                            own_id = false;
                        }
                        if base[oi].is_some() {
                            base_any = true;
                        }
                        if own_boxes[oi].is_some() {
                            own_any = true;
                        } else {
                            let hit = templates[ci][oi].search(&centered_grids[di][dfi], ref_boxes[oi], whole);
                            if hit.passes() {
                                dense_any = true;
                            }
                        }
                    }
                    xscene.push(XSceneRecord {
                        clip_idx: ci,
                        base_any,
                        own_any,
                        dense_any,
                        own_bit_identical: own_id,
                    });
                }
            }
        }

        // Benchmark 3-box per-frame CPU latency (1x center_desc_grid + 3x DenseTemplate::search)
        // over 200 real frames after 20 warmup frames.
        let (mut p50, mut p95, mut pmax) = (0.0, 0.0, 0.0);
        if bench_cpu {
            let mut sample_boxes: Vec<(usize, usize, Rect)> = Vec::new();
            for (ci, clip) in clips.iter().enumerate() {
                for fi in (1..clip.frames.len()).step_by(5) {
                    if let GtState::Present(r) = clip.gt_boxes[0][0] {
                        sample_boxes.push((ci, fi, r));
                    }
                    if sample_boxes.len() >= 200 {
                        break;
                    }
                }
                if sample_boxes.len() >= 200 {
                    break;
                }
            }
            for &(ci, fi, ref_box) in sample_boxes.iter().take(20) {
                let g = center_desc_grid(&clips[ci].frames[fi].desc_grid);
                let h = templates[ci][0].search(&g, ref_box, frame_wholes[ci][fi]);
                std::hint::black_box(h.peak);
            }
            let mut frame_ms = Vec::with_capacity(sample_boxes.len());
            for &(ci, fi, ref_box) in &sample_boxes {
                let t0 = Instant::now();
                let g = center_desc_grid(&clips[ci].frames[fi].desc_grid);
                let mut sink = 0.0f32;
                for _ in 0..3 {
                    sink += templates[ci][0].search(&g, ref_box, frame_wholes[ci][fi]).peak;
                }
                std::hint::black_box(sink);
                frame_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            frame_ms.sort_by(|a, b| a.total_cmp(b));
            p50 = quantile_sorted(&frame_ms, 0.50);
            p95 = quantile_sorted(&frame_ms, 0.95);
            pmax = frame_ms.last().copied().unwrap_or(0.0);
        }

        EvaluatedSplit {
            clips,
            records,
            xscene,
            is_static_clip,
            cpu_p50_ms: p50,
            cpu_p95_ms: p95,
            cpu_max_ms: pmax,
        }
    }

    type OccStep = (usize, GtState, bool, bool);

    fn eval_occlusion(split: &EvaluatedSplit) -> (usize, usize, usize, usize, usize, Vec<f64>, Vec<f64>) {
        let mut by_obj: std::collections::BTreeMap<(usize, usize), Vec<OccStep>> = std::collections::BTreeMap::new();
        for rec in &split.records {
            let base_ok = match (&rec.baseline, rec.gt) {
                (Some(f), GtState::Present(gt_r)) => rect_iou(f.rect, gt_r) >= 0.5,
                _ => false,
            };
            let cand_ok = match (&rec.lib_own, rec.lib_dense_hit, rec.gt) {
                (Some(f), _, GtState::Present(gt_r)) => rect_iou(f.rect, gt_r) >= 0.5,
                (None, Some(h), GtState::Present(gt_r)) if h.passes() => rect_iou(h.rect, gt_r) >= 0.5,
                _ => false,
            };
            by_obj
                .entry((rec.clip_idx, rec.obj_idx))
                .or_default()
                .push((rec.frame_idx, rec.gt, base_ok, cand_ok));
        }
        let mut occ_clips = std::collections::HashSet::new();
        let (mut total, mut base_rec, mut cand_rec, mut paired_lost) = (0usize, 0, 0, 0);
        let (mut base_delays, mut cand_delays) = (Vec::new(), Vec::new());
        for (&(ci, _), seq) in by_obj.iter_mut() {
            seq.sort_by_key(|x| x.0);
            let mut abs_run = 0usize;
            let mut active = false;
            let mut vis = 0usize;
            let (mut b_del, mut c_del): (Option<usize>, Option<usize>) = (None, None);
            let close = |b_del: Option<usize>,
                         c_del: Option<usize>,
                         base_rec: &mut usize,
                         cand_rec: &mut usize,
                         paired_lost: &mut usize,
                         base_delays: &mut Vec<f64>,
                         cand_delays: &mut Vec<f64>| {
                if let Some(d) = b_del {
                    base_delays.push(d as f64);
                }
                if let Some(d) = c_del {
                    cand_delays.push(d as f64);
                }
                let b_w = b_del.is_some_and(|d| d < OCC_WINDOW_FRAMES);
                let c_w = c_del.is_some_and(|d| d < OCC_WINDOW_FRAMES);
                if b_w {
                    *base_rec += 1;
                }
                if c_w {
                    *cand_rec += 1;
                }
                if b_w && !c_w {
                    *paired_lost += 1;
                }
            };
            for &(_, gt, b_ok, c_ok) in seq.iter() {
                match gt {
                    GtState::Unannotated => continue,
                    GtState::Absent => {
                        if active {
                            close(
                                b_del,
                                c_del,
                                &mut base_rec,
                                &mut cand_rec,
                                &mut paired_lost,
                                &mut base_delays,
                                &mut cand_delays,
                            );
                            active = false;
                        }
                        abs_run += 1;
                    }
                    GtState::Present(_) => {
                        if abs_run > 0 {
                            if abs_run <= SHORT_OCC_MAX_FRAMES {
                                occ_clips.insert(ci);
                                total += 1;
                                active = true;
                                vis = 0;
                                b_del = None;
                                c_del = None;
                            }
                            abs_run = 0;
                        }
                        if active {
                            if b_del.is_none() && b_ok {
                                b_del = Some(vis);
                            }
                            if c_del.is_none() && c_ok {
                                c_del = Some(vis);
                            }
                            vis += 1;
                        }
                    }
                }
            }
            if active {
                close(
                    b_del,
                    c_del,
                    &mut base_rec,
                    &mut cand_rec,
                    &mut paired_lost,
                    &mut base_delays,
                    &mut cand_delays,
                );
            }
        }
        base_delays.sort_by(|a, b| a.total_cmp(b));
        cand_delays.sort_by(|a, b| a.total_cmp(b));
        (
            total,
            occ_clips.len(),
            base_rec,
            cand_rec,
            paired_lost,
            base_delays,
            cand_delays,
        )
    }

    struct TestdataBCheck {
        own_ok: bool,
        box0_err: f64,
        box1_err: f64,
        box2_drawn: bool,
        box2_hit: DenseHit,
        box0_dense_center_err: f64,
        box0_dense_hit: DenseHit,
        box1_dense_center_err: f64,
        box1_dense_hit: DenseHit,
    }

    fn check_testdata_b(testdata_dir: &Path) -> Result<TestdataBCheck, String> {
        let settings = Settings::default();
        let mut model = LiftFeat::load(&testdata_dir.join("liftfeat_480x640.tflite"), false)?;
        let read_f32s = |name: &str| -> Result<Vec<f32>, String> {
            let bytes = std::fs::read(testdata_dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
            let (words, _) = bytes.as_chunks::<4>();
            Ok(words.iter().map(|w| f32::from_le_bytes(*w)).collect())
        };
        let to_rgb = |chw: &[f32]| -> Vec<u8> {
            let plane = NET_HEIGHT * NET_WIDTH;
            let mut rgb = vec![0u8; plane * 3];
            for i in 0..plane {
                rgb[i * 3] = (chw[i].clamp(0.0, 1.0) * 255.0).round() as u8;
                rgb[i * 3 + 1] = (chw[plane + i].clamp(0.0, 1.0) * 255.0).round() as u8;
                rgb[i * 3 + 2] = (chw[2 * plane + i].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            rgb
        };
        let ref_rgb = to_rgb(&read_f32s("ref_input.f32")?);
        let live_rgb = to_rgb(&read_f32s("live_input.f32")?);
        let lie = Lie::of(NET_WIDTH, NET_HEIGHT);
        let (ref_f, ref_g_raw, _) = model.features_with_grid(&ref_rgb, NET_WIDTH, NET_HEIGHT, lie)?;
        let (live_f, live_g_raw, _) = model.features_with_grid(&live_rgb, NET_WIDTH, NET_HEIGHT, lie)?;
        let ref_c = prepare_centered_grid(&ref_g_raw);
        let live_c = prepare_centered_grid(&live_g_raw);

        let listed = std::fs::read_to_string(testdata_dir.join("boxes.txt")).map_err(|e| e.to_string())?;
        let rows: Vec<Vec<f64>> = listed
            .lines()
            .map(|l| l.split_whitespace().take(8).map(|w| w.parse().unwrap()).collect())
            .collect();
        if rows.len() < 3 {
            return Err("boxes.txt has fewer than 3 rows".into());
        }
        let given: Vec<Rect> = rows
            .iter()
            .map(|r| Rect {
                x0: r[0],
                y0: r[1],
                x1: r[2],
                y1: r[3],
            })
            .collect();
        let expected: Vec<Rect> = rows
            .iter()
            .map(|r| Rect {
                x0: r[4],
                y0: r[5],
                x1: r[6],
                y1: r[7],
            })
            .collect();

        let tracker = Tracker::new(ref_f, settings);
        let (own_boxes, whole) = tracker.follow_own_and_whole(&live_f, &given);
        let edge_err = |a: Rect, b: Rect| -> f64 {
            (a.x0 - b.x0)
                .abs()
                .max((a.y0 - b.y0).abs())
                .max((a.x1 - b.x1).abs())
                .max((a.y1 - b.y1).abs())
        };
        let (box0_own, box0_err) = match &own_boxes[0] {
            Some(f) if f.by == By::Own => (true, edge_err(f.rect, expected[0])),
            _ => (false, f64::INFINITY),
        };
        let (box1_own, box1_err) = match &own_boxes[1] {
            Some(f) if f.by == By::Own => (true, edge_err(f.rect, expected[1])),
            _ => (false, f64::INFINITY),
        };
        let own_ok = box0_own
            && box1_own
            && box0_err <= MARK_B_TESTDATA_MAX_OWN_ERR_PX
            && box1_err <= MARK_B_TESTDATA_MAX_OWN_ERR_PX;

        let eval_dense = |idx: usize| -> (DenseHit, f64) {
            let tmpl = DenseTemplate::build(&ref_c, given[idx]);
            let hit = tmpl.search(&live_c, given[idx], whole);
            let hc = rect_center(hit.rect);
            let ec = rect_center(expected[idx]);
            (hit, (hc.x - ec.x).hypot(hc.y - ec.y))
        };
        let (box0_dense_hit, box0_dense_center_err) = eval_dense(0);
        let (box1_dense_hit, box1_dense_center_err) = eval_dense(1);
        let (box2_hit, _) = eval_dense(2);
        Ok(TestdataBCheck {
            own_ok,
            box0_err,
            box1_err,
            box2_drawn: box2_hit.passes(),
            box2_hit,
            box0_dense_center_err,
            box0_dense_hit,
            box1_dense_center_err,
            box1_dense_hit,
        })
    }

    fn apply_photo_stress(rgb: &[u8], kind: &str) -> Vec<u8> {
        let mut out = vec![0u8; rgb.len()];
        for i in (0..rgb.len()).step_by(3) {
            let (mut r, mut g, mut b) = (
                rgb[i] as f64 / 255.0,
                rgb[i + 1] as f64 / 255.0,
                rgb[i + 2] as f64 / 255.0,
            );
            match kind {
                "gain_0.60" => {
                    r *= 0.60;
                    g *= 0.60;
                    b *= 0.60;
                }
                "gain_1.60" => {
                    r *= 1.60;
                    g *= 1.60;
                    b *= 1.60;
                }
                "wb_warm" => {
                    r *= 1.18;
                    b *= 0.82;
                }
                "wb_cool" => {
                    r *= 0.82;
                    b *= 1.18;
                }
                "gamma_0.70" => {
                    r = r.powf(0.70);
                    g = g.powf(0.70);
                    b = b.powf(0.70);
                }
                "gamma_1.40" => {
                    r = r.powf(1.40);
                    g = g.powf(1.40);
                    b = b.powf(1.40);
                }
                _ => {}
            }
            out[i] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[i + 1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[i + 2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        out
    }

    fn cmd_eval_b(
        cache: &Path,
        static_cache: Option<&Path>,
        testdata_dir: Option<&Path>,
        photo_stress: Option<(&Path, &Path, &Path)>,
    ) -> Result<(), String> {
        let split = evaluate_split_with_library(load_cache(cache)?, true, true);
        let n_clips = split.clips.len();
        let static_clips = split.is_static_clip.iter().filter(|&&b| b).count();
        let moving_clips = n_clips - static_clips;

        let total_video_frames: usize = split.clips.iter().map(|c| c.frames.len().saturating_sub(1)).sum();
        let video_minutes = (total_video_frames as f64 / 6.0 / 60.0).max(1e-6);

        let mut own_bit_identical = split.xscene.iter().all(|x| x.own_bit_identical);
        let mut base_clip_pres = vec![(0usize, 0usize); n_clips];
        let mut cand_clip_pres = vec![(0usize, 0usize); n_clips];
        let mut cand_clip_abs = vec![(0usize, 0usize); n_clips];
        let mut base_abs_clips = std::collections::HashSet::new();

        let (mut base_own_good, mut base_whole_good, mut base_wrong, mut base_abs_drawn, mut abs_tot) =
            (0usize, 0, 0, 0, 0);
        let (mut cand_dense_good, mut cand_dense_bad, mut cand_dense_abs, mut cand_own_abs, mut cand_wrong) =
            (0usize, 0, 0, 0, 0);
        let (mut tcam_inv_acc, mut tcam_inv_good) = (0usize, 0usize);

        for rec in &split.records {
            let base_own = matches!(&rec.baseline, Some(f) if f.by == By::Own);
            if base_own && rec.baseline != rec.lib_own {
                own_bit_identical = false;
            }
            if !base_own && rec.lib_own.is_some() {
                own_bit_identical = false;
            }
            let cand_box = rec
                .lib_own
                .clone()
                .or_else(|| rec.lib_dense_hit.and_then(DenseHit::into_followed));
            if let Some(cb) = &cand_box
                && cb.by == By::Dense
                && rec.whole_tcam.is_none()
            {
                tcam_inv_acc += 1;
                if let GtState::Present(gt_r) = rec.gt
                    && rect_iou(cb.rect, gt_r) >= 0.5
                {
                    tcam_inv_good += 1;
                }
            }
            match rec.gt {
                GtState::Present(gt_r) => {
                    base_clip_pres[rec.clip_idx].1 += 1;
                    cand_clip_pres[rec.clip_idx].1 += 1;
                    if let Some(b) = &rec.baseline {
                        if rect_iou(b.rect, gt_r) >= 0.5 {
                            base_clip_pres[rec.clip_idx].0 += 1;
                            if b.by == By::Own {
                                base_own_good += 1;
                            } else {
                                base_whole_good += 1;
                            }
                        } else {
                            base_wrong += 1;
                        }
                    }
                    if let Some(c) = &cand_box {
                        if rect_iou(c.rect, gt_r) >= 0.5 {
                            cand_clip_pres[rec.clip_idx].0 += 1;
                            if c.by == By::Dense {
                                cand_dense_good += 1;
                            }
                        } else {
                            cand_wrong += 1;
                            if c.by == By::Dense {
                                cand_dense_bad += 1;
                            }
                        }
                    }
                }
                GtState::Absent => {
                    abs_tot += 1;
                    base_abs_clips.insert(rec.clip_idx);
                    cand_clip_abs[rec.clip_idx].1 += 1;
                    if rec.baseline.is_some() {
                        base_abs_drawn += 1;
                        base_wrong += 1;
                    }
                    if let Some(c) = &cand_box {
                        cand_clip_abs[rec.clip_idx].0 += 1;
                        cand_wrong += 1;
                        if c.by == By::Own {
                            cand_own_abs += 1;
                        } else {
                            cand_dense_abs += 1;
                        }
                    }
                }
                GtState::Unannotated => {}
            }
        }

        let mean_clip_succ = |pairs: &[(usize, usize)], filter: Option<bool>| -> f64 {
            let (mut s, mut n) = (0.0f64, 0usize);
            for (ci, &(ok, tot)) in pairs.iter().enumerate() {
                if tot == 0 {
                    continue;
                }
                if let Some(want_stat) = filter
                    && split.is_static_clip[ci] != want_stat
                {
                    continue;
                }
                s += ok as f64 / tot as f64;
                n += 1;
            }
            s / n.max(1) as f64
        };

        let base_succ50 = mean_clip_succ(&base_clip_pres, None);
        let base_stat_succ50 = mean_clip_succ(&base_clip_pres, Some(true));
        let base_mov_succ50 = mean_clip_succ(&base_clip_pres, Some(false));
        let cand_succ50 = mean_clip_succ(&cand_clip_pres, None);
        let cand_stat_succ50 = mean_clip_succ(&cand_clip_pres, Some(true));
        let cand_mov_succ50 = mean_clip_succ(&cand_clip_pres, Some(false));

        let base_tot_good = base_own_good + base_whole_good;
        let cand_raw_good = base_own_good + cand_dense_good;
        let base_wrong_pm = base_wrong as f64 / video_minutes;
        let cand_wrong_pm = cand_wrong as f64 / video_minutes;
        let cand_abs_tot = cand_own_abs + cand_dense_abs;

        let mut cand_clip_xs = vec![(0usize, 0usize); n_clips];
        let mut xs_clips_set = std::collections::HashSet::new();
        let (mut base_xs_any, mut cand_xs_any, mut cand_xs_own, mut cand_xs_dense_only) = (0usize, 0, 0, 0);
        for x in &split.xscene {
            xs_clips_set.insert(x.clip_idx);
            cand_clip_xs[x.clip_idx].1 += 1;
            if x.base_any {
                base_xs_any += 1;
            }
            if x.own_any || x.dense_any {
                cand_xs_any += 1;
                cand_clip_xs[x.clip_idx].0 += 1;
            }
            if x.own_any {
                cand_xs_own += 1;
            } else if x.dense_any {
                cand_xs_dense_only += 1;
            }
        }
        let xs_tot = split.xscene.len();
        let abs_ci = bootstrap_rate_ci(&cand_clip_abs, 41);
        let xs_ci = bootstrap_rate_ci(&cand_clip_xs, 43);
        let succ_ci = bootstrap_rate_ci(&cand_clip_pres, 47);

        let abs_rate = cand_abs_tot as f64 / abs_tot.max(1) as f64;
        let xs_rate = cand_xs_any as f64 / xs_tot.max(1) as f64;
        let succ_ratio = cand_succ50 / base_succ50.max(1e-9);
        let raw_ratio = cand_raw_good as f64 / base_tot_good.max(1) as f64;
        let wrong_ratio = cand_wrong_pm / base_wrong_pm.max(1e-9);
        let static_ratio = cand_stat_succ50 / base_stat_succ50.max(1e-9);
        let dense_drawn = cand_dense_good + cand_dense_bad + cand_dense_abs;
        let dense_prec = cand_dense_good as f64 / dense_drawn.max(1) as f64;
        let (occ_tot, occ_clips, occ_base, occ_cand, occ_lost, occ_b_del, occ_c_del) = eval_occlusion(&split);

        println!("=== FROZEN HOLDOUT B EVALUATION (`--eval-b`, library path, no tuning flags) ===");
        println!(
            "  Cache:     {} ({n_clips} videos: {static_clips} static, {moving_clips} moving)",
            cache.display()
        );
        println!(
            "  Candidate: By::Own unchanged (confirmed) + barz_track::dense DescCentered full (estimated, peak>={DENSE_MIN_PEAK:.2}, PSR>={DENSE_MIN_PSR:.1}, margin>={DENSE_MIN_MARGIN:.2}), By::Whole dropped"
        );
        println!(
            "  T_cam rule: valid scale in [0.4, 2.5] -> warp offsets & box by T_cam linear part; invalid -> unwarped scale 1.0 full-frame search (tcam-invalid dense accepted={tcam_inv_acc}, good={tcam_inv_good})"
        );
        println!("\n=== Baseline (Own + Whole, strict 0.80/6/6) ===");
        println!(
            "  Succ@0.5={:.2}% (Static={:.2}%, Moving={:.2}%), Correct={base_tot_good} (Own={base_own_good}, Whole={base_whole_good}), Wrong/min={base_wrong_pm:.1}, Abs={base_abs_drawn}/{abs_tot} ({:.2}%), XS={base_xs_any}/{xs_tot} ({:.2}%)",
            100.0 * base_succ50,
            100.0 * base_stat_succ50,
            100.0 * base_mov_succ50,
            100.0 * base_abs_drawn as f64 / abs_tot.max(1) as f64,
            100.0 * base_xs_any as f64 / xs_tot.max(1) as f64,
        );
        println!("\n=== Candidate (Own + DescCentered full 0.65/2.5/0.16, no By::Whole) ===");
        println!(
            "  Succ@0.5={:.2}% (video 95% CI [{:.2}%, {:.2}%]; Static={:.2}%, Moving={:.2}% vs base {:.2}%)",
            100.0 * cand_succ50,
            100.0 * succ_ci.0,
            100.0 * succ_ci.1,
            100.0 * cand_stat_succ50,
            100.0 * cand_mov_succ50,
            100.0 * base_mov_succ50,
        );
        println!(
            "  Correct={cand_raw_good}/{base_tot_good} ({:.2}% of base: Own={base_own_good}, Dense={cand_dense_good}) | Dense estimated: good={cand_dense_good} bad={cand_dense_bad} abs={cand_dense_abs} prec={:.1}%",
            100.0 * raw_ratio,
            100.0 * dense_prec,
        );
        println!(
            "  Wrong/min={cand_wrong_pm:.1} (vs base {base_wrong_pm:.1}, {:+.1}%)",
            100.0 * (wrong_ratio - 1.0),
        );
        println!(
            "  Absent={cand_abs_tot}/{abs_tot} ({:.2}%, video 95% CI [{:.2}%, {:.2}%], Own={cand_own_abs}, Dense={cand_dense_abs})",
            100.0 * abs_rate,
            100.0 * abs_ci.0,
            100.0 * abs_ci.1,
        );
        println!(
            "  Cross-scene={cand_xs_any}/{xs_tot} ({:.2}%, video 95% CI [{:.2}%, {:.2}%], Own={cand_xs_own}, DenseOnly={cand_xs_dense_only})",
            100.0 * xs_rate,
            100.0 * xs_ci.0,
            100.0 * xs_ci.1,
        );
        println!(
            "  3-box added CPU (this Mac, 200 real frames after 20 warmup): p50={:.3} ms, p95={:.3} ms, max={:.3} ms (iPhone CPU cost unmeasured)",
            split.cpu_p50_ms, split.cpu_p95_ms, split.cpu_max_ms
        );

        println!(
            "\n=== Un-gated Report 1: Short Occlusion Return (1..={SHORT_OCC_MAX_FRAMES} abs fr, delay 0..={}) ===",
            OCC_WINDOW_FRAMES - 1
        );
        println!(
            "  Events={occ_tot} ({occ_clips} clips) | Baseline recovered={occ_base}/{occ_tot} (med={:.1}, p95={:.1}, max={:.0}) | Candidate recovered={occ_cand}/{occ_tot} (med={:.1}, p95={:.1}, max={:.0}) | paired lost={occ_lost}",
            quantile_sorted(&occ_b_del, 0.50),
            quantile_sorted(&occ_b_del, 0.95),
            occ_b_del.last().copied().unwrap_or(0.0),
            quantile_sorted(&occ_c_del, 0.50),
            quantile_sorted(&occ_c_del, 0.95),
            occ_c_del.last().copied().unwrap_or(0.0),
        );
        println!("\n=== Un-gated Report 2: Moving Stratum ({moving_clips} clips) ===");
        println!(
            "  Baseline Succ@0.5={:.2}% -> Candidate Succ@0.5={:.2}% ({:+.2} pp)",
            100.0 * base_mov_succ50,
            100.0 * cand_mov_succ50,
            100.0 * (cand_mov_succ50 - base_mov_succ50),
        );

        let cc0_res = if let Some(sp) = static_cache {
            let st = evaluate_split_with_library(load_cache(sp)?, false, false);
            let (mut base_wg, mut cand_dg, mut base_abs, mut cand_abs, mut tot_abs, mut pres_ok, mut pres_n) =
                (0usize, 0, 0, 0, 0, 0, 0);
            for rec in &st.records {
                let cand = rec
                    .lib_own
                    .clone()
                    .or_else(|| rec.lib_dense_hit.and_then(DenseHit::into_followed));
                match rec.gt {
                    GtState::Present(gt_r) => {
                        pres_n += 1;
                        if let Some(b) = &rec.baseline
                            && b.by == By::Whole
                            && rect_iou(b.rect, gt_r) >= 0.5
                        {
                            base_wg += 1;
                        }
                        if let Some(c) = &cand
                            && rect_iou(c.rect, gt_r) >= 0.5
                        {
                            pres_ok += 1;
                            if c.by == By::Dense {
                                cand_dg += 1;
                            }
                        }
                    }
                    GtState::Absent => {
                        tot_abs += 1;
                        if rec.baseline.is_some() {
                            base_abs += 1;
                        }
                        if cand.is_some() {
                            cand_abs += 1;
                        }
                    }
                    GtState::Unannotated => {}
                }
            }
            println!("\n=== Static CC0 (14 scenes) ===");
            println!(
                "  Baseline WGood={base_wg}/{base_wg} SynthAbs={base_abs}/{tot_abs} | Candidate Dense kept={cand_dg}/{base_wg} (Succ@0.5={:.2}%) SynthAbs={cand_abs}/{tot_abs}",
                100.0 * pres_ok as f64 / pres_n.max(1) as f64,
            );
            Some((cand_dg, base_wg))
        } else {
            None
        };

        let td_res = if let Some(tp) = testdata_dir {
            let tdc = check_testdata_b(tp)?;
            println!("\n=== BARZ_LIFTFEAT_TESTDATA ===");
            println!(
                "  box 0 (By::Own): err={:.3}px (<= {MARK_B_TESTDATA_MAX_OWN_ERR_PX:.1}px) | dense center_err={:.3}px (peak={:.3} psr={:.2} margin={:.3})",
                tdc.box0_err,
                tdc.box0_dense_center_err,
                tdc.box0_dense_hit.peak,
                tdc.box0_dense_hit.psr,
                tdc.box0_dense_hit.margin
            );
            println!(
                "  box 1 (By::Own): err={:.3}px (<= {MARK_B_TESTDATA_MAX_OWN_ERR_PX:.1}px) | dense center_err={:.3}px (peak={:.3} psr={:.2} margin={:.3})",
                tdc.box1_err,
                tdc.box1_dense_center_err,
                tdc.box1_dense_hit.peak,
                tdc.box1_dense_hit.psr,
                tdc.box1_dense_hit.margin
            );
            println!(
                "  box 2 (absent day-2 tourist): drawn={} (peak={:.3} psr={:.2} margin={:.3})",
                tdc.box2_drawn, tdc.box2_hit.peak, tdc.box2_hit.psr, tdc.box2_hit.margin
            );
            Some(tdc)
        } else {
            None
        };

        if let Some((model_path, manifest_path, images_dir)) = photo_stress {
            println!("\n=== Un-gated Report 3: Photometric Stress on 14 CC0 Static Scenes (CPU LiftFeat) ===");
            let raw_manifest = std::fs::read_to_string(manifest_path).map_err(|e| e.to_string())?;
            let manifest: Value = serde_json::from_str(&raw_manifest).map_err(|e| e.to_string())?;
            let objs = manifest["real_objects"].as_array().ok_or("missing real_objects")?;
            let mut model = LiftFeat::load(model_path, false)?;
            let settings = Settings::default();
            let stresses = [
                "clean",
                "gain_0.60",
                "gain_1.60",
                "wb_warm",
                "wb_cool",
                "gamma_0.70",
                "gamma_1.40",
            ];
            let mut kept_total = vec![0usize; stresses.len()];
            let mut own_total = vec![0usize; stresses.len()];
            let mut dense_kept_non_own = vec![0usize; stresses.len()];
            let mut non_own_total = vec![0usize; stresses.len()];
            for c in objs {
                let rel = c["small_path"].as_str().ok_or("small_path")?;
                let b = c["box"].as_array().ok_or("box")?;
                let norm = [
                    b[0].as_f64().unwrap(),
                    b[1].as_f64().unwrap(),
                    b[2].as_f64().unwrap(),
                    b[3].as_f64().unwrap(),
                ];
                let (rgb, w, h) = decode_rgb_png(&images_dir.join(rel))?;
                let lie = Lie::of(w, h);
                let ref_box = norm_box_to_net(norm, lie);
                let warped = warp_shift_scale(&rgb, w, h, 24.0, 16.0, 1.0);
                let exp_norm = [
                    (norm[0] + 24.0 / w as f64).clamp(0.0, 1.0),
                    (norm[1] + 16.0 / h as f64).clamp(0.0, 1.0),
                    (norm[2] + 24.0 / w as f64).clamp(0.0, 1.0),
                    (norm[3] + 16.0 / h as f64).clamp(0.0, 1.0),
                ];
                let exp_box = norm_box_to_net(exp_norm, lie);
                let (ref_f, ref_g_raw, _) = model.features_with_grid(&rgb, w, h, lie)?;
                let ref_c = prepare_centered_grid(&ref_g_raw);
                let tmpl = DenseTemplate::build(&ref_c, ref_box);
                let tracker = Tracker::new(ref_f, settings);
                for (si, &st_name) in stresses.iter().enumerate() {
                    let img = apply_photo_stress(&warped, st_name);
                    let (lf, lg_raw, _) = model.features_with_grid(&img, w, h, lie)?;
                    let (own, whole) = tracker.follow_own_and_whole(&lf, &[ref_box]);
                    let is_own = own[0].as_ref().is_some_and(|x| rect_iou(x.rect, exp_box) >= 0.5);
                    if is_own {
                        own_total[si] += 1;
                        kept_total[si] += 1;
                    } else {
                        non_own_total[si] += 1;
                        let lc = prepare_centered_grid(&lg_raw);
                        let h = tmpl.search(&lc, ref_box, whole);
                        if h.passes() && rect_iou(h.rect, exp_box) >= 0.5 {
                            dense_kept_non_own[si] += 1;
                            kept_total[si] += 1;
                        }
                    }
                }
            }
            for (si, &st_name) in stresses.iter().enumerate() {
                println!(
                    "  {st_name:11}: kept={:2}/{} (Own={:2}, Dense non-Own={}/{})",
                    kept_total[si],
                    objs.len(),
                    own_total[si],
                    dense_kept_non_own[si],
                    non_own_total[si]
                );
            }
        }

        println!("\n=== Pre-Registered Holdout B Pass Marks (8 marks) ===");
        let mut any_fail = false;
        let mut any_unmeasured = false;
        let mut judge = |label: &str, status: Option<bool>, detail: String| {
            let tag = match status {
                Some(true) => "PASS",
                Some(false) => {
                    any_fail = true;
                    "FAIL"
                }
                None => {
                    any_unmeasured = true;
                    "NOT MEASURED"
                }
            };
            println!("  [{tag:12}] {label}: {detail}");
        };

        judge(
            "Mark 1 (By::Own bit-identical)",
            Some(own_bit_identical),
            format!("own_bit_identical={own_bit_identical}"),
        );
        judge(
            "Mark 2 (Any box on absent frames <= 12.0%)",
            (base_abs_clips.len() >= MIN_ABSENT_CLIPS && abs_tot >= MIN_ABSENT_FRAMES)
                .then_some(abs_rate <= MARK_B_MAX_ABS_RATE),
            format!(
                "{cand_abs_tot}/{abs_tot} ({:.2}%, video 95% CI [{:.2}%, {:.2}%], clips={})",
                100.0 * abs_rate,
                100.0 * abs_ci.0,
                100.0 * abs_ci.1,
                base_abs_clips.len(),
            ),
        );
        judge(
            "Mark 3 (Any box in other scenes <= 1.0%)",
            (xs_clips_set.len() >= MIN_XSCENE_CLIPS && xs_tot >= MIN_XSCENE_PAIRS)
                .then_some(xs_rate <= MARK_B_MAX_XSCENE_RATE),
            format!(
                "{cand_xs_any}/{xs_tot} ({:.2}%, video 95% CI [{:.2}%, {:.2}%], Own={cand_xs_own}, DenseOnly={cand_xs_dense_only})",
                100.0 * xs_rate,
                100.0 * xs_ci.0,
                100.0 * xs_ci.1,
            ),
        );
        judge(
            "Mark 4 (Correct boxes IoU>=0.5 >= 80.0% of baseline)",
            Some(succ_ratio >= MARK_B_MIN_CORRECT_RATIO && raw_ratio >= MARK_B_MIN_CORRECT_RATIO),
            format!(
                "clip Succ@0.5 {:.2}%/{:.2}% ({:.1}%), raw {cand_raw_good}/{base_tot_good} ({:.1}%)",
                100.0 * cand_succ50,
                100.0 * base_succ50,
                100.0 * succ_ratio,
                100.0 * raw_ratio,
            ),
        );
        judge(
            "Mark 5 (Wrong boxes/min cut >= 70.0%)",
            Some(wrong_ratio <= MARK_B_MAX_WRONG_PER_MIN_RATIO),
            format!(
                "{cand_wrong_pm:.1}/min vs baseline {base_wrong_pm:.1}/min ({:+.1}%, limit <= -70.0%)",
                100.0 * (wrong_ratio - 1.0),
            ),
        );
        judge(
            "Mark 6 (Static stratum >= 80.0% of baseline Succ@0.5)",
            (static_clips >= MIN_STATIC_CLIPS).then_some(static_ratio >= MARK_B_MIN_STATIC_RATIO),
            format!(
                "{:.2}%/{:.2}% ({:.1}%, {static_clips} clips, min={MIN_STATIC_CLIPS})",
                100.0 * cand_stat_succ50,
                100.0 * base_stat_succ50,
                100.0 * static_ratio,
            ),
        );
        let m7_status = match (cc0_res, td_res.as_ref()) {
            (Some((kept, _)), Some(tdc)) => Some(
                kept >= MARK_B_CC0_MIN_WGOOD
                    && tdc.own_ok
                    && !tdc.box2_drawn
                    && tdc.box0_dense_center_err <= MARK_B_TESTDATA_MAX_DENSE_ERR_PX
                    && tdc.box1_dense_center_err <= MARK_B_TESTDATA_MAX_DENSE_ERR_PX,
            ),
            _ => None,
        };
        let m7_detail = match (cc0_res, td_res.as_ref()) {
            (Some((kept, tot)), Some(tdc)) => format!(
                "CC0={kept}/{tot} (>={MARK_B_CC0_MIN_WGOOD}), own_01={} (e0={:.3}px e1={:.3}px), box2_drawn={} (want false), dense_c_err=({:.2}px, {:.2}px <= {MARK_B_TESTDATA_MAX_DENSE_ERR_PX:.1}px)",
                tdc.own_ok,
                tdc.box0_err,
                tdc.box1_err,
                tdc.box2_drawn,
                tdc.box0_dense_center_err,
                tdc.box1_dense_center_err,
            ),
            _ => "missing --static-cache or --testdata".into(),
        };
        judge(
            "Mark 7 (CC0 >= 7/8 & testdata 0/1 Own, 2 off, dense <= 2px)",
            m7_status,
            m7_detail,
        );
        judge(
            "Mark 8 (Added CPU time <= 1.5 ms p95 for 3 boxes on this Mac)",
            Some(split.cpu_p95_ms <= MARK_B_MAX_CPU_P95_MS),
            format!(
                "p50={:.3} ms, p95={:.3} ms, max={:.3} ms (iPhone unmeasured)",
                split.cpu_p50_ms, split.cpu_p95_ms, split.cpu_max_ms
            ),
        );

        let verdict = if any_fail {
            "FAIL"
        } else if any_unmeasured {
            "INCOMPLETE (NOT MEASURED marks remain)"
        } else {
            "PASS (all 8 marks passed)"
        };
        println!("\nOVERALL VERDICT: {verdict}");
        Ok(())
    }

    /// Reproduces the unconstrained (no-gate) frozen-template moving-object oracle ceiling
    /// recorded in `docs/decisions.md` using `barz_track::dense::DenseTemplate`.
    fn cmd_moving_oracle(cache: &Path) -> Result<(), String> {
        let split = evaluate_split_with_library(load_cache(cache)?, false, false);
        let n_clips = split.clips.len();
        let mut base_pres = vec![(0usize, 0usize); n_clips];
        let mut oracle_pres = vec![(0usize, 0usize); n_clips];
        let (mut wbad_tot, mut wbad_recovered) = (0usize, 0usize);

        for rec in &split.records {
            if let GtState::Present(gt_r) = rec.gt {
                base_pres[rec.clip_idx].1 += 1;
                oracle_pres[rec.clip_idx].1 += 1;
                let base_ok = rec.baseline.as_ref().is_some_and(|f| rect_iou(f.rect, gt_r) >= 0.5);
                if base_ok {
                    base_pres[rec.clip_idx].0 += 1;
                }
                let dense_ok = rec.lib_dense_hit.is_some_and(|h| rect_iou(h.rect, gt_r) >= 0.5);
                if base_ok || dense_ok {
                    oracle_pres[rec.clip_idx].0 += 1;
                }
                if let Some(b) = &rec.baseline
                    && b.by == By::Whole
                    && !base_ok
                {
                    wbad_tot += 1;
                    if dense_ok {
                        wbad_recovered += 1;
                    }
                }
            }
        }
        let mean = |v: &[(usize, usize)]| -> f64 {
            let (mut s, mut n) = (0.0, 0usize);
            for &(ok, tot) in v {
                if tot > 0 {
                    s += ok as f64 / tot as f64;
                    n += 1;
                }
            }
            s / n.max(1) as f64
        };
        let b_s50 = mean(&base_pres);
        let o_s50 = mean(&oracle_pres);
        println!(
            "=== MOVING-OBJECT ORACLE CEILING (unconstrained DescCentered full, no gate, {}) ===",
            cache.display()
        );
        println!(
            "  Baseline Succ@0.5={:.2}% -> Oracle(Base|Dense) Succ@0.5={:.2}% ({:+.2} pp) | WBad recovered={wbad_recovered}/{wbad_tot} ({:.1}%)",
            100.0 * b_s50,
            100.0 * o_s50,
            100.0 * (o_s50 - b_s50),
            100.0 * wbad_recovered as f64 / wbad_tot.max(1) as f64,
        );
        let _ = split.records.iter().filter(|r| r.gt_disp_from_tcam.is_some()).count();
        Ok(())
    }

    pub fn run() -> Result<(), String> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        match args.first().map(String::as_str) {
            Some("--split-sav") if args.len() == 2 => cmd_split_sav(Path::new(&args[1])),
            Some("--test-sav-loader") if args.len() == 1 => cmd_test_sav_loader(),
            Some("--prepare-sav") if args.len() >= 3 => {
                let mut holdout = SavHoldout::A;
                let mut allow_holdout_b = false;
                let mut i = 3;
                while i < args.len() {
                    match args[i].as_str() {
                        "--holdout" => {
                            let val = args.get(i + 1).ok_or("--holdout A|B")?;
                            holdout = match val.as_str() {
                                "A" | "a" => SavHoldout::A,
                                "B" | "b" => SavHoldout::B,
                                other => return Err(format!("unknown holdout {other:?} (expected A or B)")),
                            };
                            i += 2;
                        }
                        "--allow-holdout-b" => {
                            allow_holdout_b = true;
                            i += 1;
                        }
                        other => return Err(format!("unknown arg {other}")),
                    }
                }
                cmd_prepare_sav(Path::new(&args[1]), Path::new(&args[2]), holdout, allow_holdout_b)
            }
            Some("--extract") if args.len() == 4 => {
                cmd_extract(Path::new(&args[1]), Path::new(&args[2]), Path::new(&args[3]))
            }
            Some("--extract-static") if args.len() == 5 => cmd_extract_static(
                Path::new(&args[1]),
                Path::new(&args[2]),
                Path::new(&args[3]),
                Path::new(&args[4]),
            ),
            Some("--moving-oracle") if args.len() == 2 => cmd_moving_oracle(Path::new(&args[1])),
            Some("--eval-b") if args.len() >= 2 => {
                let mut static_cache = None;
                let mut testdata = None;
                let mut photo_stress = None;
                let mut i = 2;
                while i < args.len() {
                    match args[i].as_str() {
                        "--static-cache" => {
                            static_cache = Some(Path::new(args.get(i + 1).ok_or("--static-cache PATH")?));
                            i += 2;
                        }
                        "--testdata" => {
                            testdata = Some(Path::new(args.get(i + 1).ok_or("--testdata PATH")?));
                            i += 2;
                        }
                        "--photo-stress" => {
                            let m = Path::new(args.get(i + 1).ok_or("--photo-stress MODEL MANIFEST IMAGES")?);
                            let man = Path::new(args.get(i + 2).ok_or("--photo-stress MODEL MANIFEST IMAGES")?);
                            let img = Path::new(args.get(i + 3).ok_or("--photo-stress MODEL MANIFEST IMAGES")?);
                            photo_stress = Some((m, man, img));
                            i += 4;
                        }
                        other => {
                            return Err(format!(
                                "--eval-b takes no tuning flags (uses frozen Holdout B constants); got {other}"
                            ));
                        }
                    }
                }
                cmd_eval_b(Path::new(&args[1]), static_cache, testdata, photo_stress)
            }
            _ => Err(
                "usage: presence_eval --split-sav|--prepare-sav|--test-sav-loader|--extract|--extract-static|--eval-b|--moving-oracle ..."
                    .into(),
            ),
        }
    }
}
