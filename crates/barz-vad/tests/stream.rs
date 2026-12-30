use barz_testing::{absent, data_path};
use barz_vad::{FRAME, Model, Segmenter, Settings};

#[test]
fn rejects_bad_weights() {
    assert!(Model::from_bytes(b"SVAD6300").is_err());
    let mut bytes = vec![0; 1_238_540];
    assert!(Model::from_bytes(&bytes).is_err());
    bytes[..8].copy_from_slice(b"SVAD6300");
    bytes[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(Model::from_bytes(&bytes).is_err());
}

#[test]
fn boundaries_and_reset() {
    // Zero weights give exactly 0.5 for every frame.
    let mut bytes = vec![0; 1_238_540];
    bytes[..8].copy_from_slice(b"SVAD6300");
    let model = Model::from_bytes(&bytes).unwrap();
    let settings = Settings {
        max_frames: 5,
        silence: 2,
        pre_roll: 2,
        ..Settings::default()
    };
    assert!(Segmenter::new(model.stream(), Settings { stop: 0.6, ..settings }).is_err());
    let mut vad = Segmenter::new(model.stream(), settings).unwrap();
    vad.push(&[0.; FRAME * 2], |_| panic!()).unwrap();
    vad.finish(|_| panic!()).unwrap();
    let pcm = vec![0.3; FRAME * 11 + 7];
    let mut parts = vec![];
    assert!(vad.push(&[0., f32::NAN], |_| panic!()).is_err());
    for chunk in pcm.chunks(77) {
        vad.push(chunk, |x| parts.push(x.to_vec())).unwrap();
    }
    vad.finish(|x| parts.push(x.to_vec())).unwrap();
    assert_eq!(
        parts.iter().map(Vec::len).collect::<Vec<_>>(),
        [5 * FRAME, 5 * FRAME, FRAME + 7]
    );
    assert_eq!(parts.concat(), pcm);
}

#[test]
fn official_stream() {
    if absent("BARZ_SILERO_TESTDATA") {
        return;
    }
    let dir = data_path("BARZ_SILERO_TESTDATA");
    let read = |name: &str| -> Vec<f32> {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&a| f32::from_le_bytes(a))
            .collect()
    };
    let model = Model::load(dir.join("model")).unwrap();
    let pcm = read("frames");
    let scores = read("scores");
    assert_eq!(scores.len() * FRAME, pcm.len());
    let mut stream = model.stream();
    let mut max = 0f32;
    let start = std::time::Instant::now();
    for (frame, &want) in pcm.as_chunks::<FRAME>().0.iter().zip(&scores) {
        let got = stream.score(frame).unwrap();
        assert!((0.0..=1.).contains(&got));
        max = max.max((got - want).abs());
    }
    eprintln!(
        "{} frames in {:?}, max absolute error {max:e}",
        scores.len(),
        start.elapsed()
    );
    assert!(max < 1e-4);
    stream.reset();
    assert!(stream.score(&[f32::INFINITY; FRAME]).is_err());
    assert_eq!(
        stream.score(&[0.; FRAME]).unwrap(),
        model.stream().score(&[0.; FRAME]).unwrap()
    );
    let run = |chunk| {
        let mut vad = Segmenter::new(model.stream(), Settings::default()).unwrap();
        let mut clips = vec![];
        for samples in pcm.chunks(chunk) {
            vad.push(samples, |a| clips.push(a.to_vec())).unwrap();
        }
        vad.finish(|_| panic!("trailing silence should close speech")).unwrap();
        clips
    };
    let clips = run(317);
    assert!(!clips.is_empty());
    assert_eq!(clips, run(pcm.len()));
    let onset = scores.windows(3).position(|w| w.iter().all(|&p| p >= 0.5)).unwrap();
    let end = onset
        + 3
        + scores[onset + 3..]
            .windows(13)
            .position(|w| w.iter().all(|&p| p < 0.35))
            .unwrap()
        + 13;
    assert_eq!(clips[0], &pcm[(onset - 10) * FRAME..end * FRAME]);
}
