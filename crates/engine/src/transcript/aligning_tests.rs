//! The forced aligner runs wherever a transcription does: at once, in a background job, in one
//! pass or in parts, and its transcripts are cached apart from the recogniser's own.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use craft_asr::transcribe::{Options, ProgressFn, SpeechError, Transcriber};
use filmcraft_aligner::toy::{self, SAID};
use filmcraft_project::{ItemId, Transcript, Word};
use filmcraft_time::Tick;
use serde_json::{Value, json};

use crate::Session;
use crate::media_test_util::tmp_dir;

/// Hears the toy audio's words in the right order, each a fifth of a second off.
struct Rough(AtomicUsize);

impl Transcriber for Rough {
    fn id(&self) -> String {
        "rough".into()
    }
    fn transcribe(&self, _: &[f32], _: &Options, _: ProgressFn) -> Result<craft_asr::transcribe::Transcript, SpeechError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        let sec = Tick::from_seconds_f64;
        let words = SAID.iter().map(|&(w, a, b)| Word::new(w, sec(a + 0.2), sec(b + 0.2))).collect();
        Ok(crate::transcript::to_asr(Transcript { language: "en".into(), source: "rough".into(), words, ..Default::default() }))
    }
}

struct Setup {
    dir: PathBuf,
    s: Session,
    item: ItemId,
    heard: Arc<Rough>,
}

fn setup(name: &str) -> Setup {
    let dir = tmp_dir(name);
    let model = dir.join("model");
    std::fs::create_dir_all(&model).unwrap();
    toy::write_model(&model).unwrap();
    let wav = dir.join("Take.wav");
    std::fs::write(&wav, crate::voiceover::write_wav_f32(&toy::audio(), 16_000)).unwrap();
    let mut s = Session::default();
    s.execute("prefs.set", json!({"key": "mediaCache.location", "value": dir.join("cache").to_string_lossy()})).unwrap();
    let heard = Arc::new(Rough(AtomicUsize::new(0)));
    s.transcriber = Some(heard.clone());
    let r = s.execute("file.import", json!({"paths": [wav.to_string_lossy()]})).unwrap();
    let item = ItemId(r["items"][0].as_u64().unwrap());
    Setup { dir, s, item, heard }
}

fn params(item: ItemId, model: &Path, extra: Value) -> Value {
    let mut p = json!({"items": [item.0], "diarize": false, "align": model.to_string_lossy()});
    p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    p
}

/// How far the worst word edge is from where the toy audio has it, in seconds.
fn worst_edge(s: &Session, item: ItemId) -> f64 {
    let words = &s.project.transcripts[&item].words;
    assert_eq!(words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), SAID.map(|(w, ..)| w));
    words.iter().zip(SAID).flat_map(|(w, (_, a, b))| [(w.start.seconds() - a).abs(), (w.end.seconds() - b).abs()]).fold(0.0, f64::max)
}

#[test]
fn a_transcription_is_aligned_in_one_pass_and_in_parts() {
    for mode in ["whole", "segmented"] {
        let mut t = setup(&format!("aligning-{mode}"));
        let r = t.s.execute("transcript.generate", params(t.item, &t.dir.join("model"), json!({"mode": mode}))).unwrap();
        assert_eq!(r["items"][0]["aligned"]["placed"], 3, "{mode}: {r}");
        assert!(worst_edge(&t.s, t.item) < 0.05, "{mode}: {:?}", t.s.project.transcripts[&t.item].words);
        // off: the recogniser's own times
        t.s.execute("transcript.generate", params(t.item, &t.dir, json!({"mode": mode, "align": false}))).unwrap();
        assert!(worst_edge(&t.s, t.item) > 0.15, "{mode}: `align: false` leaves the words where they were heard");
        let _ = std::fs::remove_dir_all(&t.dir);
    }
}

#[test]
fn a_background_transcription_is_aligned_too() {
    let mut t = setup("aligning-job");
    let r = t.s.execute("transcript.generate", params(t.item, &t.dir.join("model"), json!({"wait": false}))).unwrap();
    let id = r["job"].as_u64().unwrap_or_else(|| panic!("{r}"));
    let start = std::time::Instant::now();
    while !t.s.project.transcripts.contains_key(&t.item) {
        assert!(start.elapsed().as_secs() < 30, "job {id}: {:?}", t.s.jobs.iter().find(|j| j.id == id).map(|j| super::lock(&j.progress.status).clone()));
        std::thread::sleep(std::time::Duration::from_millis(5));
        super::poll(&mut t.s);
    }
    assert!(worst_edge(&t.s, t.item) < 0.05, "{:?}", t.s.project.transcripts[&t.item].words);
    let _ = std::fs::remove_dir_all(&t.dir);
}

#[test]
fn aligned_transcripts_are_cached_apart_from_the_recognisers_own() {
    let mut t = setup("aligning-cache");
    let model = t.dir.join("model");
    let aligned = params(t.item, &model, json!({}));
    let plain = params(t.item, &model, json!({"align": false}));
    let mut run = |p: &Value| {
        let r = t.s.execute("transcript.generate", p.clone()).unwrap();
        (t.heard.0.load(Ordering::SeqCst), !r["cached"].as_array().unwrap().is_empty(), worst_edge(&t.s, t.item) < 0.05)
    };
    assert_eq!(run(&aligned), (1, false, true));
    assert_eq!(run(&plain), (2, false, false), "the aligned one is not the recogniser's own");
    assert_eq!(run(&aligned), (2, true, true), "each is reused for the same request");
    assert_eq!(run(&plain), (2, true, false));
    let _ = std::fs::remove_dir_all(&t.dir);
}

#[test]
fn a_missing_aligner_model_is_reported_before_anything_is_recognised() {
    let mut t = setup("aligning-missing");
    let e = t.s.execute("transcript.generate", params(t.item, &t.dir.join("nowhere"), json!({}))).unwrap_err().to_string();
    assert!(e.contains("nowhere") || e.contains("model"), "{e}");
    assert_eq!(t.heard.0.load(Ordering::SeqCst), 0);
    assert!(t.s.project.transcripts.is_empty());
    let _ = std::fs::remove_dir_all(&t.dir);
}

#[test]
fn an_existing_transcript_is_aligned_without_the_recogniser() {
    let mut t = setup("aligning-again");
    let model = t.dir.join("model");
    t.s.execute("transcript.generate", params(t.item, &model, json!({"align": false}))).unwrap();
    let r = t.s.execute("transcript.align", json!({"items": [t.item.0], "align": model.to_string_lossy()})).unwrap();
    assert_eq!((r["items"][0]["item"].as_u64(), r["items"][0]["placed"].as_u64()), (Some(t.item.0), Some(3)), "{r}");
    assert!(worst_edge(&t.s, t.item) < 0.05);
    assert_eq!(t.heard.0.load(Ordering::SeqCst), 1);
    t.s.execute("edit.undo", json!({})).unwrap();
    assert!(worst_edge(&t.s, t.item) > 0.15, "one undo step");
    let _ = std::fs::remove_dir_all(&t.dir);
}
