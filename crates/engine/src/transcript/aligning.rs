//! The forced aligner as part of a transcription: a [`Transcriber`] around the recogniser, so the
//! words are re-timed wherever it runs (at once, in a background job, in one pass or in parts).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use craft_asr::transcribe::{self as asr, Options, ProgressFn, SpeechError, Transcriber};
use filmcraft_aligner::{Aligner, Report};
use serde_json::{Value, json};

use super::{aligner_dir, from_asr, lock, to_asr};
use crate::Result;

/// The aligner a transcription asked for, not loaded yet (loading belongs where the work runs).
#[derive(Clone)]
pub(super) struct AlignerChoice {
    dir: PathBuf,
    /// The command named the folder: use it whatever the language.
    explicit: bool,
}

impl AlignerChoice {
    /// The choice `align` (or `FILMCRAFT_ALIGNER`) makes, if the aligner is to run.
    pub fn of(p: &Value) -> Result<Option<Self>> {
        let explicit = matches!(p.get("align"), Some(Value::String(d)) if !d.is_empty());
        Ok(aligner_dir(p)?.map(|dir| Self { dir, explicit }))
    }

    /// What a cached transcript or a saved part is filed under besides the recogniser: the model
    /// folder's name and its files' sizes, so another model, dictionary or none never reuses it.
    pub fn tag(&self) -> String {
        let mut files: Vec<(String, u64)> = std::fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| Some((e.file_name().to_string_lossy().into_owned(), std::fs::metadata(e.path()).ok().filter(std::fs::Metadata::is_file)?.len())))
            .filter(|(name, _)| name.ends_with(".alimdl") || name.ends_with(".mdl") || name.ends_with(".dict"))
            .collect();
        files.sort();
        let files: Vec<String> = files.into_iter().map(|(name, len)| format!("{name}:{len}")).collect();
        let folder = self.dir.file_name().unwrap_or_default().to_string_lossy();
        format!("{folder}[{}]{}", files.join(","), if self.explicit { "!" } else { "" })
    }

    pub fn load(&self) -> std::result::Result<Loaded, SpeechError> {
        Ok(Loaded { aligner: filmcraft_aligner::load_cached(&self.dir)?, explicit: self.explicit })
    }
}

/// A loaded aligner and how it was chosen.
pub(super) struct Loaded {
    aligner: Arc<Aligner>,
    explicit: bool,
}

/// `inner`, with its words re-timed by the forced aligner.
pub(super) struct Aligning<'a> {
    inner: &'a dyn Transcriber,
    with: &'a Loaded,
    /// The totals of every pass so far (a long recording is recognised in parts).
    total: Mutex<Option<Report>>,
}

impl<'a> Aligning<'a> {
    pub fn new(inner: &'a dyn Transcriber, with: &'a Loaded) -> Self {
        Self { inner, with, total: Mutex::new(None) }
    }

    /// What the aligner did, when it ran.
    pub fn report(&self) -> Option<Value> {
        lock(&self.total).as_ref().map(report_json)
    }
}

/// A report as `transcript.generate` and `transcript.align` give it.
pub(super) fn report_json(r: &Report) -> Value {
    json!({"placed": r.placed, "kept": r.kept, "unknown": r.unknown, "pieces": r.pieces, "failedPieces": r.failed_pieces})
}

impl Transcriber for Aligning<'_> {
    fn id(&self) -> String {
        self.inner.id()
    }

    fn transcribe(&self, audio: &[f32], opts: &Options, progress: ProgressFn) -> std::result::Result<asr::Transcript, SpeechError> {
        let mut tr = from_asr(self.inner.transcribe(audio, opts, progress)?);
        tr.normalize();
        // The dictionary is English: another language's words would all be placed as noise.
        let non_english = !tr.language.is_empty() && !tr.language.eq_ignore_ascii_case("en");
        if !self.with.explicit && non_english && self.with.aligner.dictionary_hit_rate(&tr.words) < 0.25 {
            log::warn!("transcript.generate: skipping the forced aligner for a clip in another language ({})", tr.language);
            return Ok(to_asr(tr));
        }
        if !progress(1.0, "Aligning words") {
            return Err(SpeechError::Cancelled);
        }
        let r = self.with.aligner.align(audio, &mut tr.words);
        tr.normalize();
        let placed = r.placed;
        {
            let mut total = lock(&self.total);
            let t = total.get_or_insert_with(Report::default);
            t.placed += r.placed;
            t.kept += r.kept;
            t.unknown += r.unknown;
            t.pieces += r.pieces;
            t.failed_pieces += r.failed_pieces;
        }
        let mut tr = to_asr(tr);
        // Label the speakers again on the aligned bounds, so turns land on the true word edges.
        if opts.diarize && placed > 0 {
            let params = asr::diarize::Params { max_speakers: opts.max_speakers, ..Default::default() };
            if !progress(1.0, "Labelling speakers") {
                return Err(SpeechError::Cancelled);
            }
            asr::diarize::diarize(audio, &mut tr, &params);
        }
        Ok(tr)
    }
}
