//! Speech-to-text for FilmCraft's Text panel ▸ Transcript.
//!
//! - [`Transcriber`]: the trait every speech recogniser implements. It takes mono 16 kHz samples
//!   and returns a [`Transcript`] whose words carry media-time bounds (`Tick`s; one 16 kHz sample
//!   is exactly 15 876 000 ticks).
//! - [`models`]: the catalogue of downloadable Whisper models (source URL pinned to a revision,
//!   SHA-256, size, licence), where they live in the per-user data directory, and (feature
//!   `download`) the verified downloader. Weights are **never** bundled or committed.
//! - [`whisper`] (feature `whisper`): Whisper inference in pure Rust on candle, with timestamp
//!   decoding, language detection and word-level timestamps from cross-attention alignment (DTW).
//! - [`diarize`]: speaker labelling by clustering per-chunk MFCC statistics (classical, no model).
//! - [`mel`]: the log-mel front end shared by Whisper and diarization.
//! - [`vad`]: energy-based tightening of word bounds (keeps pauses out of words).
//! - [`align`]: forced alignment, re-timing the words heard against a GMM-HMM acoustic model.
//!
//! See `docs/transcripts.md` for the user-facing behaviour and accuracy numbers.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable))]

pub mod align;
pub mod diarize;
pub mod mel;
pub mod models;
pub mod vad;
#[cfg(feature = "whisper")]
pub mod whisper;

use filmcraft_project::Transcript;
use filmcraft_time::{TICKS_PER_SECOND, Tick};

/// The sample rate every transcriber takes.
pub const SAMPLE_RATE: u32 = 16_000;

/// Ticks per 16 kHz sample (exact).
pub const TICKS_PER_SAMPLE: i64 = TICKS_PER_SECOND / SAMPLE_RATE as i64;

/// Media time of a 16 kHz sample index.
pub fn sample_tick(n: i64) -> Tick {
    Tick(n * TICKS_PER_SAMPLE)
}

/// Media time of `s` seconds (rounded to the nearest 16 kHz sample).
pub fn seconds_tick(s: f64) -> Tick {
    sample_tick((s * SAMPLE_RATE as f64).round() as i64)
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SpeechError {
    #[error("stopped")]
    Cancelled,
    #[error("the speech model `{0}` is not downloaded")]
    NotInstalled(String),
    #[error("unknown speech model `{0}`")]
    UnknownModel(String),
    #[error("speech-to-text is not available in this build ({0})")]
    Unavailable(String),
    #[error("model: {0}")]
    Model(String),
    #[error("download: {0}")]
    Download(String),
    #[error("{0}")]
    Io(String),
}

impl From<std::io::Error> for SpeechError {
    fn from(e: std::io::Error) -> Self {
        SpeechError::Io(e.to_string())
    }
}

/// Transcription options.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// ISO 639-1 language code; `None` = detect from the first 30 s.
    pub language: Option<String>,
    /// Label speakers ([`diarize`]); otherwise every word gets speaker 0.
    pub diarize: bool,
    /// Upper bound for the number of speakers found.
    pub max_speakers: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self { language: None, diarize: true, max_speakers: 6 }
    }
}

/// Progress callback: `(fraction 0..1, status)`; return `false` to cancel.
pub type ProgressFn<'a> = &'a mut dyn FnMut(f32, &str) -> bool;

/// A speech recogniser.
pub trait Transcriber: Send + Sync {
    /// Stable id of the model (`"whisper-base"`), stored in the transcript's `source`.
    fn id(&self) -> String;
    /// Transcribe mono 16 kHz `audio`. Word times are relative to the first sample.
    fn transcribe(&self, audio: &[f32], opts: &Options, progress: ProgressFn) -> Result<Transcript, SpeechError>;
}

/// A transcriber that returns a fixed transcript (tests, demos and agents that bring their own
/// transcript); words beyond the audio's length are dropped.
pub struct FixedTranscriber {
    pub transcript: Transcript,
    pub id: String,
}

impl Transcriber for FixedTranscriber {
    fn id(&self) -> String {
        self.id.clone()
    }
    fn transcribe(&self, audio: &[f32], _: &Options, progress: ProgressFn) -> Result<Transcript, SpeechError> {
        if !progress(0.5, "Transcribing") {
            return Err(SpeechError::Cancelled);
        }
        let end = sample_tick(audio.len() as i64);
        let mut t = self.transcript.clone();
        t.words.retain(|w| w.start < end);
        t.source = self.id.clone();
        progress(1.0, "Done");
        Ok(t)
    }
}

/// Load the transcriber for catalogue model `id` from `models_dir` (feature `whisper`).
pub fn load(models_dir: &std::path::Path, id: &str) -> Result<std::sync::Arc<dyn Transcriber>, SpeechError> {
    let m = models::find(id).ok_or_else(|| SpeechError::UnknownModel(id.into()))?;
    if !models::installed(models_dir, m) {
        return Err(SpeechError::NotInstalled(id.into()));
    }
    #[cfg(feature = "whisper")]
    {
        Ok(std::sync::Arc::new(whisper::Whisper::load(&models::model_dir(models_dir, m), m.id)?))
    }
    #[cfg(not(feature = "whisper"))]
    {
        Err(SpeechError::Unavailable("built without the `whisper` feature".into()))
    }
}

/// Whether this build can run speech models.
pub const fn available() -> bool {
    cfg!(feature = "whisper")
}

/// Mix a multi-channel buffer down to mono.
///
/// For mono/stereo (1–2 channels), averages all channels equally to preserve stereo balance.
/// For wider multi-channel layouts (e.g., 5.1 surround or 8-track production polywavs where only
/// 1–2 channels carry dialogue and the remaining tracks are digital silence), averages only the
/// active channels so speech isn't attenuated by 15–18 dB.
pub fn downmix(channels: &[Vec<f32>]) -> Vec<f32> {
    let n = channels.iter().map(Vec::len).min().unwrap_or(0);
    if n == 0 || channels.is_empty() {
        return Vec::new();
    }
    if channels.len() == 1 {
        return channels[0][..n].to_vec();
    }
    if channels.len() == 2 {
        return (0..n).map(|i| (channels[0][i] + channels[1][i]) * 0.5).collect();
    }
    const ACTIVE_PEAK: f32 = 1e-5;
    let active: Vec<&[f32]> = channels.iter().map(|c| &c[..n]).filter(|c| c.iter().any(|&s| s.is_finite() && s.abs() > ACTIVE_PEAK)).collect();
    if active.is_empty() {
        return vec![0.0; n];
    }
    let k = 1.0 / active.len() as f32;
    (0..n).map(|i| active.iter().map(|c| c[i]).sum::<f32>() * k).collect()
}

/// Half-width (in output samples) of the Hann-windowed sinc anti-aliasing filter used when
/// downsampling speech audio to 16 kHz.
pub const RESAMPLE_HALF_LOBES: usize = 6;

/// Anti-aliased Hann-windowed sinc resampler for a mono speech window.
///
/// `src[j]` holds source sample `src_offset + j` at `src_rate`; returns `dst_len` samples starting
/// at `dst_start` at `dst_rate`. When `src_rate > dst_rate`, low-pass filters at `0.45 * dst_rate`
/// to prevent ultrasonic/high-frequency energy from aliasing into the 0–8 kHz speech band.
pub fn resample_window_mono(src: &[f32], src_offset: i64, src_rate: u32, dst_start: i64, dst_len: usize, dst_rate: u32) -> Vec<f32> {
    if dst_len == 0 || src_rate == 0 || dst_rate == 0 {
        return vec![0.0; dst_len];
    }
    if src_rate == dst_rate {
        let mut out = vec![0.0; dst_len];
        for (k, d) in out.iter_mut().enumerate() {
            let idx = dst_start.saturating_add(k as i64).saturating_sub(src_offset);
            if let Ok(u) = usize::try_from(idx)
                && let Some(&s) = src.get(u)
            {
                *d = if s.is_finite() { s } else { 0.0 };
            }
        }
        return out;
    }

    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let cutoff = if ratio > 1.0 { 0.45 / ratio } else { 0.45 };
    let half_src = ((RESAMPLE_HALF_LOBES as f64) * ratio.max(1.0)).ceil() as isize;
    let half_f = half_src as f64;
    let pi = std::f64::consts::PI;

    // Fast path for exact integer decimation (e.g. 48 kHz -> 16 kHz, 96 kHz -> 16 kHz):
    // precompute the symmetric FIR kernel once instead of evaluating trig per sample.
    if src_rate > dst_rate && src_rate.is_multiple_of(dst_rate) {
        let step = (src_rate / dst_rate) as i64;
        let len = (2 * half_src + 1) as usize;
        let mut kernel = vec![0.0f32; len];
        let mut sum = 0.0f64;
        for t in -half_src..=half_src {
            let x = t as f64;
            let win = 0.5 * (1.0 + (pi * x / half_f).cos());
            let sinc = if t == 0 { 2.0 * cutoff } else { (2.0 * pi * cutoff * x).sin() / (pi * x) };
            let w = win * sinc;
            kernel[(t + half_src) as usize] = w as f32;
            sum += w;
        }
        if sum.abs() > 1e-12 {
            let inv = (1.0 / sum) as f32;
            for w in &mut kernel {
                *w *= inv;
            }
        }
        let mut out = vec![0.0f32; dst_len];
        let src_len = src.len() as isize;
        for (k, d) in out.iter_mut().enumerate() {
            let center = dst_start.saturating_add(k as i64).saturating_mul(step).saturating_sub(src_offset) as isize;
            let lo = (-half_src).max(-center);
            let hi = half_src.min(src_len - 1 - center);
            if lo > hi {
                continue;
            }
            let mut acc = 0.0f32;
            for t in lo..=hi {
                let s = src[(center + t) as usize];
                if s.is_finite() {
                    acc += s * kernel[(t + half_src) as usize];
                }
            }
            *d = acc;
        }
        return out;
    }

    // General rational/non-integer rate ratio (e.g. 44.1 kHz -> 16 kHz).
    let mut out = vec![0.0f32; dst_len];
    let src_len = src.len() as isize;
    for (k, d) in out.iter_mut().enumerate() {
        let pos = dst_start.saturating_add(k as i64) as f64 * ratio - src_offset as f64;
        let center = pos.floor() as isize;
        let lo = (center - half_src).max(0);
        let hi = (center + half_src).min(src_len - 1);
        if lo > hi {
            continue;
        }
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for j in lo..=hi {
            let x = j as f64 - pos;
            if x.abs() >= half_f {
                continue;
            }
            let win = 0.5 * (1.0 + (pi * x / half_f).cos());
            let sinc = if x.abs() < 1e-9 { 2.0 * cutoff } else { (2.0 * pi * cutoff * x).sin() / (pi * x) };
            let w = win * sinc;
            let s = src[j as usize];
            if s.is_finite() {
                acc += f64::from(s) * w;
            }
            wsum += w;
        }
        if wsum.abs() > 1e-12 {
            *d = (acc / wsum) as f32;
        }
    }
    out
}

/// Word error rate between a reference and a hypothesis (words compared case-insensitively
/// without punctuation, hyphenated words split): (substitutions + deletions + insertions) / reference words.
pub fn word_error_rate(reference: &str, hypothesis: &str) -> f64 {
    let norm = |s: &str| -> Vec<String> {
        s.split(|c: char| c.is_whitespace() || c == '-').map(filmcraft_project::transcript::normalize_word).filter(|w| !w.is_empty()).collect()
    };
    let (r, h) = (norm(reference), norm(hypothesis));
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    for i in 1..=r.len() {
        let mut cur = vec![i; h.len() + 1];
        for j in 1..=h.len() {
            let sub = prev[j - 1] + usize::from(r[i - 1] != h[j - 1]);
            cur[j] = sub.min(prev[j] + 1).min(cur[j - 1] + 1);
        }
        prev = cur;
    }
    prev[h.len()] as f64 / r.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_project::Word;

    #[test]
    fn sample_ticks_are_exact() {
        assert_eq!(TICKS_PER_SAMPLE * SAMPLE_RATE as i64, TICKS_PER_SECOND);
        assert_eq!(seconds_tick(1.5), Tick(TICKS_PER_SECOND * 3 / 2));
    }

    #[test]
    fn wer_counts_edits() {
        assert_eq!(word_error_rate("the cat sat", "The cat, sat."), 0.0);
        assert!((word_error_rate("the cat sat on the mat", "the cat sat on mat") - 1.0 / 6.0).abs() < 1e-9);
        assert!((word_error_rate("a b", "a x b y") - 1.0).abs() < 1e-9);
    }

    #[test]
    fn fixed_transcriber_trims_and_cancels() {
        let mut t = Transcript::default();
        t.words.push(Word::new("hi", seconds_tick(0.1), seconds_tick(0.3)));
        t.words.push(Word::new("late", seconds_tick(5.0), seconds_tick(5.5)));
        let f = FixedTranscriber { transcript: t, id: "fixed".into() };
        let out = f.transcribe(&vec![0.0; 16_000], &Options::default(), &mut |_, _| true).unwrap();
        assert_eq!(out.words.len(), 1);
        assert_eq!(out.source, "fixed");
        assert_eq!(f.transcribe(&[], &Options::default(), &mut |_, _| false), Err(SpeechError::Cancelled));
    }

    #[test]
    fn downmix_averages() {
        assert_eq!(downmix(&[vec![1.0, 0.0], vec![0.0, 0.0, 9.0]]), vec![0.5, 0.0]);
        // 8-channel polywav with dialogue only on ch 2 preserves full amplitude
        let mut poly = vec![vec![0.0f32; 4]; 8];
        poly[2] = vec![0.8, -0.4, 0.2, 0.0];
        assert_eq!(downmix(&poly), vec![0.8, -0.4, 0.2, 0.0]);
    }

    #[test]
    fn resample_window_mono_blocks_aliasing_and_preserves_speech_band() {
        let sr = 48_000u32;
        let dst = 16_000u32;
        let n_src = sr as usize / 10; // 0.1 s
        let n_dst = dst as usize / 10;
        let two_pi = std::f64::consts::TAU;
        // 1 kHz speech-band tone passes cleanly
        let tone_1k: Vec<f32> = (0..n_src).map(|i| (two_pi * 1_000.0 * i as f64 / f64::from(sr)).sin() as f32).collect();
        let out_1k = resample_window_mono(&tone_1k, 0, sr, 0, n_dst, dst);
        let rms_1k = (out_1k[100..n_dst - 100].iter().map(|&x| f64::from(x * x)).sum::<f64>() / (n_dst - 200) as f64).sqrt();
        assert!((rms_1k - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.02, "1 kHz RMS {rms_1k}");
        // 12 kHz ultrasonic/above-Nyquist tone (would alias to 4 kHz under linear interpolation) is suppressed >40 dB
        let tone_12k: Vec<f32> = (0..n_src).map(|i| (two_pi * 12_000.0 * i as f64 / f64::from(sr)).sin() as f32).collect();
        let out_12k = resample_window_mono(&tone_12k, 0, sr, 0, n_dst, dst);
        let rms_12k = (out_12k[100..n_dst - 100].iter().map(|&x| f64::from(x * x)).sum::<f64>() / (n_dst - 200) as f64).sqrt();
        assert!(rms_12k < 0.005, "12 kHz alias RMS {rms_12k} should be suppressed >40 dB");
    }
}
