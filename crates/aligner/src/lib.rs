//! Forced alignment: re-timing the words a recogniser heard against the audio.
//!
//! Whisper's word times come from its cross-attention and run early at the ends of words. This
//! module times the same words again with a classical acoustic model, the way a forced aligner
//! does: the words are known, so only where each one starts and ends is searched for. It reads
//! a GMM-HMM triphone model in Kaldi's format with the Montreal Forced Aligner's dictionary
//! format, such as MFA's `english_us_arpa` 3.0 acoustic model (CC BY 4.0) and its dictionary,
//! and follows that aligner's single pass without speaker adaptation:
//!
//! 1. The words are cut into pieces at the middle of every pause of at least 0.3 s between
//!    them, and a piece longer than 20 s is cut again at its longest pause.
//! 2. Features ([`features`]): 13 MFCCs every 10 ms, mean-normalised over the clip's pieces,
//!    spliced ±3 frames and projected by the model's `lda.mat`.
//! 3. Each piece is aligned on its own ([`decode`]): its words in order, every pronunciation of
//!    each, optional silence around them, context-dependent phone HMMs, beam-pruned Viterbi.
//! 4. A word takes the frames of its phones: it starts where its first phone starts and ends
//!    where its last phone ends (10 ms steps). Words of a piece that cannot be aligned keep the
//!    times they had.
//!
//! The model directory holds `final.alimdl` (the speaker-independent model; `final.mdl` when
//! that is missing), `tree`, `lda.mat`, `phones.txt`, optionally `meta.json` (its silence
//! probabilities are used) and one `*.dict` dictionary. Nothing is bundled: the files are the
//! user's to fetch, under their own licences.

pub mod decode;
pub mod features;
pub mod kaldi;
pub mod lexicon;
#[cfg(any(test, feature = "test-util"))]
pub mod toy;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use filmcraft_project::Word;
use filmcraft_time::Tick;
use rayon::prelude::*;

use craft_asr::transcribe::{SAMPLE_RATE, SpeechError, TICKS_PER_SAMPLE, sample_tick};
use features::{CEPS, Mfcc, SHIFT};
use kaldi::{Gmms, Matrix, Reader, TransitionModel, Tree};
use lexicon::{Lexicon, Pron};

/// Pauses at least this long between words separate pieces.
const PIECE_PAUSE: f64 = 0.3;
/// A piece longer than this is cut again at its longest pause.
const MAX_PIECE: f64 = 20.0;
/// At most this much audio is kept before a piece's first word and after its last.
const MARGIN: f64 = 1.0;

/// A loaded aligner.
pub struct Aligner {
    transitions: TransitionModel,
    gmms: Gmms,
    tree: Tree,
    lda: Matrix,
    lexicon: Lexicon,
    silence: usize,
    noise: Pron,
    settings: decode::Settings,
    mfcc: Mfcc,
}

/// What an alignment did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// Words given new times.
    pub placed: usize,
    /// Words that kept the times they had (punctuation only, or in a piece that failed).
    pub kept: usize,
    /// Words not in the dictionary (aligned as spoken noise).
    pub unknown: usize,
    pub pieces: usize,
    pub failed_pieces: usize,
}

fn read(path: &Path) -> Result<Vec<u8>, SpeechError> {
    std::fs::read(path).map_err(|e| SpeechError::Model(format!("aligner model: {}: {e}", path.display())))
}

impl Aligner {
    /// Load the model in `dir` (see the module docs), with the dictionary `dict` or the one
    /// `*.dict` file in `dir`.
    pub fn load(dir: &Path, dict: Option<&Path>) -> Result<Self, SpeechError> {
        let model = ["final.alimdl", "final.mdl"]
            .iter()
            .map(|f| dir.join(f))
            .find(|p| p.exists())
            .ok_or_else(|| SpeechError::Model(format!("no aligner model (final.alimdl or final.mdl) in {}", dir.display())))?;
        Self::load_files(&model, dir, dict)
    }

    /// Load with an explicit model file (`final.mdl` or `final.alimdl`).
    pub fn load_files(model: &Path, dir: &Path, dict: Option<&Path>) -> Result<Self, SpeechError> {
        let bytes = read(model)?;
        let mut r = Reader::new(&bytes)?;
        let transitions = TransitionModel::read(&mut r)?;
        let gmms = Gmms::read(&mut r)?;
        transitions.validate_pdfs(gmms.num_pdfs())?;
        let tree_bytes = read(&dir.join("tree"))?;
        let tree = Tree::read(&mut Reader::new(&tree_bytes)?)?;
        tree.validate_pdfs(gmms.num_pdfs())?;
        let lda_bytes = read(&dir.join("lda.mat"))?;
        let lda = Reader::new(&lda_bytes)?.matrix()?;
        let spliced = CEPS * (2 * features::SPLICE + 1);
        if lda.rows != gmms.dim || (lda.cols != spliced && lda.cols != spliced + 1) {
            return Err(SpeechError::Model(format!("aligner model: lda.mat is {}×{}, the model wants {} from {spliced}", lda.rows, lda.cols, gmms.dim)));
        }
        let phones_text = String::from_utf8(read(&dir.join("phones.txt"))?).map_err(|_| SpeechError::Model("aligner model: phones.txt is not text".into()))?;
        let phones: HashMap<String, usize> = phones_text
            .lines()
            .filter_map(|l| l.split_whitespace().collect::<Vec<_>>().get(..2).and_then(|v| Some((v[0].to_string(), v[1].parse().ok()?))))
            .collect();
        let phone = |name: &str| phones.get(name).copied();
        let silence = phone("sil").ok_or_else(|| SpeechError::Model("aligner model: no `sil` phone".into()))?;
        let noise = Pron { phones: vec![phone("spn").unwrap_or(silence)], log_prob: 0.0, silence_after: None, silence_before: 1.0, non_silence_before: 1.0 };
        let dict = match dict {
            Some(d) => d.to_path_buf(),
            None => find_dict(dir)?,
        };
        let text = String::from_utf8_lossy(&read(&dict)?).into_owned();
        let lexicon = Lexicon::parse(&text, &phone)?;
        let settings = load_meta_settings(dir)?;
        Ok(Self { transitions, gmms, tree, lda, lexicon, silence, noise, settings, mfcc: Mfcc::new() })
    }

    /// Fraction of sayable words found in the dictionary (`1.0` when there are no sayable words).
    pub fn dictionary_hit_rate(&self, words: &[Word]) -> f32 {
        let (mut known, mut total) = (0usize, 0usize);
        for w in words {
            let toks = self.lexicon.tokens(&w.text);
            if toks.is_empty() {
                continue;
            }
            total += 1;
            if toks.iter().all(Option::is_some) {
                known += 1;
            }
        }
        if total == 0 { 1.0 } else { known as f32 / total as f32 }
    }

    pub fn settings_mut(&mut self) -> &mut decode::Settings {
        &mut self.settings
    }

    pub fn lexicon(&self) -> &Lexicon {
        &self.lexicon
    }

    /// Re-time `words` (in time order, times relative to the first sample of `audio`, mono
    /// 16 kHz). Text, speakers and everything else stay as they are.
    pub fn align(&self, audio: &[f32], words: &mut [Word]) -> Report {
        let mut report = Report::default();
        // each word's dictionary words, as pronunciations
        let tokens: Vec<Vec<&[Pron]>> = words
            .iter()
            .map(|w| {
                self.lexicon
                    .tokens(&w.text)
                    .into_iter()
                    .map(|t| {
                        t.and_then(|t| self.lexicon.get(&t)).unwrap_or_else(|| {
                            report.unknown += 1;
                            std::slice::from_ref(&self.noise)
                        })
                    })
                    .collect()
            })
            .collect();
        let sayable: Vec<usize> = (0..words.len()).filter(|&i| !tokens[i].is_empty()).collect();
        report.kept = words.len() - sayable.len();
        if sayable.is_empty() || audio.is_empty() {
            return report;
        }
        let secs = |t: Tick| t.0 as f64 / (TICKS_PER_SAMPLE as f64 * SAMPLE_RATE as f64);
        let groups = pieces(&sayable.iter().map(|&i| (secs(words[i].start), secs(words[i].end))).collect::<Vec<_>>());
        let total = Mfcc::frames(audio.len());
        let frame = |s: f64| ((s * 100.0).round().max(0.0) as usize).min(total);
        // each piece's frames: [first, last) (clamped so a <= b even on unsorted/inverted words)
        let mut bounds = Vec::with_capacity(groups.len());
        let mut speech_spans = Vec::with_capacity(groups.len());
        for (k, g) in groups.iter().enumerate() {
            let first = &words[sayable[g.start]];
            let last = &words[sayable[g.end - 1]];
            let lo = match k.checked_sub(1).map(|p| &words[sayable[groups[p].end - 1]]) {
                Some(prev) => ((secs(prev.end) + secs(first.start)) / 2.0).max(secs(first.start) - MARGIN),
                None => secs(first.start) - MARGIN,
            };
            let hi = match groups.get(k + 1).map(|n| &words[sayable[n.start]]) {
                Some(next) => ((secs(last.end) + secs(next.start)) / 2.0).min(secs(last.end) + MARGIN),
                None => secs(last.end) + MARGIN,
            };
            let a = frame(lo);
            let b = frame(hi).max(a);
            bounds.push((a, b));
            let sa = frame(secs(first.start));
            let sb = frame(secs(last.end)).max(sa);
            speech_spans.push((sa, sb));
        }
        report.pieces = groups.len();
        let ceps = self.mfcc.compute(audio, 1.0, 0x5EED);
        let global_mean =
            features::mean_over_ranges(&ceps, &speech_spans).or_else(|| features::mean_over_ranges(&ceps, &[(0, ceps.len())])).unwrap_or([0.0; CEPS]);
        let speaker_means = speaker_cmvn_means(&ceps, words, &sayable, &groups, &speech_spans);
        let model = decode::Model { transitions: &self.transitions, tree: &self.tree, gmms: &self.gmms, silence: self.silence };
        let results: Vec<Option<Vec<(usize, usize)>>> = groups
            .par_iter()
            .zip(&bounds)
            .map(|(g, &(a, b))| {
                if b <= a {
                    return None;
                }
                let mean = piece_speaker(words, &sayable[g.clone()]).and_then(|sp| speaker_means.get(&sp)).unwrap_or(&global_mean);
                let frames = features::project_range(&ceps, a..b, mean, &self.lda);
                let ws: Vec<&[Pron]> = sayable[g.clone()].iter().flat_map(|&i| tokens[i].iter().copied()).collect();
                decode::align_flat(&model, &self.settings, &ws, &frames, self.lda.rows)
            })
            .collect();
        let max_tick = sample_tick(audio.len() as i64);
        let tick = |frame: usize| Tick((frame * SHIFT) as i64 * TICKS_PER_SAMPLE).min(max_tick);
        let mut aligned = vec![false; words.len()];
        for ((g, &(a, _)), res) in groups.iter().zip(&bounds).zip(results) {
            let Some(spans) = res else {
                report.failed_pieces += 1;
                report.kept += g.len();
                continue;
            };
            let mut t = 0;
            for &i in &sayable[g.clone()] {
                let n = tokens[i].len();
                let (first, last) = (spans[t].0, spans[t + n - 1].1);
                t += n;
                let s = tick(a + first);
                let e = tick(a + last + 1).max(s);
                words[i].start = s;
                words[i].end = e;
                aligned[i] = true;
                report.placed += 1;
            }
        }
        reanchor_unsayable(words, &tokens, &aligned, max_tick);
        report
    }
}

/// Validate `meta.json` feature compatibility and read silence probabilities when present.
fn load_meta_settings(dir: &Path) -> Result<decode::Settings, SpeechError> {
    let mut settings = decode::Settings::default();
    let Ok(meta) = std::fs::read(dir.join("meta.json")) else {
        return Ok(settings);
    };
    let v: serde_json::Value = serde_json::from_slice(&meta).map_err(|e| SpeechError::Model(format!("aligner meta.json: {e}")))?;
    if v.get("position_dependent_phones").and_then(serde_json::Value::as_bool) == Some(true) {
        return Err(SpeechError::Model("aligner model uses position-dependent phones, which are not supported".into()));
    }
    if let Some(feats) = v.get("features").and_then(serde_json::Value::as_object) {
        if feats.get("use_energy").and_then(serde_json::Value::as_bool) == Some(true) {
            return Err(SpeechError::Model("aligner model uses MFCC energy (use_energy=true), which is not supported".into()));
        }
        if feats.get("use_pitch").and_then(serde_json::Value::as_bool) == Some(true) {
            return Err(SpeechError::Model("aligner model uses pitch features (use_pitch=true), which is not supported".into()));
        }
        if let Some(shift) = feats.get("frame_shift").and_then(serde_json::Value::as_f64)
            && (shift - 10.0).abs() > 0.5
        {
            return Err(SpeechError::Model(format!("aligner model uses {shift} ms frame shift (expected 10 ms)")));
        }
    }
    let prob = |k: &str, d: f32| v.get(k).and_then(serde_json::Value::as_f64).map(|x| x as f32).filter(|x| x.is_finite() && *x > 0.0 && *x < 1.0).unwrap_or(d);
    let corr = |k: &str, d: f32| v.get(k).and_then(serde_json::Value::as_f64).map(|x| x as f32).filter(|x| x.is_finite() && *x > 0.0).unwrap_or(d);
    settings.silence_probability = prob("silence_probability", settings.silence_probability);
    settings.initial_silence_probability = prob("initial_silence_probability", settings.initial_silence_probability);
    settings.final_silence_correction = corr("final_silence_correction", settings.final_silence_correction);
    settings.final_non_silence_correction = corr("final_non_silence_correction", settings.final_non_silence_correction);
    Ok(settings)
}

/// Majority speaker id of a piece, if any word in it carries a speaker label.
fn piece_speaker(words: &[Word], indices: &[usize]) -> Option<u32> {
    let mut counts: HashMap<u32, usize> = HashMap::new();
    for &i in indices {
        if let Some(sp) = words[i].speaker {
            *counts.entry(sp).or_default() += 1;
        }
    }
    counts.into_iter().max_by_key(|&(_, c)| c).map(|(sp, _)| sp)
}

/// Per-speaker CMVN means over each speaker's speech spans (when ≥ 2 speakers are present and a
/// speaker has at least 0.5 s of frames).
fn speaker_cmvn_means(
    ceps: &[[f32; CEPS]],
    words: &[Word],
    sayable: &[usize],
    groups: &[std::ops::Range<usize>],
    speech_spans: &[(usize, usize)],
) -> HashMap<u32, [f32; CEPS]> {
    let mut by_speaker: HashMap<u32, Vec<(usize, usize)>> = HashMap::new();
    for (g, &span) in groups.iter().zip(speech_spans) {
        if let Some(sp) = piece_speaker(words, &sayable[g.clone()]) {
            by_speaker.entry(sp).or_default().push(span);
        }
    }
    if by_speaker.len() < 2 {
        return HashMap::new();
    }
    let mut means = HashMap::new();
    for (sp, spans) in by_speaker {
        let frames: usize = spans.iter().map(|&(a, b)| b.saturating_sub(a)).sum();
        if frames >= 50
            && let Some(mean) = features::mean_over_ranges(ceps, &spans)
        {
            means.insert(sp, mean);
        }
    }
    means
}

/// Keep non-sayable tokens (punctuation-only) inside the gap between their aligned neighbours so
/// `Transcript::normalize()` never reorders them or truncates an aligned word.
fn reanchor_unsayable(words: &mut [Word], tokens: &[Vec<&[Pron]>], aligned: &[bool], max_tick: Tick) {
    for i in 0..words.len() {
        if !tokens[i].is_empty() {
            continue;
        }
        let prev_end = (0..i).rev().find(|&j| aligned[j]).map(|j| words[j].end);
        let next_start = (i + 1..words.len()).find(|&j| aligned[j]).map(|j| words[j].start);
        let lo = prev_end.unwrap_or(Tick::ZERO);
        let hi = next_start.unwrap_or(max_tick).max(lo);
        let w = &mut words[i];
        if w.start < lo || w.end > hi {
            let dur = (w.end - w.start).max(Tick::ZERO);
            let s = w.start.clamp(lo, hi);
            let e = (s + dur).min(hi).max(s);
            w.start = s;
            w.end = e;
        }
    }
}

fn find_dict(dir: &Path) -> Result<PathBuf, SpeechError> {
    let mut found: Vec<PathBuf> =
        std::fs::read_dir(dir)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "dict")).collect();
    found.sort();
    found.into_iter().next().ok_or_else(|| SpeechError::Model(format!("no aligner dictionary (*.dict) in {}", dir.display())))
}

/// The pieces of a run of words (start and end seconds): ranges of word indices, cut at the
/// middle of every pause of at least [`PIECE_PAUSE`], and a piece longer than [`MAX_PIECE`] cut
/// again at its longest pause.
fn pieces(words: &[(f64, f64)]) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut a = 0;
    for i in 1..=words.len() {
        if i == words.len() || words[i].0 - words[i - 1].1 >= PIECE_PAUSE {
            split_long(words, a..i, &mut out);
            a = i;
        }
    }
    out
}

fn split_long(words: &[(f64, f64)], initial: std::ops::Range<usize>, out: &mut Vec<std::ops::Range<usize>>) {
    let mut stack = vec![initial];
    while let Some(r) = stack.pop() {
        if r.is_empty() {
            continue;
        }
        if r.len() < 2 || words[r.end - 1].1 - words[r.start].0 <= MAX_PIECE {
            out.push(r);
            continue;
        }
        // Cut at the widest internal gap, breaking ties toward the midpoint so contiguous
        // transcripts split evenly instead of peeling off 1-word pieces.
        let mid = (r.start + r.end) / 2;
        let cut = (r.start + 1..r.end)
            .max_by(|&x, &y| {
                let gx = (words[x].0 - words[x - 1].1).max(0.0);
                let gy = (words[y].0 - words[y - 1].1).max(0.0);
                gx.total_cmp(&gy).then_with(|| y.abs_diff(mid).cmp(&x.abs_diff(mid)))
            })
            .unwrap_or(mid.max(r.start + 1));
        stack.push(cut..r.end);
        stack.push(r.start..cut);
    }
}

type CacheKey = (PathBuf, Option<SystemTime>);

/// The aligner in `dir`, loaded once per `(canonical dir, dict mtime)` for the life of the program.
pub fn load_cached(dir: &Path) -> Result<Arc<Aligner>, SpeechError> {
    static CACHE: OnceLock<Mutex<Vec<(CacheKey, Arc<Aligner>)>>> = OnceLock::new();
    let canonical = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let dict_mtime = find_dict(&canonical).ok().and_then(|p| std::fs::metadata(p).ok()).and_then(|m| m.modified().ok());
    let key = (canonical.clone(), dict_mtime);
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let c = cache.lock().map_err(|_| SpeechError::Model("aligner cache poisoned".into()))?;
        if let Some((_, a)) = c.iter().find(|(k, _)| *k == key) {
            return Ok(a.clone());
        }
    }
    let a = Arc::new(Aligner::load(&canonical, None)?);
    let mut c = cache.lock().map_err(|_| SpeechError::Model("aligner cache poisoned".into()))?;
    if let Some((_, existing)) = c.iter().find(|(k, _)| *k == key) {
        return Ok(existing.clone());
    }
    c.retain(|((p, _), _)| p != &canonical);
    c.push((key, a.clone()));
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_are_cut_at_pauses_and_long_runs_at_their_longest_pause() {
        let w = [(0.0, 0.5), (0.6, 1.0), (1.5, 2.0), (2.05, 2.5)];
        assert_eq!(pieces(&w), [0..2, 2..4]);
        // 30 s without a 0.3 s pause: cut once, at the longest gap
        let long: Vec<(f64, f64)> =
            (0..60).map(|i| (i as f64 * 0.5 + if i >= 40 { 0.2 } else { 0.0 }, i as f64 * 0.5 + 0.45 + if i >= 40 { 0.2 } else { 0.0 })).collect();
        assert_eq!(pieces(&long), [0..40, 40..60]);
        // 30 s of contiguous words (zero gaps): splits evenly near midpoint, not 1-word pieces
        let contiguous: Vec<(f64, f64)> = (0..60).map(|i| (i as f64 * 0.5, (i + 1) as f64 * 0.5)).collect();
        let ps = pieces(&contiguous);
        assert_eq!(ps, [0..30, 30..60]);
    }
}
