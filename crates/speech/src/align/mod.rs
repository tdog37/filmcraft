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
#[cfg(test)]
mod toy;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use filmcraft_project::Word;
use filmcraft_time::Tick;
use rayon::prelude::*;

use crate::{SAMPLE_RATE, SpeechError, TICKS_PER_SAMPLE};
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
        let tree_bytes = read(&dir.join("tree"))?;
        let tree = Tree::read(&mut Reader::new(&tree_bytes)?)?;
        let lda_bytes = read(&dir.join("lda.mat"))?;
        let lda = Reader::new(&lda_bytes)?.matrix()?;
        let spliced = CEPS * (2 * features::SPLICE + 1);
        if lda.rows != gmms.dim || (lda.cols != spliced && lda.cols != spliced + 1) {
            return Err(SpeechError::Model(format!("aligner model: lda.mat is {}×{}, the model wants {} from {spliced}", lda.rows, lda.cols, gmms.dim)));
        }
        let phones_text = String::from_utf8(read(&dir.join("phones.txt"))?).map_err(|_| SpeechError::Model("aligner model: phones.txt is not text".into()))?;
        let phones: std::collections::HashMap<String, usize> = phones_text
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
        let mut settings = decode::Settings::default();
        if let Ok(meta) = std::fs::read(dir.join("meta.json"))
            && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&meta)
        {
            let f = |k: &str| v.get(k).and_then(serde_json::Value::as_f64).map(|x| x as f32);
            settings.silence_probability = f("silence_probability").unwrap_or(settings.silence_probability);
            settings.initial_silence_probability = f("initial_silence_probability").unwrap_or(settings.initial_silence_probability);
            settings.final_silence_correction = f("final_silence_correction").unwrap_or(settings.final_silence_correction);
            settings.final_non_silence_correction = f("final_non_silence_correction").unwrap_or(settings.final_non_silence_correction);
        }
        Ok(Self { transitions, gmms, tree, lda, lexicon, silence, noise, settings, mfcc: Mfcc::new() })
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
        let secs = |t: Tick| t.0 as f64 / (TICKS_PER_SAMPLE as f64 * SAMPLE_RATE as f64);
        let groups = pieces(&sayable.iter().map(|&i| (secs(words[i].start), secs(words[i].end))).collect::<Vec<_>>());
        let total = Mfcc::frames(audio.len());
        // each piece's frames: [first, last)
        let mut bounds = Vec::with_capacity(groups.len());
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
            let frame = |s: f64| ((s * 100.0).round().max(0.0) as usize).min(total);
            bounds.push((frame(lo), frame(hi)));
        }
        report.pieces = groups.len();
        let mut ceps = self.mfcc.compute(audio, 1.0, 0x5EED);
        let inside: Vec<[f32; CEPS]> = bounds.iter().flat_map(|&(a, b)| ceps[a..b].iter().copied()).collect();
        let all = ceps.clone();
        features::normalise_mean(&mut ceps, if inside.is_empty() { &all } else { &inside });
        let model = decode::Model { transitions: &self.transitions, tree: &self.tree, gmms: &self.gmms, silence: self.silence };
        let results: Vec<Option<Vec<(usize, usize)>>> = groups
            .par_iter()
            .zip(&bounds)
            .map(|(g, &(a, b))| {
                if b <= a {
                    return None;
                }
                let frames = features::project(&ceps[a..b], &self.lda);
                let ws: Vec<&[Pron]> = sayable[g.clone()].iter().flat_map(|&i| tokens[i].iter().copied()).collect();
                decode::align(&model, &self.settings, &ws, &frames)
            })
            .collect();
        let tick = |frame: usize| Tick((frame * SHIFT) as i64 * TICKS_PER_SAMPLE);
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
                words[i].start = tick(a + first);
                words[i].end = tick(a + last + 1);
                report.placed += 1;
            }
        }
        report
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

fn split_long(words: &[(f64, f64)], r: std::ops::Range<usize>, out: &mut Vec<std::ops::Range<usize>>) {
    if r.is_empty() {
        return;
    }
    if r.len() < 2 || words[r.end - 1].1 - words[r.start].0 <= MAX_PIECE {
        out.push(r);
        return;
    }
    let cut = (r.start + 1..r.end).max_by(|&x, &y| (words[x].0 - words[x - 1].1).total_cmp(&(words[y].0 - words[y - 1].1))).unwrap_or(r.start + 1);
    split_long(words, r.start..cut, out);
    split_long(words, cut..r.end, out);
}

/// The aligner in `dir`, loaded once per directory for the life of the program.
pub fn load_cached(dir: &Path) -> Result<Arc<Aligner>, SpeechError> {
    static CACHE: OnceLock<Mutex<Vec<(PathBuf, Arc<Aligner>)>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let mut c = cache.lock().map_err(|_| SpeechError::Model("aligner cache poisoned".into()))?;
    if let Some((_, a)) = c.iter().find(|(d, _)| d == dir) {
        return Ok(a.clone());
    }
    let a = Arc::new(Aligner::load(dir, None)?);
    c.push((dir.to_path_buf(), a.clone()));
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
    }
}
