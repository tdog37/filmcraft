//! A toy model and its audio, generated in code, for tests: two "words", `aa` (a low chord) and
//! `bb` (a high tone), each one phone, between stretches of near-silence. The model is written
//! in the same binary format as a real one, with one Gaussian per phone fitted to the
//! generated sounds, so tests run the whole aligner without any downloaded files.

use std::path::Path;

use super::features::{self, CEPS, Mfcc, SPLICE};
use super::kaldi::Matrix;

/// What the toy audio says: (word, start s, end s).
pub const SAID: [(&str, f64, f64); 3] = [("aa", 0.50, 0.90), ("bb", 0.90, 1.20), ("aa", 1.60, 1.90)];
/// Length of the toy audio in seconds.
pub const LENGTH: f64 = 2.40;

fn sound(word: Option<&str>, i: usize) -> f32 {
    let t = i as f32 / 16_000.0;
    // a little deterministic noise everywhere, so silence is not digital silence
    let noise = (((i as u64).wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407) >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.002;
    noise
        + match word {
            Some("aa") => 0.25 * (std::f32::consts::TAU * 220.0 * t).sin() + 0.15 * (std::f32::consts::TAU * 440.0 * t).sin(),
            Some(_) => 0.2 * (std::f32::consts::TAU * 3_000.0 * t).sin(),
            None => 0.0,
        }
}

/// The toy audio (mono 16 kHz).
pub fn audio() -> Vec<f32> {
    let n = (LENGTH * 16_000.0) as usize;
    (0..n)
        .map(|i| {
            let s = i as f64 / 16_000.0;
            sound(SAID.iter().find(|(_, a, b)| s >= *a && s < *b).map(|(w, ..)| *w), i)
        })
        .collect()
}

fn int(f: &mut Vec<u8>, v: i32) {
    f.push(4);
    f.extend(v.to_le_bytes());
}

fn token(f: &mut Vec<u8>, t: &str) {
    f.extend(t.as_bytes());
    f.push(b' ');
}

fn floats(f: &mut Vec<u8>, v: &[f32]) {
    for x in v {
        f.extend(x.to_le_bytes());
    }
}

fn vector(f: &mut Vec<u8>, v: &[f32]) {
    token(f, "FV");
    int(f, v.len() as i32);
    floats(f, v);
}

fn matrix(f: &mut Vec<u8>, m: &Matrix) {
    token(f, "FM");
    int(f, m.rows as i32);
    int(f, m.cols as i32);
    floats(f, &m.data);
}

/// Write the toy model to `dir`: phones `sil` (1), `spn` (2), `AA` (3), `BB` (4), each a
/// three-state left-to-right HMM with one pdf, a context-free tree, an LDA that keeps the
/// centre frame's 13 coefficients, and a dictionary with `aa` and `bb`.
pub fn write_model(dir: &Path) -> std::io::Result<()> {
    let mfcc = Mfcc::new();
    let audio = audio();
    let mut ceps = mfcc.compute(&audio, 1.0, 0x5EED);
    let all = ceps.clone();
    features::normalise_mean(&mut ceps, &all);
    // the LDA: the centre frame of the splice, unchanged
    let width = CEPS * (2 * SPLICE + 1);
    let mut lda = Matrix { rows: CEPS, cols: width, data: vec![0.0; CEPS * width] };
    for k in 0..CEPS {
        lda.data[k * width + SPLICE * CEPS + k] = 1.0;
    }
    // one Gaussian per phone from the frames well inside its sounds
    let frames_of = |word: Option<&str>| -> Vec<[f32; CEPS]> {
        (0..ceps.len())
            .filter(|&t| {
                let s = t as f64 / 100.0 + 0.005;
                let here = SAID.iter().find(|(_, a, b)| s >= *a - 0.03 && s < *b + 0.03).map(|(w, ..)| *w);
                let inner = SAID.iter().find(|(_, a, b)| s >= *a + 0.03 && s < *b - 0.03).map(|(w, ..)| *w);
                match word {
                    None => here.is_none(),
                    Some(w) => inner == Some(w),
                }
            })
            .map(|t| ceps[t])
            .collect()
    };
    let gauss = |frames: &[[f32; CEPS]]| -> (Vec<f32>, Vec<f32>) {
        let n = frames.len().max(1) as f32;
        let mean: Vec<f32> = (0..CEPS).map(|k| frames.iter().map(|f| f[k]).sum::<f32>() / n).collect();
        let var: Vec<f32> = (0..CEPS).map(|k| (frames.iter().map(|f| (f[k] - mean[k]).powi(2)).sum::<f32>() / n).max(1.0)).collect();
        (mean, var)
    };
    let sil = gauss(&frames_of(None));
    let pdfs = [sil.clone(), sil, gauss(&frames_of(Some("aa"))), gauss(&frames_of(Some("bb")))];

    let mut m = b"\0B".to_vec();
    token(&mut m, "<TransitionModel>");
    token(&mut m, "<Topology>");
    m.push(4);
    m.extend(4i32.to_le_bytes());
    for p in 1..=4i32 {
        m.extend(p.to_le_bytes());
    }
    m.push(4);
    m.extend(5i32.to_le_bytes());
    for v in [-1i32, 0, 0, 0, 0] {
        m.extend(v.to_le_bytes());
    }
    int(&mut m, 1);
    int(&mut m, 4);
    for s in 0..3 {
        int(&mut m, s);
        int(&mut m, 2);
        for to in [s, s + 1] {
            int(&mut m, to);
            m.push(4);
            m.extend(0.5f32.to_le_bytes());
        }
    }
    int(&mut m, -1);
    int(&mut m, 0);
    token(&mut m, "</Topology>");
    token(&mut m, "<Triples>");
    int(&mut m, 12);
    for p in 1..=4 {
        for h in 0..3 {
            int(&mut m, p);
            int(&mut m, h);
            int(&mut m, p - 1);
        }
    }
    token(&mut m, "</Triples>");
    token(&mut m, "<LogProbs>");
    let mut lp = vec![0.5f32.ln(); 25];
    lp[0] = 0.0;
    vector(&mut m, &lp);
    token(&mut m, "</LogProbs>");
    token(&mut m, "</TransitionModel>");
    token(&mut m, "<DIMENSION>");
    int(&mut m, CEPS as i32);
    token(&mut m, "<NUMPDFS>");
    int(&mut m, 4);
    for (mean, var) in &pdfs {
        let gconst = -0.5
            * (CEPS as f32 * std::f32::consts::TAU.ln() + var.iter().map(|v| v.ln()).sum::<f32>() + mean.iter().zip(var).map(|(m, v)| m * m / v).sum::<f32>());
        token(&mut m, "<DiagGMM>");
        token(&mut m, "<GCONSTS>");
        vector(&mut m, &[gconst]);
        token(&mut m, "<WEIGHTS>");
        vector(&mut m, &[1.0]);
        token(&mut m, "<MEANS_INVVARS>");
        matrix(&mut m, &Matrix { rows: 1, cols: CEPS, data: mean.iter().zip(var).map(|(m, v)| m / v).collect() });
        token(&mut m, "<INV_VARS>");
        matrix(&mut m, &Matrix { rows: 1, cols: CEPS, data: var.iter().map(|v| 1.0 / v).collect() });
        token(&mut m, "</DiagGMM>");
    }
    std::fs::write(dir.join("final.alimdl"), m)?;

    let mut t = b"\0B".to_vec();
    token(&mut t, "ContextDependency");
    int(&mut t, 1);
    int(&mut t, 0);
    token(&mut t, "ToPdf");
    token(&mut t, "TE");
    int(&mut t, 0);
    t.push(0xFC);
    t.extend(5u32.to_le_bytes());
    token(&mut t, "(");
    token(&mut t, "NULL");
    for pdf in 0..4 {
        token(&mut t, "CE");
        int(&mut t, pdf);
    }
    token(&mut t, ")");
    token(&mut t, "EndContextDependency");
    std::fs::write(dir.join("tree"), t)?;

    let mut l = b"\0B".to_vec();
    matrix(&mut l, &lda);
    std::fs::write(dir.join("lda.mat"), l)?;
    std::fs::write(dir.join("phones.txt"), "<eps> 0\nsil 1\nspn 2\nAA 3\nBB 4\n")?;
    std::fs::write(dir.join("toy.dict"), "aa\t1.0\t0.5\t1.0\t1.0\tAA\nbb\tBB\n")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Aligner;
    use craft_asr::transcribe::{SpeechError, sample_tick, seconds_tick};
    use filmcraft_project::Word;

    #[test]
    fn words_timed_wrongly_are_moved_to_where_they_are_said() {
        let dir = tempfile::tempdir().unwrap();
        write_model(dir.path()).unwrap();
        let a = Aligner::load(dir.path(), None).unwrap();
        // the recogniser's times: starts early, ends early, as attention alignment gives them
        let mut words: Vec<Word> =
            [("Aa,", 0.44, 0.80), ("bb", 0.80, 1.05), ("aa.", 1.55, 1.78)].iter().map(|&(w, s, e)| Word::new(w, seconds_tick(s), seconds_tick(e))).collect();
        let r = a.align(&audio(), &mut words);
        assert_eq!((r.placed, r.kept, r.pieces, r.failed_pieces), (3, 0, 2, 0), "{r:?}");
        for (w, (_, s, e)) in words.iter().zip(SAID) {
            let secs = |t: filmcraft_time::Tick| t.0 as f64 / filmcraft_time::TICKS_PER_SECOND as f64;
            assert!((secs(w.start) - s).abs() <= 0.02 && (secs(w.end) - e).abs() <= 0.02, "{} {:.3}–{:.3}, said {s}–{e}", w.text, secs(w.start), secs(w.end));
        }
        assert_eq!(words[0].text, "Aa,", "the text stays as it was");
    }

    #[test]
    fn words_not_in_the_dictionary_are_aligned_as_noise_and_a_word_without_letters_keeps_its_times() {
        let dir = tempfile::tempdir().unwrap();
        write_model(dir.path()).unwrap();
        let a = Aligner::load(dir.path(), None).unwrap();
        let mut words: Vec<Word> = [("aa", 0.44, 0.80), ("zz", 0.80, 1.05), ("—", 1.05, 1.06), ("aa", 1.55, 1.78)]
            .iter()
            .map(|&(w, s, e)| Word::new(w, seconds_tick(s), seconds_tick(e)))
            .collect();
        let r = a.align(&audio(), &mut words);
        assert_eq!((r.placed, r.kept, r.unknown), (3, 1, 1), "{r:?}");
        // "zz" moved across 1.05..1.06, so "—" was re-anchored into the gap after "zz"
        // and normalizing the transcript must keep "zz"'s full aligned span intact.
        assert!(words[2].start >= words[1].end && words[2].end <= words[3].start, "{:?}", words);
        let mut tr = filmcraft_project::Transcript { words: words.clone(), ..Default::default() };
        tr.normalize();
        assert_eq!(tr.words[1].text, "zz");
        assert_eq!(tr.words[1].end, words[1].end);
    }

    #[test]
    fn nan_samples_and_inverted_word_bounds_never_panic_or_corrupt() {
        let dir = tempfile::tempdir().unwrap();
        write_model(dir.path()).unwrap();
        let a = Aligner::load(dir.path(), None).unwrap();
        let mut sig = audio();
        sig[100] = f32::NAN;
        sig[200] = f32::INFINITY;
        // Inverted word bounds + NaN/Inf samples: must not panic and must produce finite aligned bounds.
        let mut words = vec![Word::new("aa", seconds_tick(0.80), seconds_tick(0.44)), Word::new("bb", seconds_tick(0.85), seconds_tick(1.10))];
        let r = a.align(&sig, &mut words);
        assert!(r.placed + r.kept == words.len());
        let max_tick = sample_tick(sig.len() as i64);
        for w in &words {
            assert!(w.start <= max_tick && w.end <= max_tick);
        }
    }

    #[test]
    fn incompatible_meta_json_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        write_model(dir.path()).unwrap();
        std::fs::write(dir.path().join("meta.json"), r#"{"position_dependent_phones": true}"#).unwrap();
        assert!(Aligner::load(dir.path(), None).is_err());
        std::fs::write(dir.path().join("meta.json"), r#"{"features": {"use_energy": true}}"#).unwrap();
        assert!(Aligner::load(dir.path(), None).is_err());
    }

    #[test]
    fn a_missing_model_is_reported() {
        let dir = tempfile::tempdir().unwrap();
        assert!(matches!(Aligner::load(dir.path(), None), Err(SpeechError::Model(e)) if e.starts_with("no aligner")));
        write_model(dir.path()).unwrap();
        std::fs::remove_file(dir.path().join("toy.dict")).unwrap();
        assert!(matches!(Aligner::load(dir.path(), None), Err(SpeechError::Model(e)) if e.starts_with("no aligner")));
    }
}
