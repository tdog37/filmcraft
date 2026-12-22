//! Re-time words against their audio with the forced aligner, for measuring it.
//!
//! ```text
//! cargo run --release -p filmcraft-aligner --example align -- <model dir> <in.json> <out.json> [final.mdl]
//! cargo run --release -p filmcraft-aligner --example align -- --mfcc <file.wav>
//! ```
//!
//! `in.json` maps an id to `{"wav": path, "words": [[text, start s, end s], …]}` (16 kHz,
//! 16-bit mono PCM WAV); `out.json` maps each id to its re-timed words in the same form.
//! `--mfcc` prints the 13 MFCCs of each frame (no dither), to compare the front end.

use std::collections::BTreeMap;
use std::path::Path;

use filmcraft_project::Word;
use filmcraft_aligner::{Aligner, features::Mfcc};
use craft_asr::transcribe::seconds_tick;
use serde_json::{Value, json};

fn wav(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        panic!("{path}: not a RIFF/WAVE file");
    }
    let mut fmt_ok = false;
    let mut o = 12usize;
    while let Some(hdr) = o.checked_add(8).and_then(|e| b.get(o..e)) {
        let id = &hdr[..4];
        let len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let data_start = o + 8;
        let data_end = data_start.saturating_add(len).min(b.len());
        if id == b"fmt " && data_end - data_start >= 16 {
            let f = &b[data_start..data_end];
            let tag = u16::from_le_bytes([f[0], f[1]]);
            let ch = u16::from_le_bytes([f[2], f[3]]);
            let sr = u32::from_le_bytes([f[4], f[5], f[6], f[7]]);
            let bits = u16::from_le_bytes([f[14], f[15]]);
            if tag != 1 || ch != 1 || sr != 16_000 || bits != 16 {
                panic!("{path}: expected 16 kHz mono 16-bit PCM WAV (got tag={tag} ch={ch} sr={sr} bits={bits})");
            }
            fmt_ok = true;
        } else if id == b"data" {
            assert!(fmt_ok, "{path}: data chunk before fmt chunk");
            return b[data_start..data_end].as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes(*c) as f32 / 32768.0).collect();
        }
        let Some(next) = data_start.checked_add(len).and_then(|e| e.checked_add(len & 1)) else {
            break;
        };
        o = next;
    }
    panic!("{path}: no data chunk");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--mfcc") {
        let Some(path) = args.get(1) else {
            eprintln!("usage: align --mfcc <file.wav>");
            std::process::exit(2);
        };
        let m = Mfcc::new();
        for f in m.compute(&wav(path), 0.0, 0) {
            println!("{}", f.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(" "));
        }
        return;
    }
    let [dir, input, output, rest @ ..] = args.as_slice() else {
        eprintln!("usage: align <model dir> <in.json> <out.json> [final.mdl|final.alimdl]");
        std::process::exit(2);
    };
    let dir = Path::new(dir);
    let start = std::time::Instant::now();
    let aligner = match rest.first() {
        Some(f) => Aligner::load_files(&dir.join(f), dir, None),
        None => Aligner::load(dir, None),
    }
    .unwrap_or_else(|e| panic!("{e}"));
    eprintln!("loaded in {:.2} s ({} dictionary words)", start.elapsed().as_secs_f64(), aligner.lexicon().len());
    let jobs: BTreeMap<String, Value> =
        serde_json::from_slice(&std::fs::read(input).unwrap_or_else(|e| panic!("{input}: {e}"))).unwrap_or_else(|e| panic!("{input}: {e}"));
    let start = std::time::Instant::now();
    let mut out = serde_json::Map::new();
    let mut audio_s = 0.0;
    let mut totals = (0, 0, 0, 0);
    for (id, job) in jobs {
        let audio = wav(job["wav"].as_str().unwrap_or_default());
        audio_s += audio.len() as f64 / 16_000.0;
        let mut words: Vec<Word> = job["words"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|w| {
                        Word::new(w[0].as_str().unwrap_or_default(), seconds_tick(w[1].as_f64().unwrap_or(0.0)), seconds_tick(w[2].as_f64().unwrap_or(0.0)))
                    })
                    .collect()
            })
            .unwrap_or_default();
        words.sort_by_key(|w| (w.start, w.end));
        let r = aligner.align(&audio, &mut words);
        totals = (totals.0 + r.placed, totals.1 + r.kept, totals.2 + r.unknown, totals.3 + r.failed_pieces);
        let secs = |t: filmcraft_time::Tick| (t.0 as f64 / filmcraft_time::TICKS_PER_SECOND as f64 * 1000.0).round() / 1000.0;
        out.insert(id, json!(words.iter().map(|w| json!([w.text, secs(w.start), secs(w.end)])).collect::<Vec<_>>()));
    }
    let took = start.elapsed().as_secs_f64();
    eprintln!(
        "placed {} kept {} unknown {} failed pieces {}; {:.1} s of audio in {:.2} s ({:.0}× real time)",
        totals.0,
        totals.1,
        totals.2,
        totals.3,
        audio_s,
        took,
        audio_s / took.max(1e-9)
    );
    std::fs::write(output, serde_json::to_vec(&Value::Object(out)).unwrap_or_default()).unwrap_or_else(|e| panic!("{output}: {e}"));
}
