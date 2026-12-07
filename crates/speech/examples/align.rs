//! Re-time words against their audio with the forced aligner, for measuring it.
//!
//! ```text
//! cargo run --release -p filmcraft-speech --example align -- <model dir> <in.json> <out.json> [final.mdl]
//! cargo run --release -p filmcraft-speech --example align -- --mfcc <file.wav>
//! ```
//!
//! `in.json` maps an id to `{"wav": path, "words": [[text, start s, end s], …]}` (16 kHz,
//! 16-bit mono PCM WAV); `out.json` maps each id to its re-timed words in the same form.
//! `--mfcc` prints the 13 MFCCs of each frame (no dither), to compare the front end.

use std::collections::BTreeMap;
use std::path::Path;

use filmcraft_project::Word;
use filmcraft_speech::align::{Aligner, features::Mfcc};
use filmcraft_speech::seconds_tick;
use serde_json::{Value, json};

fn wav(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    // find the "data" chunk of a RIFF/WAVE file
    let mut o = 12;
    while o + 8 <= b.len() {
        let id = &b[o..o + 4];
        let len = u32::from_le_bytes([b[o + 4], b[o + 5], b[o + 6], b[o + 7]]) as usize;
        if id == b"data" {
            let end = (o + 8 + len).min(b.len());
            return b[o + 8..end].as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes(*c) as f32 / 32768.0).collect();
        }
        o += 8 + len + (len & 1);
    }
    panic!("{path}: no data chunk");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--mfcc") {
        let m = Mfcc::new();
        for f in m.compute(&wav(&args[1]), 0.0, 0) {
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
