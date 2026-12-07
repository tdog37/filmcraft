//! The aligner's features: 13 MFCCs every 10 ms, mean-normalised, spliced with the three frames
//! either side and projected by the model's LDA matrix (91 → 40 dimensions).
//!
//! The MFCC recipe is the usual one (Kaldi's feature documentation, <https://kaldi-asr.org/doc/feat.html>,
//! and the HTK Book's chapter on speech signal processing): 25 ms frames every 10 ms; a little
//! dither; the frame's mean removed; pre-emphasis 0.97; a raised-cosine window raised to the
//! power 0.85 (Kaldi's default "povey" window); a 512-point power spectrum; 23 triangular
//! filters equally spaced on the mel scale (`1127 ln(1 + f/700)`) from 20 to 7800 Hz; their
//! logs; a DCT-II keeping 13 coefficients; cepstral liftering `1 + 11 sin(πn/22)`. Frames are
//! centred on 10 ms steps (frame `i` covers `[i·10 ms, (i+1)·10 ms)` of the timeline), with the
//! signal reflected at the ends. Samples are on the 16-bit scale, as Kaldi reads WAV files.
//! The values were checked against Kaldi's `compute-mfcc-feats` run as a separate program.

use super::kaldi::Matrix;

pub const SHIFT: usize = 160;
const LENGTH: usize = 400;
const FFT: usize = 512;
const BINS: usize = 23;
pub const CEPS: usize = 13;
const LOW: f64 = 20.0;
const HIGH: f64 = 7800.0;
const LIFTER: f64 = 22.0;
/// Frames either side spliced in before the LDA projection.
pub const SPLICE: usize = 3;

/// The MFCC front end, with its tables made once.
pub struct Mfcc {
    window: Vec<f64>,
    /// Per filter: first FFT bin and its weights.
    filters: Vec<(usize, Vec<f64>)>,
    dct: Vec<f64>,
    lifter: Vec<f64>,
    cos: Vec<f64>,
    sin: Vec<f64>,
}

fn mel(f: f64) -> f64 {
    1127.0 * (1.0 + f / 700.0).ln()
}

impl Default for Mfcc {
    fn default() -> Self {
        Self::new()
    }
}

impl Mfcc {
    pub fn new() -> Self {
        let window = (0..LENGTH).map(|n| (0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / (LENGTH - 1) as f64).cos()).powf(0.85)).collect();
        let (lo, hi) = (mel(LOW), mel(HIGH));
        let step = (hi - lo) / (BINS + 1) as f64;
        let hz_per_bin = 16_000.0 / FFT as f64;
        let filters = (0..BINS)
            .map(|b| {
                let (left, centre, right) = (lo + b as f64 * step, lo + (b + 1) as f64 * step, lo + (b + 2) as f64 * step);
                let mut first = None;
                let mut w = Vec::new();
                for k in 0..FFT / 2 {
                    let m = mel(k as f64 * hz_per_bin);
                    let v = if m > left && m <= centre {
                        (m - left) / (centre - left)
                    } else if m > centre && m < right {
                        (right - m) / (right - centre)
                    } else {
                        0.0
                    };
                    if v > 0.0 {
                        first.get_or_insert(k);
                        w.push(v);
                    } else if first.is_some() {
                        break;
                    }
                }
                (first.unwrap_or(0), w)
            })
            .collect();
        let mut dct = vec![0.0; CEPS * BINS];
        for i in 0..CEPS {
            let norm = if i == 0 { (1.0 / BINS as f64).sqrt() } else { (2.0 / BINS as f64).sqrt() };
            for j in 0..BINS {
                dct[i * BINS + j] = norm * (std::f64::consts::PI * i as f64 * (j as f64 + 0.5) / BINS as f64).cos();
            }
        }
        let lifter = (0..CEPS).map(|i| 1.0 + 0.5 * LIFTER * (std::f64::consts::PI * i as f64 / LIFTER).sin()).collect();
        let cos = (0..FFT / 2).map(|k| (std::f64::consts::TAU * k as f64 / FFT as f64).cos()).collect();
        let sin = (0..FFT / 2).map(|k| -(std::f64::consts::TAU * k as f64 / FFT as f64).sin()).collect();
        Self { window, filters, dct, lifter, cos, sin }
    }

    /// Number of 10 ms frames for `n` samples.
    pub fn frames(n: usize) -> usize {
        (n + SHIFT / 2) / SHIFT
    }

    /// 13 MFCCs per frame of `audio` (mono 16 kHz, ±1.0 full scale), with Gaussian dither of
    /// `dither` 16-bit steps; `seed` makes it repeatable.
    pub fn compute(&self, audio: &[f32], dither: f64, seed: u64) -> Vec<[f32; CEPS]> {
        let n = audio.len();
        let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
        if rng == 0 {
            rng = 1;
        }
        let mut gauss = move || {
            // Box–Muller from a small xorshift generator
            let mut u = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                ((rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            };
            let (a, b) = (u(), u());
            (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
        };
        let sample = |i: isize| -> f64 {
            if n == 0 {
                return 0.0;
            }
            // reflect at the ends
            let mut i = i;
            let last = n as isize - 1;
            while i < 0 || i > last {
                i = if i < 0 { -i - 1 } else { 2 * last + 1 - i };
            }
            let v = audio[i as usize];
            if v.is_finite() { v as f64 * 32768.0 } else { 0.0 }
        };
        let mut out = Vec::with_capacity(Self::frames(n));
        let mut buf = [0.0f64; FFT];
        let mut power = [0.0f64; FFT / 2];
        for f in 0..Self::frames(n) {
            let start = (f * SHIFT) as isize + (SHIFT as isize / 2) - (LENGTH as isize / 2);
            for (j, b) in buf.iter_mut().enumerate().take(LENGTH) {
                *b = sample(start + j as isize) + dither * gauss();
            }
            let mean = buf[..LENGTH].iter().sum::<f64>() / LENGTH as f64;
            for b in &mut buf[..LENGTH] {
                *b -= mean;
            }
            for j in (1..LENGTH).rev() {
                buf[j] -= 0.97 * buf[j - 1];
            }
            buf[0] -= 0.97 * buf[0];
            for j in 0..LENGTH {
                buf[j] *= self.window[j];
            }
            buf[LENGTH..].fill(0.0);
            self.power(&buf, &mut power);
            let mut logs = [0.0f64; BINS];
            for (b, (first, w)) in self.filters.iter().enumerate() {
                let e: f64 = w.iter().enumerate().map(|(k, w)| w * power[first + k]).sum();
                logs[b] = e.max(f64::from(f32::EPSILON)).ln();
            }
            let mut c = [0.0f32; CEPS];
            for i in 0..CEPS {
                let v: f64 = (0..BINS).map(|j| self.dct[i * BINS + j] * logs[j]).sum();
                c[i] = (v * self.lifter[i]) as f32;
            }
            out.push(c);
        }
        out
    }

    /// The power spectrum (bins 0..256) of a 512-sample real frame.
    fn power(&self, x: &[f64; FFT], out: &mut [f64; FFT / 2]) {
        // radix-2 FFT, iterative (stack buffers: zero heap allocation per frame)
        let mut re = *x;
        let mut im = [0.0f64; FFT];
        let mut j = 0;
        for i in 1..FFT {
            let mut bit = FFT >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                re.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= FFT {
            let step = FFT / len;
            for s in (0..FFT).step_by(len) {
                for k in 0..len / 2 {
                    let (c, si) = (self.cos[k * step], self.sin[k * step]);
                    let (a, b) = (s + k, s + k + len / 2);
                    let (tr, ti) = (re[b] * c - im[b] * si, re[b] * si + im[b] * c);
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len <<= 1;
        }
        for (k, o) in out.iter_mut().enumerate() {
            *o = re[k] * re[k] + im[k] * im[k];
        }
    }
}

/// The mean of each coefficient over `ranges` of `frames` (ignoring non-finite entries).
pub fn mean_over_ranges(frames: &[[f32; CEPS]], ranges: &[(usize, usize)]) -> Option<[f32; CEPS]> {
    let mut sum = [0.0f64; CEPS];
    let mut count = 0usize;
    for &(a, b) in ranges {
        let a = a.min(frames.len());
        let b = b.min(frames.len());
        if a >= b {
            continue;
        }
        for f in &frames[a..b] {
            if f.iter().all(|v| v.is_finite()) {
                for k in 0..CEPS {
                    sum[k] += f64::from(f[k]);
                }
                count += 1;
            }
        }
    }
    if count == 0 {
        return None;
    }
    let mut out = [0.0f32; CEPS];
    for k in 0..CEPS {
        out[k] = (sum[k] / count as f64) as f32;
    }
    Some(out)
}

/// Subtract the mean of each coefficient over `mean_over` (cepstral mean normalisation).
pub fn normalise_mean(frames: &mut [[f32; CEPS]], mean_over: &[[f32; CEPS]]) {
    let Some(mean) = mean_over_ranges(mean_over, &[(0, mean_over.len())]) else {
        return;
    };
    for f in frames {
        for k in 0..CEPS {
            f[k] -= mean[k];
        }
    }
}

/// Splice each frame of `range` with its real neighbours in `all` (clamped at clip ends),
/// subtract `mean` (CMVN), and project by `lda` into a flat `(range.len() × lda.rows)` buffer.
pub fn project_range(all: &[[f32; CEPS]], range: std::ops::Range<usize>, mean: &[f32; CEPS], lda: &Matrix) -> Vec<f32> {
    let width = CEPS * (2 * SPLICE + 1);
    let total = all.len();
    if total == 0 || range.start >= range.end {
        return Vec::new();
    }
    let n = range.end.min(total).saturating_sub(range.start);
    let mut out = Vec::with_capacity(n * lda.rows);
    let mut spliced = [0.0f32; CEPS * (2 * SPLICE + 1)];
    for t in range.start..range.start + n {
        for (o, d) in (-(SPLICE as isize)..=SPLICE as isize).enumerate() {
            let s = (t as isize + d).clamp(0, total as isize - 1) as usize;
            for k in 0..CEPS {
                spliced[o * CEPS + k] = all[s][k] - mean[k];
            }
        }
        for r in 0..lda.rows {
            let row = lda.row(r);
            let mut v: f32 = row[..width].iter().zip(&spliced).map(|(a, b)| a * b).sum();
            if lda.cols > width {
                v += row[width];
            }
            out.push(v);
        }
    }
    out
}

/// Splice each frame with its neighbours (the edge frames repeated) and project by `lda`
/// (rows: output dimensions; columns: 13 × 7 spliced values, or one more for an offset).
pub fn project(frames: &[[f32; CEPS]], lda: &Matrix) -> Vec<Vec<f32>> {
    let width = CEPS * (2 * SPLICE + 1);
    let n = frames.len();
    let mut out = Vec::with_capacity(n);
    let mut spliced = vec![0.0f32; width];
    for t in 0..n {
        for (o, d) in (-(SPLICE as isize)..=SPLICE as isize).enumerate() {
            let s = (t as isize + d).clamp(0, n as isize - 1) as usize;
            spliced[o * CEPS..(o + 1) * CEPS].copy_from_slice(&frames[s]);
        }
        let y = (0..lda.rows)
            .map(|r| {
                let row = lda.row(r);
                let mut v: f32 = row[..width].iter().zip(&spliced).map(|(a, b)| a * b).sum();
                if lda.cols > width {
                    v += row[width];
                }
                v
            })
            .collect();
        out.push(y);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_are_centred_on_ten_millisecond_steps() {
        assert_eq!(Mfcc::frames(16_000), 100);
        assert_eq!(Mfcc::frames(16_079), 100);
        assert_eq!(Mfcc::frames(16_080), 101);
    }

    #[test]
    fn a_louder_tone_raises_only_the_first_coefficient() {
        let tone = |a: f32| (0..8000).map(|i| a * (i as f32 * 0.2).sin()).collect::<Vec<_>>();
        let m = Mfcc::new();
        let (q, l) = (m.compute(&tone(0.1), 0.0, 1), m.compute(&tone(0.4), 0.0, 1));
        let mid = q.len() / 2;
        // 4× the amplitude is 16× the power: ln 16 on every log-energy, so C0 rises by √23·ln 16
        let rise = l[mid][0] - q[mid][0];
        assert!((rise - (23.0f32).sqrt() * 16.0f32.ln()).abs() < 0.05, "{rise}");
        for k in 1..CEPS {
            assert!((l[mid][k] - q[mid][k]).abs() < 0.05, "C{k}");
        }
    }

    #[test]
    fn splicing_repeats_the_edges_and_projects() {
        let frames: Vec<[f32; CEPS]> = (0..3).map(|i| [i as f32; CEPS]).collect();
        // one output: the sum of the centre frame's first coefficient and the last frame's
        let mut data = vec![0.0; CEPS * 7];
        data[3 * CEPS] = 1.0;
        data[6 * CEPS] = 1.0;
        let lda = Matrix { rows: 1, cols: CEPS * 7, data };
        let y = project(&frames, &lda);
        assert_eq!(y.iter().map(|v| v[0]).collect::<Vec<_>>(), [2.0, 3.0, 4.0]);
    }
}
