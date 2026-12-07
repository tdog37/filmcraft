//! Log-mel spectrogram front end (Whisper's), computed from the published recipe:
//! 16 kHz audio, 400-sample periodic Hann window, hop 160 (100 frames/s), reflect padding of
//! 200 samples at both ends (centred frames), power spectrum, Slaney-style mel filterbank with
//! Slaney area normalisation (0–8 kHz), `log10(max(x, 1e-10))`, floor at `max − 8`, then
//! `(x + 4) / 4`. The last STFT frame is dropped, so `n` samples give `n / 160` frames.
//!
//! The filterbank is computed here, not loaded from a file.

use std::sync::{Arc, Mutex, OnceLock};

/// FFT size (25 ms).
pub const N_FFT: usize = 400;
/// Hop length (10 ms).
pub const HOP: usize = 160;
/// Frequency bins of the one-sided spectrum.
pub const N_BINS: usize = N_FFT / 2 + 1;

fn hz_to_mel(f: f64) -> f64 {
    // Slaney: linear below 1 kHz, logarithmic above
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() / logstep } else { f / f_sp }
}

fn mel_to_hz(m: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m }
}

/// Mel filterbank, `n_mels × N_BINS` row-major, for 16 kHz audio and a 400-point FFT.
pub fn mel_filters(n_mels: usize) -> Vec<f32> {
    let sr = 16_000.0;
    let fftfreqs: Vec<f64> = (0..N_BINS).map(|i| i as f64 * sr / N_FFT as f64).collect();
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(sr / 2.0));
    let mel_f: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n_mels + 1) as f64)).collect();
    let mut w = vec![0f32; n_mels * N_BINS];
    for m in 0..n_mels {
        let enorm = 2.0 / (mel_f[m + 2] - mel_f[m]);
        for (k, &f) in fftfreqs.iter().enumerate() {
            let lower = (f - mel_f[m]) / (mel_f[m + 1] - mel_f[m]);
            let upper = (mel_f[m + 2] - f) / (mel_f[m + 2] - mel_f[m + 1]);
            w[m * N_BINS + k] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    w
}

/// A zeroed buffer of `n` values, or an error naming what it was for when the memory is not
/// there: the spectrogram of a long recording is gigabytes, and an infallible allocation would
/// abort the editor instead of failing the transcription.
pub(crate) fn zeroed(n: usize, what: &str) -> Result<Vec<f32>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|e| format!("not enough memory for the {what} ({} MB): {e}", n.saturating_mul(4) / 1_000_000))?;
    v.resize(n, 0.0);
    Ok(v)
}

/// `rows × cols`, or an error when the size does not fit `usize`.
fn cells(rows: usize, cols: usize, what: &str) -> Result<usize, String> {
    rows.checked_mul(cols).ok_or_else(|| format!("the {what} is too large ({rows} × {cols})"))
}

/// Precomputed Hann window and 400-point (16 × 25) mixed-radix FFT twiddles.
struct FftTables {
    window: [f32; N_FFT],
    /// W_25^{a*b} for a, b in 0..25 (actually 5-pt × 5-pt + W_25 twiddles).
    w5_re: [[f32; 5]; 5],
    w5_im: [[f32; 5]; 5],
    tw25_re: [[f32; 5]; 5],
    tw25_im: [[f32; 5]; 5],
    /// W_400^{n1 * k2} for n1 in 0..16, k2 in 0..25.
    tw400_re: [[f32; 25]; 16],
    tw400_im: [[f32; 25]; 16],
    /// W_16^k for k in 0..8.
    tw16_re: [f32; 8],
    tw16_im: [f32; 8],
}

fn fft_tables() -> &'static FftTables {
    static TABLES: OnceLock<FftTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut window = [0.0f32; N_FFT];
        for (i, w) in window.iter_mut().enumerate() {
            *w = (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / N_FFT as f64).cos()) as f32;
        }
        let mut w5_re = [[0.0f32; 5]; 5];
        let mut w5_im = [[0.0f32; 5]; 5];
        let mut tw25_re = [[0.0f32; 5]; 5];
        let mut tw25_im = [[0.0f32; 5]; 5];
        for a in 0..5 {
            for b in 0..5 {
                let ang5 = std::f64::consts::TAU * ((a * b) % 5) as f64 / 5.0;
                w5_re[a][b] = ang5.cos() as f32;
                w5_im[a][b] = -ang5.sin() as f32;
                let ang25 = std::f64::consts::TAU * ((a * b) % 25) as f64 / 25.0;
                tw25_re[a][b] = ang25.cos() as f32;
                tw25_im[a][b] = -ang25.sin() as f32;
            }
        }
        let mut tw400_re = [[0.0f32; 25]; 16];
        let mut tw400_im = [[0.0f32; 25]; 16];
        for n1 in 0..16 {
            for k2 in 0..25 {
                let ang = std::f64::consts::TAU * ((n1 * k2) % N_FFT) as f64 / N_FFT as f64;
                tw400_re[n1][k2] = ang.cos() as f32;
                tw400_im[n1][k2] = -ang.sin() as f32;
            }
        }
        let mut tw16_re = [0.0f32; 8];
        let mut tw16_im = [0.0f32; 8];
        for k in 0..8 {
            let ang = std::f64::consts::TAU * k as f64 / 16.0;
            tw16_re[k] = ang.cos() as f32;
            tw16_im[k] = -ang.sin() as f32;
        }
        FftTables { window, w5_re, w5_im, tw25_re, tw25_im, tw400_re, tw400_im, tw16_re, tw16_im }
    })
}

/// 25-point DFT of real input `x` (5 × 5 Cooley-Tukey), writing into `out_re`/`out_im`.
#[inline]
fn dft25_real(t: &FftTables, x: &[f32; 25], out_re: &mut [f32; 25], out_im: &mut [f32; 25]) {
    // n = 5 * n2 + n1, k = 5 * k1 + k2
    let mut s_re = [[0.0f32; 5]; 5];
    let mut s_im = [[0.0f32; 5]; 5];
    for n1 in 0..5 {
        for k2 in 0..5 {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for n2 in 0..5 {
                let v = x[5 * n2 + n1];
                re += v * t.w5_re[n2][k2];
                im += v * t.w5_im[n2][k2];
            }
            let (wr, wi) = (t.tw25_re[n1][k2], t.tw25_im[n1][k2]);
            s_re[n1][k2] = re * wr - im * wi;
            s_im[n1][k2] = re * wi + im * wr;
        }
    }
    for k2 in 0..5 {
        for k1 in 0..5 {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for n1 in 0..5 {
                let (wr, wi) = (t.w5_re[n1][k1], t.w5_im[n1][k1]);
                re += s_re[n1][k2] * wr - s_im[n1][k2] * wi;
                im += s_re[n1][k2] * wi + s_im[n1][k2] * wr;
            }
            let k = 5 * k1 + k2;
            out_re[k] = re;
            out_im[k] = im;
        }
    }
}

/// 16-point radix-2 FFT in-place.
#[inline]
fn fft16(t: &FftTables, re: &mut [f32; 16], im: &mut [f32; 16]) {
    const REV: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
    let (r0, i0) = (*re, *im);
    for idx in 0..16 {
        re[idx] = r0[REV[idx]];
        im[idx] = i0[REV[idx]];
    }
    let mut len = 2;
    while len <= 16 {
        let half = len / 2;
        let step = 16 / len;
        for s in (0..16).step_by(len) {
            for k in 0..half {
                let (wr, wi) = (t.tw16_re[k * step], t.tw16_im[k * step]);
                let (a, b) = (s + k, s + k + half);
                let (tr, ti) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// One-sided power spectrum (201 bins) of a 400-sample windowed real frame via 16 × 25 FFT.
fn frame_power(t: &FftTables, x: &[f32; N_FFT], out: &mut [f32; N_BINS]) {
    let mut mid_re = [[0.0f32; 25]; 16];
    let mut mid_im = [[0.0f32; 25]; 16];
    for n1 in 0..16 {
        let mut sub = [0.0f32; 25];
        for n2 in 0..25 {
            sub[n2] = x[16 * n2 + n1];
        }
        let (mut r25, mut i25) = ([0.0f32; 25], [0.0f32; 25]);
        dft25_real(t, &sub, &mut r25, &mut i25);
        for k2 in 0..25 {
            let (wr, wi) = (t.tw400_re[n1][k2], t.tw400_im[n1][k2]);
            mid_re[n1][k2] = r25[k2] * wr - i25[k2] * wi;
            mid_im[n1][k2] = r25[k2] * wi + i25[k2] * wr;
        }
    }
    for k2 in 0..25 {
        let mut r16 = [0.0f32; 16];
        let mut i16 = [0.0f32; 16];
        for n1 in 0..16 {
            r16[n1] = mid_re[n1][k2];
            i16[n1] = mid_im[n1][k2];
        }
        fft16(t, &mut r16, &mut i16);
        for k1 in 0..16 {
            let k = 25 * k1 + k2;
            if k < N_BINS {
                out[k] = r16[k1] * r16[k1] + i16[k1] * i16[k1];
            }
        }
    }
}

/// Sparse mel filterbank: per band, `(first_bin, weights)`.
type SparseMel = Vec<(usize, Vec<f32>)>;

fn sparse_mel_filters(n_mels: usize) -> Arc<SparseMel> {
    static CACHE: OnceLock<Mutex<Vec<(usize, Arc<SparseMel>)>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Some((_, f)) = cache.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(n, _)| *n == n_mels) {
        return f.clone();
    }
    let dense = mel_filters(n_mels);
    let sparse: SparseMel = (0..n_mels)
        .map(|m| {
            let row = &dense[m * N_BINS..(m + 1) * N_BINS];
            let first = row.iter().position(|&v| v > 0.0).unwrap_or(0);
            let last = row.iter().rposition(|&v| v > 0.0).map_or(first, |p| p + 1);
            (first, row[first..last].to_vec())
        })
        .collect();
    let arc = Arc::new(sparse);
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, f)) = guard.iter().find(|(n, _)| *n == n_mels) {
        return f.clone();
    }
    guard.push((n_mels, arc.clone()));
    arc
}

/// Reflect-padded sample lookup matching numpy "reflect" (edge sample not repeated).
#[inline]
fn reflect_at(audio: &[f32], i: isize) -> f32 {
    let n = audio.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return audio[0];
    }
    let p = 2 * (n as isize - 1);
    let mut j = i.rem_euclid(p);
    if j >= n as isize {
        j = p - j;
    }
    audio[j as usize]
}

/// Power spectrum frames (`frames × N_BINS`) of `audio`, Whisper framing (see module docs).
pub fn power_spectrum(audio: &[f32]) -> Result<(usize, Vec<f32>), String> {
    let pad = N_FFT / 2;
    let frames = audio.len() / HOP; // the last centred frame (n / HOP + 1) is dropped
    let t = fft_tables();
    let mut out = zeroed(cells(frames, N_BINS, "power spectrum")?, "power spectrum")?;
    {
        use rayon::prelude::*;
        out.par_chunks_mut(N_BINS).enumerate().for_each(|(f, row)| {
            let mut x = [0f32; N_FFT];
            let base = (f * HOP) as isize - pad as isize;
            for (i, v) in x.iter_mut().enumerate() {
                *v = reflect_at(audio, base + i as isize) * t.window[i];
            }
            let mut pow = [0f32; N_BINS];
            frame_power(t, &x, &mut pow);
            row.copy_from_slice(&pow);
        });
    }
    Ok((frames, out))
}

/// Mel energies `n_mels × frames` (row-major by mel band, like Whisper's input) before the log.
/// Computes FFT → sparse mel projection per frame without allocating a full power spectrum.
pub fn mel_energies(audio: &[f32], n_mels: usize) -> Result<(usize, Vec<f32>), String> {
    let pad = N_FFT / 2;
    let frames = audio.len() / HOP;
    let t = fft_tables();
    let filters = sparse_mel_filters(n_mels);
    let mut frame_major = zeroed(cells(frames, n_mels, "mel spectrogram")?, "mel spectrogram")?;
    {
        use rayon::prelude::*;
        frame_major.par_chunks_mut(n_mels).enumerate().for_each(|(f, dst)| {
            let mut x = [0f32; N_FFT];
            let base = (f * HOP) as isize - pad as isize;
            for (i, v) in x.iter_mut().enumerate() {
                *v = reflect_at(audio, base + i as isize) * t.window[i];
            }
            let mut pow = [0f32; N_BINS];
            frame_power(t, &x, &mut pow);
            for (m, (first, weights)) in filters.iter().enumerate() {
                dst[m] = weights.iter().zip(&pow[*first..]).map(|(a, b)| a * b).sum();
            }
        });
    }
    let mut out = zeroed(cells(n_mels, frames, "mel spectrogram")?, "mel spectrogram")?;
    for f in 0..frames {
        let src = &frame_major[f * n_mels..(f + 1) * n_mels];
        for m in 0..n_mels {
            out[m * frames + f] = src[m];
        }
    }
    Ok((frames, out))
}

/// Whisper's normalised log-mel spectrogram for a single window (`n_mels × window_frames`
/// row-major) starting at frame `start_frame`. Samples before 0 reflect; samples past the end of
/// `audio` are zero-padded. Normalising per window avoids global-peak skew and keeps memory O(1)
/// in clip length.
pub fn log_mel_window(audio: &[f32], start_frame: usize, window_frames: usize, n_mels: usize) -> Result<Vec<f32>, String> {
    let pad = N_FFT / 2;
    let t = fft_tables();
    let filters = sparse_mel_filters(n_mels);
    let mut frame_major = zeroed(cells(window_frames, n_mels, "mel window")?, "mel window")?;
    let at = |i: isize| -> f32 { if i < 0 { reflect_at(audio, i) } else { audio.get(i as usize).copied().unwrap_or(0.0) } };
    {
        use rayon::prelude::*;
        frame_major.par_chunks_mut(n_mels).enumerate().for_each(|(df, dst)| {
            let f = start_frame + df;
            let mut x = [0f32; N_FFT];
            let base = (f * HOP) as isize - pad as isize;
            for (i, v) in x.iter_mut().enumerate() {
                *v = at(base + i as isize) * t.window[i];
            }
            let mut pow = [0f32; N_BINS];
            frame_power(t, &x, &mut pow);
            for (m, (first, weights)) in filters.iter().enumerate() {
                let e: f32 = weights.iter().zip(&pow[*first..]).map(|(a, b)| a * b).sum();
                dst[m] = e.max(1e-10).log10();
            }
        });
    }
    let max = frame_major.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out = zeroed(cells(n_mels, window_frames, "mel window")?, "mel window")?;
    for df in 0..window_frames {
        let src = &frame_major[df * n_mels..(df + 1) * n_mels];
        for m in 0..n_mels {
            out[m * window_frames + df] = (src[m].max(max - 8.0) + 4.0) / 4.0;
        }
    }
    Ok(out)
}

/// Whisper's normalised log-mel spectrogram, `n_mels × frames` row-major.
pub fn log_mel(audio: &[f32], n_mels: usize) -> Result<(usize, Vec<f32>), String> {
    let (frames, mut m) = mel_energies(audio, n_mels)?;
    for v in &mut m {
        *v = v.max(1e-10).log10();
    }
    let max = m.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in &mut m {
        *v = (v.max(max - 8.0) + 4.0) / 4.0;
    }
    Ok((frames, m))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filterbank_shape_and_coverage() {
        let w = mel_filters(80);
        assert_eq!(w.len(), 80 * N_BINS);
        // every band has weight, nothing is negative
        for m in 0..80 {
            let row = &w[m * N_BINS..(m + 1) * N_BINS];
            assert!(row.iter().all(|v| *v >= 0.0));
            assert!(row.iter().sum::<f32>() > 0.0, "band {m}");
        }
        // Slaney scale is linear below 1 kHz
        assert!((hz_to_mel(500.0) - 7.5).abs() < 1e-9);
        assert!((mel_to_hz(hz_to_mel(3000.0)) - 3000.0).abs() < 1e-6);
    }

    #[test]
    fn a_tone_lands_in_its_band() {
        let audio: Vec<f32> = (0..16_000).map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 16_000.0).sin()).collect();
        let (frames, m) = log_mel(&audio, 80).unwrap();
        assert_eq!(frames, 100);
        let f = 50;
        let col: Vec<f32> = (0..80).map(|b| m[b * frames + f]).collect();
        let peak = col.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let w = mel_filters(80);
        let k = 1000 * N_FFT / 16_000; // bin 25
        let best = (0..80).max_by(|a, b| w[a * N_BINS + k].total_cmp(&w[b * N_BINS + k])).unwrap();
        assert_eq!(peak, best);
    }

    /// A buffer the system cannot give is an error for this transcription, not an abort.
    #[test]
    fn an_impossible_buffer_is_an_error_not_an_abort() {
        let e = zeroed(usize::MAX / 8, "power spectrum").unwrap_err();
        assert!(e.contains("not enough memory for the power spectrum"), "{e}");
        assert!(cells(usize::MAX, N_BINS, "power spectrum").is_err());
    }

    #[test]
    fn mixed_radix_fft_matches_direct_dft_and_window_mel() {
        let audio: Vec<f32> = (0..1600)
            .map(|i| 0.4 * (std::f32::consts::TAU * 440.0 * i as f32 / 16_000.0).sin() + 0.25 * (std::f32::consts::TAU * 2350.0 * i as f32 / 16_000.0).cos())
            .collect();
        let (frames, pow) = power_spectrum(&audio).unwrap();
        assert_eq!(frames, 10);
        // Check frame 5 against a reference direct DFT.
        let t = fft_tables();
        let mut x = [0.0f64; N_FFT];
        let base = (5 * HOP) as isize - (N_FFT / 2) as isize;
        for (i, v) in x.iter_mut().enumerate() {
            *v = f64::from(reflect_at(&audio, base + i as isize) * t.window[i]);
        }
        for k in 0..N_BINS {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (i, &v) in x.iter().enumerate() {
                let a = std::f64::consts::TAU * ((k * i) % N_FFT) as f64 / N_FFT as f64;
                re += v * a.cos();
                im -= v * a.sin();
            }
            let expected = (re * re + im * im) as f32;
            let got = pow[5 * N_BINS + k];
            assert!((got - expected).abs() <= 1e-3 * expected.max(1.0), "bin {k}: got {got}, expected {expected}");
        }
        // Per-window log_mel_window is invariant to a loud spike outside the window.
        let mut spiked = audio.clone();
        spiked.extend(vec![0.0; 16_000]);
        spiked.push(1.0);
        let w1 = log_mel_window(&audio, 0, 10, 80).unwrap();
        let w2 = log_mel_window(&spiked, 0, 10, 80).unwrap();
        assert_eq!(w1.len(), 800);
        for (a, b) in w1.iter().zip(&w2) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }
}
