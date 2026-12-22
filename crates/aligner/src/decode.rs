//! Viterbi alignment of one piece of speech to the words known to be in it.
//!
//! The words are a fixed sequence; each may have several pronunciations, and silence may come
//! before, between and after them. Silence is modelled as in Chen et al., "Pronunciation and
//! silence probability modeling for ASR" (Interspeech 2015), which the dictionary's numbers come
//! from: after a pronunciation, silence follows with its own probability; the next pronunciation
//! is weighted by its correction factor for silence or for no silence before it. The first word
//! is preceded by silence with the initial probability, and the end weighted by the final
//! corrections.
//!
//! Each phone is a context-dependent HMM: the tree picks each state's pdf from the phone before,
//! the phone and the phone after (no phone at the ends), so a phone with several possible
//! neighbours is laid out once per pair of them. Transition weights follow Kaldi's training-graph
//! recipe (<https://kaldi-asr.org/doc/hmm.html>): a self-loop gets `self_loop_scale · log p` and
//! every other transition out of the state `transition_scale · (log p_t − log(1 − p)) +
//! self_loop_scale · log(1 − p)`. Acoustic log likelihoods are scaled by `acoustic_scale`. The
//! search keeps states within `beam` of the best at each frame and tries again with a wider
//! beam when no path reaches the end.

use std::collections::{BTreeSet, HashMap, VecDeque};

use super::kaldi::{Gmms, TransitionModel, Tree};
use super::lexicon::Pron;

/// Silence probabilities and search settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub silence_probability: f32,
    pub initial_silence_probability: f32,
    pub final_silence_correction: f32,
    pub final_non_silence_correction: f32,
    pub acoustic_scale: f32,
    pub self_loop_scale: f32,
    pub transition_scale: f32,
    pub beam: f32,
    pub retry_beam: f32,
}

impl Default for Settings {
    fn default() -> Self {
        // the aligner's documented defaults (global options); the silence numbers come from the
        // model's own description when it has one
        Self {
            silence_probability: 0.5,
            initial_silence_probability: 0.5,
            final_silence_correction: 1.0,
            final_non_silence_correction: 1.0,
            acoustic_scale: 0.1,
            self_loop_scale: 0.1,
            transition_scale: 1.0,
            beam: 10.0,
            retry_beam: 40.0,
        }
    }
}

/// The model pieces the search needs.
pub struct Model<'a> {
    pub transitions: &'a TransitionModel,
    pub tree: &'a Tree,
    pub gmms: &'a Gmms,
    pub silence: usize,
}

/// A word to align: its pronunciations.
pub type Word<'a> = &'a [Pron];

fn ln(p: f32) -> f32 {
    p.max(1e-10).ln()
}

const START: usize = usize::MAX;
const END: usize = usize::MAX - 1;

/// One emitting HMM state of the search graph.
struct State {
    pdf: usize,
    /// The word it belongs to (`None`: silence).
    word: Option<usize>,
    /// Arcs out: (state, log weight).
    out: Vec<(usize, f32)>,
    /// Log weight of leaving the graph from here.
    exit: f32,
}

/// Cap on simultaneously active states per frame to bound memory and runtime even on retry beams.
const MAX_ACTIVE_STATES: usize = 2_000;

/// The frames `[first, last]` of each word, or `None` when no path through the piece was found.
pub fn align(model: &Model, s: &Settings, words: &[Word], frames: &[Vec<f32>]) -> Option<Vec<(usize, usize)>> {
    let dim = frames.first()?.len();
    let mut flat = Vec::with_capacity(frames.len().checked_mul(dim)?);
    for f in frames {
        if f.len() != dim {
            return None;
        }
        flat.extend_from_slice(f);
    }
    align_flat(model, s, words, &flat, dim)
}

/// Same as [`align`], reading `frames` from a flat row-major `(num_frames × dim)` buffer.
pub(crate) fn align_flat(model: &Model, s: &Settings, words: &[Word], frames: &[f32], dim: usize) -> Option<Vec<(usize, usize)>> {
    if words.is_empty() || dim == 0 || frames.len() < dim || !frames.len().is_multiple_of(dim) {
        return None;
    }
    let num_frames = frames.len() / dim;
    let (states, entry) = graph(model, s, words)?;
    if states.len() > u32::MAX as usize {
        return None;
    }
    // Fail fast if no emitting path through the graph can fit in `num_frames` frames.
    min_emitting_steps(&states, &entry, num_frames)?;
    let wide_beam = (s.retry_beam * 4.0).max(160.0);
    for beam in [s.beam, s.retry_beam, wide_beam] {
        if let Some(path) = viterbi(model.gmms, s.acoustic_scale, &states, &entry, frames, dim, beam) {
            let mut out: Vec<Option<(usize, usize)>> = vec![None; words.len()];
            for (t, &st) in path.iter().enumerate() {
                if let Some(w) = states[st as usize].word {
                    let e = out[w].get_or_insert((t, t));
                    e.1 = t;
                }
            }
            return out.into_iter().collect();
        }
    }
    None
}

/// Shortest number of emitting states from `entry` to an exit state, or `None` if > `limit`.
fn min_emitting_steps(states: &[State], entry: &[(usize, f32)], limit: usize) -> Option<usize> {
    let mut dist = vec![usize::MAX; states.len()];
    let mut q = VecDeque::new();
    for &(st, w) in entry {
        if w.is_finite() && dist[st] == usize::MAX {
            dist[st] = 1;
            if states[st].exit.is_finite() {
                return Some(1);
            }
            if 1 < limit {
                q.push_back(st);
            }
        }
    }
    while let Some(u) = q.pop_front() {
        let next_d = dist[u] + 1;
        for &(v, w) in &states[u].out {
            if !w.is_finite() || dist[v] != usize::MAX {
                continue;
            }
            dist[v] = next_d;
            if states[v].exit.is_finite() {
                return Some(next_d);
            }
            if next_d < limit {
                q.push_back(v);
            }
        }
    }
    None
}

/// The phone-level graph: nodes (phone, word) and weighted arcs between them.
struct Phones {
    nodes: Vec<(usize, Option<usize>)>,
    arcs: Vec<(usize, usize, f32)>,
}

fn phones(model: &Model, s: &Settings, words: &[Word]) -> Phones {
    let mut g = Phones { nodes: Vec::new(), arcs: Vec::new() };
    let node = |g: &mut Phones, phone, word| {
        g.nodes.push((phone, word));
        g.nodes.len() - 1
    };
    // per word, per pronunciation: (first node, last node, pronunciation)
    let mut ends: Vec<Vec<(usize, usize, &Pron)>> = Vec::new();
    for (w, prons) in words.iter().enumerate() {
        let mut v = Vec::new();
        for p in prons.iter() {
            let mut first = None;
            let mut last = None;
            for &ph in &p.phones {
                let n = node(&mut g, ph, Some(w));
                if let Some(l) = last {
                    g.arcs.push((l, n, 0.0));
                }
                first.get_or_insert(n);
                last = Some(n);
            }
            if let (Some(a), Some(b)) = (first, last) {
                v.push((a, b, p));
            }
        }
        ends.push(v);
    }
    // silence at each boundary: before the first word, between words, after the last
    let sil: Vec<usize> = (0..=words.len()).map(|_| node(&mut g, model.silence, None)).collect();
    let p0 = s.initial_silence_probability;
    g.arcs.push((START, sil[0], ln(p0)));
    for w in 0..words.len() {
        for &(first, _, p) in &ends[w] {
            g.arcs.push((sil[w], first, ln(p.silence_before) + p.log_prob));
            if w == 0 {
                g.arcs.push((START, first, ln(1.0 - p0) + ln(p.non_silence_before) + p.log_prob));
            } else {
                for &(_, last, q) in &ends[w - 1] {
                    let after = q.silence_after.unwrap_or(s.silence_probability);
                    g.arcs.push((last, first, ln(1.0 - after) + ln(p.non_silence_before) + p.log_prob));
                }
            }
        }
        for &(_, last, q) in &ends[w] {
            let after = q.silence_after.unwrap_or(s.silence_probability);
            if w + 1 < words.len() {
                g.arcs.push((last, sil[w + 1], ln(after)));
            } else {
                g.arcs.push((last, sil[w + 1], ln(after) + ln(s.final_silence_correction)));
                g.arcs.push((last, END, ln(1.0 - after) + ln(s.final_non_silence_correction)));
            }
        }
    }
    g.arcs.push((sil[words.len()], END, 0.0));
    g
}

/// The search graph: every emitting HMM state, and the entry arcs (state, log weight).
fn graph(model: &Model, s: &Settings, words: &[Word]) -> Option<(Vec<State>, Vec<(usize, f32)>)> {
    let g = phones(model, s, words);
    let phone_of = |n: usize| if n == START || n == END { 0 } else { g.nodes[n].0 };
    let mut left: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); g.nodes.len()];
    let mut right: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); g.nodes.len()];
    for &(a, b, _) in &g.arcs {
        if b != END {
            left[b].insert(phone_of(a));
        }
        if a != START {
            right[a].insert(phone_of(b));
        }
    }
    // each phone node in each (left, right) context it can have: its HMM's states
    let mut states: Vec<State> = Vec::new();
    // (node, left, right) → (entry state, exits: (state, log weight))
    let mut hmms: HashMap<(usize, usize, usize), (usize, Vec<(usize, f32)>)> = HashMap::new();
    let num_pdfs = model.gmms.num_pdfs();
    for (n, &(phone, word)) in g.nodes.iter().enumerate() {
        let topo = model.transitions.topology(phone)?;
        // Deduplicate context-independent phones (e.g. silence) that map every (l, r) to the same pdfs.
        let mut by_pdfs: HashMap<Vec<Option<usize>>, (usize, Vec<(usize, f32)>)> = HashMap::new();
        for &l in &left[n] {
            for &r in &right[n] {
                let mut pdfs = Vec::with_capacity(topo.len());
                for st in topo {
                    if let Some(class) = st.pdf_class {
                        let pdf = model.tree.pdf(&model.tree.context(l, phone, r), class)?;
                        if pdf >= num_pdfs {
                            return None;
                        }
                        pdfs.push(Some(pdf));
                    } else {
                        pdfs.push(None);
                    }
                }
                if let Some(cached) = by_pdfs.get(&pdfs) {
                    hmms.insert((n, l, r), cached.clone());
                    continue;
                }
                let built = build_phone_hmm(model, s, phone, word, topo, &pdfs, &mut states)?;
                by_pdfs.insert(pdfs, built.clone());
                hmms.insert((n, l, r), built);
            }
        }
    }
    let mut entry = Vec::new();
    for &(a, b, w) in &g.arcs {
        if a == START {
            for &r in &right[b] {
                entry.push((hmms.get(&(b, 0, r))?.0, w));
            }
            continue;
        }
        for &l in &left[a] {
            let Some((_, exits)) = hmms.get(&(a, l, phone_of(b))) else { continue };
            if b == END {
                for &(st, we) in exits {
                    let e = &mut states[st].exit;
                    *e = e.max(we + w);
                }
                continue;
            }
            for &r in &right[b] {
                let to = hmms.get(&(b, phone_of(a), r))?.0;
                for &(st, we) in exits {
                    states[st].out.push((to, we + w));
                }
            }
        }
    }
    Some((states, entry))
}

/// Append one context-dependent phone HMM to `states` and return `(entry, exits)`.
fn build_phone_hmm(
    model: &Model,
    s: &Settings,
    phone: usize,
    word: Option<usize>,
    topo: &[super::kaldi::HmmState],
    pdfs: &[Option<usize>],
    states: &mut Vec<State>,
) -> Option<(usize, Vec<(usize, f32)>)> {
    let base = states.len();
    let index: Vec<Option<usize>> = {
        let mut k = base;
        pdfs.iter()
            .map(|p| {
                p.map(|_| {
                    k += 1;
                    k - 1
                })
            })
            .collect()
    };
    let mut exits = Vec::new();
    for (h, st) in topo.iter().enumerate() {
        let Some(pdf) = pdfs[h] else { continue };
        let me = index[h]?;
        let lp = |i: usize| model.transitions.log_prob(phone, h, pdf, i);
        let self_p = st.transitions.iter().enumerate().find(|(_, (to, _))| *to == h).and_then(|(i, _)| lp(i)).map_or(0.0, f32::exp);
        let non_self_log = if self_p > 0.0 && self_p < 1.0 - 1e-6 { (1.0 - self_p).ln() } else { 0.0 };
        let mut out = Vec::new();
        for (i, &(to, _)) in st.transitions.iter().enumerate() {
            let p = lp(i)?;
            let w = if to == h {
                s.self_loop_scale * p
            } else if self_p > 0.0 && self_p < 1.0 - 1e-6 {
                s.transition_scale * (p - non_self_log) + s.self_loop_scale * non_self_log
            } else {
                s.transition_scale * p
            };
            match index.get(to).copied()? {
                Some(t) => out.push((t, w)),
                None => exits.push((me, w)),
            }
        }
        states.push(State { pdf, word, out, exit: f32::NEG_INFINITY });
    }
    let entry = index.first().copied().flatten()?;
    Some((entry, exits))
}

/// Generation-stamped flat acoustic-score cache indexed by `pdf` (zero hashing).
struct AcousticCache {
    entries: Vec<(u32, f32)>,
    epoch: u32,
}

impl AcousticCache {
    fn new(num_pdfs: usize) -> Self {
        Self { entries: vec![(0, 0.0); num_pdfs], epoch: 1 }
    }

    fn next_frame(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.entries.fill((0, 0.0));
            self.epoch = 1;
        }
    }

    fn score(&mut self, gmms: &Gmms, scale: f32, pdf: usize, x: &[f32]) -> f32 {
        if let Some(slot) = self.entries.get_mut(pdf) {
            if slot.0 == self.epoch {
                return slot.1;
            }
            let v = scale * gmms.log_likelihood(pdf, x);
            *slot = (self.epoch, v);
            v
        } else {
            f32::NEG_INFINITY
        }
    }
}

/// The best state sequence (one state per frame) within `beam`, or `None` when no path ends.
fn viterbi(gmms: &Gmms, scale: f32, states: &[State], entry: &[(usize, f32)], frames: &[f32], dim: usize, beam: f32) -> Option<Vec<u32>> {
    let n = states.len();
    let num_frames = frames.len() / dim;
    let mut score = vec![f32::NEG_INFINITY; n];
    let mut next = vec![f32::NEG_INFINITY; n];
    let mut from = vec![u32::MAX; n];
    // per frame: sorted (state, predecessor) pairs for O(log active) backtrace
    let mut back: Vec<Vec<(u32, u32)>> = Vec::with_capacity(num_frames);
    let mut cache = AcousticCache::new(gmms.num_pdfs());
    let mut active: Vec<usize> = Vec::new();
    let mut seen = vec![false; n];
    for &(st, w) in entry {
        if !w.is_finite() {
            continue;
        }
        if w > score[st] {
            score[st] = w;
            from[st] = u32::MAX;
        }
        if !seen[st] {
            seen[st] = true;
            active.push(st);
        }
    }
    let f0 = &frames[..dim];
    active.retain(|&st| {
        score[st] += cache.score(gmms, scale, states[st].pdf, f0);
        score[st].is_finite()
    });
    if active.is_empty() {
        return None;
    }
    back.push(Vec::new());
    for t in 1..num_frames {
        let x = &frames[t * dim..(t + 1) * dim];
        cache.next_frame();
        let best = active.iter().map(|&s| score[s]).filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
        if !best.is_finite() {
            return None;
        }
        let mut cutoff = best - beam;
        if active.len() > MAX_ACTIVE_STATES {
            let mut vals: Vec<f32> = active.iter().map(|&s| score[s]).filter(|v| v.is_finite()).collect();
            if vals.len() > MAX_ACTIVE_STATES {
                let nth = vals.len() - MAX_ACTIVE_STATES;
                let (_, &mut cap, _) = vals.select_nth_unstable_by(nth, f32::total_cmp);
                cutoff = cutoff.max(cap);
            }
        }
        let mut touched: Vec<usize> = Vec::new();
        for &s in &active {
            if !score[s].is_finite() || score[s] < cutoff {
                continue;
            }
            for &(dst, w) in &states[s].out {
                let v = score[s] + w;
                if v.is_finite() && v > next[dst] {
                    if !next[dst].is_finite() {
                        touched.push(dst);
                    }
                    next[dst] = v;
                    from[dst] = s as u32;
                }
            }
        }
        for &s in &active {
            score[s] = f32::NEG_INFINITY;
        }
        let mut frame_back = Vec::with_capacity(touched.len());
        let mut next_active = Vec::with_capacity(touched.len());
        for &dst in &touched {
            let v = next[dst] + cache.score(gmms, scale, states[dst].pdf, x);
            next[dst] = f32::NEG_INFINITY;
            if v.is_finite() {
                score[dst] = v;
                next_active.push(dst);
                frame_back.push((dst as u32, from[dst]));
            }
        }
        if next_active.is_empty() {
            return None;
        }
        frame_back.sort_unstable_by_key(|&(s, _)| s);
        back.push(frame_back);
        active = next_active;
    }
    let (mut st, _) = active
        .iter()
        .filter_map(|&s| {
            let total = score[s] + states[s].exit;
            total.is_finite().then_some((s as u32, total))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    let mut path = vec![0u32; num_frames];
    for t in (0..num_frames).rev() {
        path[t] = st;
        if t > 0 {
            let idx = back[t].binary_search_by_key(&st, |&(s, _)| s).ok()?;
            st = back[t][idx].1;
        }
    }
    Some(path)
}
