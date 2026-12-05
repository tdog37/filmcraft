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

use std::collections::{BTreeSet, HashMap};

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

/// The frames `[first, last]` of each word, or `None` when no path through the piece was found.
pub fn align(model: &Model, s: &Settings, words: &[Word], frames: &[Vec<f32>]) -> Option<Vec<(usize, usize)>> {
    if words.is_empty() || frames.is_empty() {
        return None;
    }
    let (states, entry) = graph(model, s, words)?;
    for beam in [s.beam, s.retry_beam, f32::INFINITY] {
        if let Some(path) = viterbi(model.gmms, s.acoustic_scale, &states, &entry, frames, beam) {
            let mut out: Vec<Option<(usize, usize)>> = vec![None; words.len()];
            for (t, st) in path.iter().enumerate() {
                if let Some(w) = states[*st].word {
                    let e = out[w].get_or_insert((t, t));
                    e.1 = t;
                }
            }
            return out.into_iter().collect();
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
    for (n, &(phone, word)) in g.nodes.iter().enumerate() {
        let topo = model.transitions.topology(phone)?;
        for &l in &left[n] {
            for &r in &right[n] {
                let base = states.len();
                let mut pdfs = Vec::with_capacity(topo.len());
                for st in topo {
                    if let Some(class) = st.pdf_class {
                        pdfs.push(Some(model.tree.pdf(&model.tree.context(l, phone, r), class)?));
                    } else {
                        pdfs.push(None);
                    }
                }
                // emitting states are numbered in topology order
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
                    let mut out = Vec::new();
                    for (i, &(to, _)) in st.transitions.iter().enumerate() {
                        let p = lp(i)?;
                        let w =
                            if to == h { s.self_loop_scale * p } else { s.transition_scale * (p - ln(1.0 - self_p)) + s.self_loop_scale * ln(1.0 - self_p) };
                        match index.get(to).copied().flatten() {
                            Some(t) => out.push((t, w)),
                            None => exits.push((me, w)),
                        }
                    }
                    states.push(State { pdf, word, out, exit: f32::NEG_INFINITY });
                }
                let entry = index.first().copied().flatten()?;
                hmms.insert((n, l, r), (entry, exits));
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

/// The best state sequence (one state per frame) within `beam`, or `None` when no path ends.
fn viterbi(gmms: &Gmms, scale: f32, states: &[State], entry: &[(usize, f32)], frames: &[Vec<f32>], beam: f32) -> Option<Vec<usize>> {
    let n = states.len();
    let mut score = vec![f32::NEG_INFINITY; n];
    let mut next = vec![f32::NEG_INFINITY; n];
    let mut from = vec![usize::MAX; n];
    // per frame: (state, the state before it)
    let mut back: Vec<Vec<(usize, usize)>> = Vec::with_capacity(frames.len());
    let mut cache: HashMap<usize, f32> = HashMap::new();
    let ac = |pdf: usize, x: &[f32], cache: &mut HashMap<usize, f32>| *cache.entry(pdf).or_insert_with(|| scale * gmms.log_likelihood(pdf, x));
    let mut active: Vec<usize> = Vec::new();
    let mut seen = vec![false; n];
    for &(st, w) in entry {
        if w > score[st] {
            score[st] = w;
            from[st] = usize::MAX;
        }
        if !seen[st] {
            seen[st] = true;
            active.push(st);
        }
    }
    for st in &active {
        score[*st] += ac(states[*st].pdf, &frames[0], &mut cache);
    }
    back.push(active.iter().map(|&s| (s, usize::MAX)).collect());
    for x in frames.iter().skip(1) {
        cache.clear();
        let best = active.iter().map(|&s| score[s]).fold(f32::NEG_INFINITY, f32::max);
        if best == f32::NEG_INFINITY {
            return None;
        }
        let mut touched: Vec<usize> = Vec::new();
        for &s in &active {
            if score[s] < best - beam {
                continue;
            }
            for &(t, w) in &states[s].out {
                let v = score[s] + w;
                if v > next[t] {
                    if next[t] == f32::NEG_INFINITY {
                        touched.push(t);
                    }
                    next[t] = v;
                    from[t] = s;
                }
            }
        }
        for &s in &active {
            score[s] = f32::NEG_INFINITY;
        }
        let mut frame_back = Vec::with_capacity(touched.len());
        for &t in &touched {
            score[t] = next[t] + ac(states[t].pdf, x, &mut cache);
            next[t] = f32::NEG_INFINITY;
            frame_back.push((t, from[t]));
        }
        back.push(frame_back);
        active = touched;
    }
    let (mut st, total) = active.iter().map(|&s| (s, score[s] + states[s].exit)).max_by(|a, b| a.1.total_cmp(&b.1))?;
    if total == f32::NEG_INFINITY {
        return None;
    }
    let mut path = vec![0; frames.len()];
    for t in (0..frames.len()).rev() {
        path[t] = st;
        if t > 0 {
            st = back[t].iter().find(|(s, _)| *s == st).map(|&(_, f)| f)?;
        }
    }
    Some(path)
}
