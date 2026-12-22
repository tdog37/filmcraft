//! Reading the acoustic model's files: Kaldi's binary object format, the transition model (HMM
//! topology and transition probabilities), the diagonal-covariance GMMs and the context tree.
//!
//! Sources: the Kaldi documentation (<https://kaldi-asr.org/doc/io.html>, `hmm.html`,
//! `tree_externals.html`, `tree_internals.html`, `model.html`), and the model files themselves,
//! read against the text form Kaldi's own tools print for them (run as separate programs).
//!
//! Binary layout, as found: a file starts with `\0B`; a token is ASCII ending in one space; an
//! integer is a size byte (4 for a signed 32-bit integer, 0xFC for an unsigned one) and its
//! little-endian bytes; a float is a size byte (4 or 8) and its bytes; an integer vector is one
//! size byte, a count and the raw values; a float vector is `FV `/`DV `, a count and the raw
//! values; a matrix is `FM `/`DM `, rows, columns and the raw values row by row.

use std::collections::HashMap;

use craft_asr::transcribe::SpeechError;

fn bad(what: impl std::fmt::Display) -> SpeechError {
    SpeechError::Model(format!("aligner model: {what}"))
}

/// A cursor over a Kaldi binary object.
pub struct Reader<'a> {
    d: &'a [u8],
    o: usize,
}

impl<'a> Reader<'a> {
    /// A reader past the binary header.
    pub fn new(d: &'a [u8]) -> Result<Self, SpeechError> {
        if !d.starts_with(b"\0B") {
            return Err(bad("not a binary Kaldi file"));
        }
        Ok(Self { d, o: 2 })
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], SpeechError> {
        let end = self.o.checked_add(n).ok_or_else(|| bad("file offset overflow"))?;
        let s = self.d.get(self.o..end).ok_or_else(|| bad("file ends early"))?;
        self.o = end;
        Ok(s)
    }

    fn remaining(&self) -> usize {
        self.d.len().saturating_sub(self.o)
    }

    /// The next token.
    pub fn token(&mut self) -> Result<&'a str, SpeechError> {
        let rest = self.d.get(self.o..).ok_or_else(|| bad("file ends early"))?;
        let skip = rest.iter().position(|b| !b.is_ascii_whitespace()).unwrap_or(rest.len());
        self.o += skip;
        let rest = self.d.get(self.o..).ok_or_else(|| bad("file ends early"))?;
        let n = rest.iter().position(u8::is_ascii_whitespace).ok_or_else(|| bad("token without an end"))?;
        let t = std::str::from_utf8(&rest[..n]).map_err(|_| bad("token is not text"))?;
        self.o += n + 1;
        Ok(t)
    }

    /// The next token, without moving on.
    pub fn peek(&mut self) -> Result<&'a str, SpeechError> {
        let o = self.o;
        let t = self.token();
        self.o = o;
        t
    }

    /// The next token, which must be `t`.
    pub fn expect(&mut self, t: &str) -> Result<(), SpeechError> {
        let got = self.token()?;
        if got == t { Ok(()) } else { Err(bad(format!("expected {t}, found {got}"))) }
    }

    /// A 32-bit integer (signed or unsigned).
    pub fn int(&mut self) -> Result<i32, SpeechError> {
        let size = self.take(1)?[0];
        if size != 4 && size != 0xFC {
            return Err(bad(format!("unexpected integer size {size}")));
        }
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// A non-negative count.
    pub fn count(&mut self) -> Result<usize, SpeechError> {
        usize::try_from(self.int()?).map_err(|_| bad("negative count"))
    }

    /// A float (stored as 32 or 64 bits).
    pub fn float(&mut self) -> Result<f32, SpeechError> {
        match self.take(1)?[0] {
            4 => {
                let b = self.take(4)?;
                Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            8 => {
                let b = self.take(8)?;
                Ok(f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32)
            }
            s => Err(bad(format!("unexpected float size {s}"))),
        }
    }

    /// An integer vector.
    pub fn int_vec(&mut self) -> Result<Vec<i32>, SpeechError> {
        if self.take(1)?[0] != 4 {
            return Err(bad("unexpected integer vector element size"));
        }
        let b = self.take(4)?;
        let n = usize::try_from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])).map_err(|_| bad("negative count"))?;
        let bytes = n.checked_mul(4).ok_or_else(|| bad("integer vector too large"))?;
        let raw = self.take(bytes)?;
        let mut out = Vec::new();
        out.try_reserve_exact(n).map_err(|_| bad("out of memory reading integer vector"))?;
        out.extend(raw.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)));
        Ok(out)
    }

    fn floats(&mut self, n: usize, double: bool) -> Result<Vec<f32>, SpeechError> {
        let stride = if double { 8 } else { 4 };
        let bytes = n.checked_mul(stride).ok_or_else(|| bad("float array too large"))?;
        let raw = self.take(bytes)?;
        let mut out = Vec::new();
        out.try_reserve_exact(n).map_err(|_| bad("out of memory reading float array"))?;
        if double {
            out.extend(raw.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c) as f32));
        } else {
            out.extend(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)));
        }
        Ok(out)
    }

    /// A float vector.
    pub fn vector(&mut self) -> Result<Vec<f32>, SpeechError> {
        let double = match self.token()? {
            "FV" => false,
            "DV" => true,
            t => return Err(bad(format!("expected a vector, found {t}"))),
        };
        let n = self.count()?;
        self.floats(n, double)
    }

    /// A matrix: rows, columns and the values row by row.
    pub fn matrix(&mut self) -> Result<Matrix, SpeechError> {
        let double = match self.token()? {
            "FM" => false,
            "DM" => true,
            t => return Err(bad(format!("expected a matrix, found {t}"))),
        };
        let rows = self.count()?;
        let cols = self.count()?;
        let elems = rows.checked_mul(cols).ok_or_else(|| bad("matrix dimensions overflow"))?;
        Ok(Matrix { rows, cols, data: self.floats(elems, double)? })
    }
}

/// A dense matrix, row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Matrix {
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
}

/// One state of an HMM topology: the pdf-class it emits (`None`: the final, non-emitting state)
/// and its transitions (next state, initial probability).
#[derive(Clone, Debug, PartialEq)]
pub struct HmmState {
    pub pdf_class: Option<usize>,
    pub transitions: Vec<(usize, f32)>,
}

/// The transition model: each phone's HMM topology, the transition-states (phone, HMM state,
/// pdf) and the log probability of every transition.
#[derive(Clone, Debug)]
pub struct TransitionModel {
    /// The topology of each phone (index: phone id).
    topology: Vec<Option<std::sync::Arc<Vec<HmmState>>>>,
    /// Transition-state (1-based) of (phone, HMM state, pdf).
    states: HashMap<(usize, usize, usize), usize>,
    /// The first transition-id of each transition-state (index: transition-state).
    first_id: Vec<usize>,
    /// Log probability of each transition-id (index 0 unused).
    log_probs: Vec<f32>,
}

fn try_vec<T>(n: usize, remaining: usize, min_bytes: usize, what: &str) -> Result<Vec<T>, SpeechError> {
    if min_bytes > 0 && n > remaining / min_bytes {
        return Err(bad(format!("{what} count exceeds file size")));
    }
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| bad(format!("out of memory for {what}")))?;
    Ok(v)
}

impl TransitionModel {
    pub fn read(r: &mut Reader) -> Result<Self, SpeechError> {
        r.expect("<TransitionModel>")?;
        r.expect("<Topology>")?;
        let phones = r.int_vec()?;
        let phone2idx = r.int_vec()?;
        let n = r.count()?;
        let mut entries = try_vec(n, r.remaining(), 5, "topology entries")?;
        for _ in 0..n {
            let states = r.count()?;
            let mut e = try_vec(states, r.remaining(), 10, "topology states")?;
            for _ in 0..states {
                let pdf = r.int()?;
                let t = r.count()?;
                let mut tr = try_vec(t, r.remaining(), 10, "topology transitions")?;
                for _ in 0..t {
                    let to = r.count()?;
                    tr.push((to, r.float()?));
                }
                e.push(HmmState { pdf_class: usize::try_from(pdf).ok(), transitions: tr });
            }
            entries.push(std::sync::Arc::new(e));
        }
        r.expect("</Topology>")?;
        let mut max_phone = 0usize;
        for &p in &phones {
            let p = usize::try_from(p).map_err(|_| bad("negative phone id"))?;
            max_phone = max_phone.max(p);
        }
        if max_phone >= phone2idx.len() && !phones.is_empty() {
            return Err(bad("phone id out of range"));
        }
        let mut topology = Vec::new();
        topology.try_reserve_exact(max_phone.saturating_add(1)).map_err(|_| bad("out of memory for phone topology"))?;
        topology.resize(max_phone.saturating_add(1), None);
        for &p in &phones {
            let p = p as usize;
            let i = phone2idx.get(p).and_then(|&i| usize::try_from(i).ok()).ok_or_else(|| bad("phone without a topology"))?;
            topology[p] = Some(entries.get(i).ok_or_else(|| bad("topology index out of range"))?.clone());
        }
        r.expect("<Triples>")?;
        let n = r.count()?;
        if n > r.remaining() / 15 {
            return Err(bad("transition triple count exceeds file size"));
        }
        let mut states = HashMap::new();
        states.try_reserve(n).map_err(|_| bad("out of memory for transition states"))?;
        let mut first_id = Vec::new();
        let len = n.checked_add(2).ok_or_else(|| bad("too many transition states"))?;
        first_id.try_reserve_exact(len).map_err(|_| bad("out of memory for transition table"))?;
        first_id.resize(len, 0);
        let mut next = 1usize;
        for s in 1..=n {
            let (phone, hmm, pdf) = (r.count()?, r.count()?, r.count()?);
            states.insert((phone, hmm, pdf), s);
            first_id[s] = next;
            let topo = topology.get(phone).and_then(Option::as_ref).ok_or_else(|| bad("transition-state of an unknown phone"))?;
            let deg = topo.get(hmm).ok_or_else(|| bad("transition-state of an unknown HMM state"))?.transitions.len();
            next = next.checked_add(deg).ok_or_else(|| bad("too many transitions"))?;
        }
        first_id[n + 1] = next;
        r.expect("</Triples>")?;
        r.expect("<LogProbs>")?;
        let log_probs = r.vector()?;
        if log_probs.len() != next {
            return Err(bad(format!("{} transition probabilities for {} transitions", log_probs.len(), next - 1)));
        }
        r.expect("</LogProbs>")?;
        r.expect("</TransitionModel>")?;
        Ok(Self { topology, states, first_id, log_probs })
    }

    /// Verify every transition-state pdf is in `0..num_pdfs`.
    pub fn validate_pdfs(&self, num_pdfs: usize) -> Result<(), SpeechError> {
        if self.states.keys().any(|&(_, _, pdf)| pdf >= num_pdfs) {
            return Err(bad("transition model references a pdf outside the GMMs"));
        }
        Ok(())
    }

    /// The HMM topology of `phone`.
    pub fn topology(&self, phone: usize) -> Option<&[HmmState]> {
        self.topology.get(phone).and_then(Option::as_ref).map(|t| t.as_slice())
    }

    /// Log probability of transition `index` out of HMM state `hmm` of `phone` emitting `pdf`.
    pub fn log_prob(&self, phone: usize, hmm: usize, pdf: usize, index: usize) -> Option<f32> {
        let s = *self.states.get(&(phone, hmm, pdf))?;
        let start = self.first_id[s];
        let end = *self.first_id.get(s + 1)?;
        if index >= end.saturating_sub(start) {
            return None;
        }
        self.log_probs.get(start + index).copied()
    }
}

/// The acoustic model: one diagonal-covariance GMM per pdf, stored as Kaldi stores it (per
/// component: gconst, means times inverse variances, inverse variances), so a component's log
/// likelihood is `gconst + Σ (mean·ivar)·x − ½ Σ ivar·x²` (`model.html`).
#[derive(Clone, Debug)]
pub struct Gmms {
    pub dim: usize,
    /// Per pdf: the range of its components.
    pdfs: Vec<std::ops::Range<usize>>,
    gconsts: Vec<f32>,
    means_invvars: Vec<f32>,
    inv_vars: Vec<f32>,
}

impl Gmms {
    pub fn read(r: &mut Reader) -> Result<Self, SpeechError> {
        r.expect("<DIMENSION>")?;
        let dim = r.count()?;
        r.expect("<NUMPDFS>")?;
        let n = r.count()?;
        let pdfs = try_vec(n, r.remaining(), 16, "GMM pdfs")?;
        let mut g = Self { dim, pdfs, gconsts: Vec::new(), means_invvars: Vec::new(), inv_vars: Vec::new() };
        for _ in 0..n {
            r.expect("<DiagGMM>")?;
            let gc = if r.peek()? == "<GCONSTS>" {
                r.expect("<GCONSTS>")?;
                Some(r.vector()?)
            } else {
                None
            };
            r.expect("<WEIGHTS>")?;
            let weights = r.vector()?;
            r.expect("<MEANS_INVVARS>")?;
            let m = r.matrix()?;
            r.expect("<INV_VARS>")?;
            let v = r.matrix()?;
            r.expect("</DiagGMM>")?;
            let comps = weights.len();
            if m.cols != dim || v.cols != dim || m.rows != comps || v.rows != comps {
                return Err(bad("GMM sizes do not agree"));
            }
            let gc = match gc {
                Some(gc) if gc.len() == comps => gc,
                Some(_) => return Err(bad("GMM gconsts length does not agree")),
                None => compute_gconsts(dim, &weights, &m, &v),
            };
            let a = g.gconsts.len();
            g.gconsts.extend(gc);
            g.means_invvars.extend(m.data);
            g.inv_vars.extend(v.data.into_iter().map(|iv| 0.5 * iv));
            g.pdfs.push(a..g.gconsts.len());
        }
        Ok(g)
    }

    pub fn num_pdfs(&self) -> usize {
        self.pdfs.len()
    }

    /// Log likelihood of feature vector `x` under pdf `pdf`.
    pub fn log_likelihood(&self, pdf: usize, x: &[f32]) -> f32 {
        let Some(range) = self.pdfs.get(pdf) else {
            return f32::NEG_INFINITY;
        };
        let d = self.dim;
        if x.len() < d || range.is_empty() {
            return f32::NEG_INFINITY;
        }
        let mut best = f32::NEG_INFINITY;
        let mut sum_exp = 0.0f32;
        for c in range.clone() {
            let (m, hv) = (&self.means_invvars[c * d..(c + 1) * d], &self.inv_vars[c * d..(c + 1) * d]);
            let mut s = self.gconsts[c];
            for k in 0..d {
                let xk = x[k];
                s += xk * (m[k] - hv[k] * xk);
            }
            if !s.is_finite() {
                continue;
            }
            if s > best {
                if best.is_finite() {
                    sum_exp = sum_exp * (best - s).exp() + 1.0;
                } else {
                    sum_exp = 1.0;
                }
                best = s;
            } else {
                sum_exp += (s - best).exp();
            }
        }
        if !best.is_finite() || sum_exp <= 0.0 {
            return f32::NEG_INFINITY;
        }
        best + sum_exp.ln()
    }
}

fn compute_gconsts(dim: usize, weights: &[f32], means_invvars: &Matrix, inv_vars: &Matrix) -> Vec<f32> {
    let base = -0.5 * dim as f32 * std::f32::consts::TAU.ln();
    (0..weights.len())
        .map(|c| {
            let w = weights[c];
            if !(w.is_finite() && w > 0.0) {
                return f32::NEG_INFINITY;
            }
            let m = means_invvars.row(c);
            let v = inv_vars.row(c);
            let mut sum = 0.0f32;
            for k in 0..dim {
                if !(v[k].is_finite() && v[k] > 0.0) {
                    return f32::NEG_INFINITY;
                }
                sum += v[k].ln() - (m[k] * m[k]) / v[k];
            }
            w.ln() + base + 0.5 * sum
        })
        .collect()
}

/// The context tree (`tree_externals.html`): maps a phone in its context and an HMM state's
/// pdf-class to a pdf.
#[derive(Clone, Debug)]
pub struct Tree {
    /// Context width (3: the phone before, the phone, the phone after).
    pub width: usize,
    /// Position of the phone itself in the context.
    pub central: usize,
    map: EventMap,
}

#[derive(Clone, Debug)]
enum EventMap {
    Null,
    /// A leaf: the pdf.
    Constant(usize),
    /// One branch per value of `key`.
    Table {
        key: i32,
        table: Vec<EventMap>,
    },
    /// `yes` when the value of `key` is in `values`.
    Split {
        key: i32,
        values: Vec<i32>,
        yes: Box<EventMap>,
        no: Box<EventMap>,
    },
}

impl EventMap {
    fn read(r: &mut Reader, depth: usize) -> Result<Self, SpeechError> {
        if depth > 10_000 {
            return Err(bad("context tree too deep"));
        }
        match r.token()? {
            "NULL" => Ok(EventMap::Null),
            "CE" => Ok(EventMap::Constant(r.count()?)),
            "TE" => {
                let key = r.int()?;
                let n = r.count()?;
                r.expect("(")?;
                let mut table = try_vec(n, r.remaining(), 3, "tree table")?;
                for _ in 0..n {
                    table.push(EventMap::read(r, depth + 1)?);
                }
                r.expect(")")?;
                Ok(EventMap::Table { key, table })
            }
            "SE" => {
                let key = r.int()?;
                let mut values = r.int_vec()?;
                values.sort_unstable();
                values.dedup();
                r.expect("{")?;
                let yes = Box::new(EventMap::read(r, depth + 1)?);
                let no = Box::new(EventMap::read(r, depth + 1)?);
                r.expect("}")?;
                Ok(EventMap::Split { key, values, yes, no })
            }
            t => Err(bad(format!("unknown tree node {t}"))),
        }
    }

    fn get(&self, value: &dyn Fn(i32) -> Option<i32>) -> Option<usize> {
        let mut m = self;
        loop {
            match m {
                EventMap::Null => return None,
                EventMap::Constant(p) => return Some(*p),
                EventMap::Table { key, table } => m = table.get(usize::try_from(value(*key)?).ok()?)?,
                EventMap::Split { key, values, yes, no } => m = if values.binary_search(&value(*key)?).is_ok() { yes } else { no },
            }
        }
    }
}

impl Tree {
    pub fn read(r: &mut Reader) -> Result<Self, SpeechError> {
        r.expect("ContextDependency")?;
        let width = r.count()?;
        let central = r.count()?;
        r.expect("ToPdf")?;
        let map = EventMap::read(r, 0)?;
        // only the phone either side can be context: a window of up to three phones
        if width == 0 || central >= width || central > 1 || width - central > 2 {
            return Err(bad("context tree wider than one phone either side"));
        }
        Ok(Self { width, central, map })
    }

    /// Verify every constant leaf pdf in the tree is in `0..num_pdfs`.
    pub fn validate_pdfs(&self, num_pdfs: usize) -> Result<(), SpeechError> {
        let mut stack = vec![&self.map];
        while let Some(node) = stack.pop() {
            match node {
                EventMap::Null => {}
                EventMap::Constant(p) if *p >= num_pdfs => {
                    return Err(bad("context tree references a pdf outside the GMMs"));
                }
                EventMap::Constant(_) => {}
                EventMap::Table { table, .. } => stack.extend(table.iter()),
                EventMap::Split { yes, no, .. } => {
                    stack.push(yes);
                    stack.push(no);
                }
            }
        }
        Ok(())
    }

    /// The context the tree looks at for `phone` between `left` and `right`.
    pub fn context(&self, left: usize, phone: usize, right: usize) -> Vec<usize> {
        let all = [left, phone, right];
        all[1 - self.central..1 - self.central + self.width].to_vec()
    }

    /// The pdf of pdf-class `class` of the phone at the centre of `context` (phone ids; 0: no
    /// phone, at the edge of an utterance).
    pub fn pdf(&self, context: &[usize], class: usize) -> Option<usize> {
        self.map.get(&|key| {
            if key == -1 { i32::try_from(class).ok() } else { usize::try_from(key).ok().and_then(|k| context.get(k)).and_then(|&p| i32::try_from(p).ok()) }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int(v: i32) -> Vec<u8> {
        let mut b = vec![4];
        b.extend(v.to_le_bytes());
        b
    }

    #[test]
    fn a_tree_is_read_and_looked_up() {
        // centre phone 1 is context-independent; centre phone 2 splits on the phone before it
        let mut f = b"\0BContextDependency ".to_vec();
        f.extend(int(3));
        f.extend(int(1));
        f.extend(b"ToPdf TE ");
        f.extend(int(1));
        f.extend([0xFC, 3, 0, 0, 0]);
        f.extend(b"( NULL CE ");
        f.extend(int(7));
        f.extend(b"SE ");
        f.extend(int(0));
        f.extend([4, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0]);
        f.extend(b"{ CE ");
        f.extend(int(8));
        f.extend(b"CE ");
        f.extend(int(9));
        f.extend(b"} ) ");
        let t = Tree::read(&mut Reader::new(&f).unwrap()).unwrap();
        assert_eq!((t.width, t.central), (3, 1));
        assert_eq!(t.pdf(&[0, 1, 2], 0), Some(7));
        assert_eq!(t.pdf(&[1, 2, 0], 0), Some(8));
        assert_eq!(t.pdf(&[0, 2, 0], 0), Some(9));
        assert_eq!(t.pdf(&[0, 0, 0], 0), None);
    }

    #[test]
    fn a_gmm_scores_its_mean_highest() {
        // one pdf, one component, mean 1, variance 1 (two dimensions)
        let mut f = b"\0B<DIMENSION> ".to_vec();
        f.extend(int(2));
        f.extend(b"<NUMPDFS> ");
        f.extend(int(1));
        f.extend(b"<DiagGMM> <GCONSTS> FV ");
        f.extend(int(1));
        let gconst = -std::f32::consts::TAU.ln() - 1.0; // −½(2·log 2π + 1 + 1)
        f.extend(gconst.to_le_bytes());
        f.extend(b"<WEIGHTS> FV ");
        f.extend(int(1));
        f.extend(1.0f32.to_le_bytes());
        for t in ["<MEANS_INVVARS> FM ", "<INV_VARS> FM "] {
            f.extend(t.as_bytes());
            f.extend(int(1));
            f.extend(int(2));
            f.extend(1.0f32.to_le_bytes());
            f.extend(1.0f32.to_le_bytes());
        }
        f.extend(b"</DiagGMM> ");
        let g = Gmms::read(&mut Reader::new(&f).unwrap()).unwrap();
        let at = |x: f32| g.log_likelihood(0, &[x, x]);
        assert!(at(1.0) > at(0.5) && at(1.0) > at(1.5));
        assert!((at(1.0) - gconst - 1.0).abs() < 1e-5, "{}", at(1.0));
    }
}
