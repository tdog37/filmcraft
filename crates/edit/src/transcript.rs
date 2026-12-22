//! Text-based editing: the sequence transcript and the edits made through it.
//!
//! Clip transcripts (`filmcraft_project::Transcript`) hold words in **media time**. The sequence
//! transcript ([`sequence_words`]) maps them through the audio track items that play them:
//!
//! - audio tracks are read top first (A1, A2…); a word is taken from the first track whose
//!   transcribed clip covers the word's midpoint, so a dialogue clip duplicated on two tracks (or a
//!   stereo pair split over two mono tracks) reads once;
//! - a word belongs to a clip when its midpoint, mapped through the clip's speed, falls inside the
//!   clip; its timeline bounds are clamped to the clip, so a word cut by an edit is shown cut;
//! - disabled clips, reversed clips and frame holds contribute no words (they don't play speech);
//! - a clip of a subclip reads the transcript of the media item the subclip comes from: track
//!   items, subclip ranges and transcripts all count in that media's time, so the clip's own
//!   source range picks the words and no offset applies.
//!
//! Text edits turn word ranges into timeline ranges ([`word_range`]) snapped outward to frames, then
//! reuse the ordinary [`crate::extract`] / [`crate::lift`] edits. Pause and filler-word removal
//! ([`find_pauses`], [`find_fillers`]) produce many ranges that [`ripple_delete_ranges`] removes in
//! one pass, right to left. Captions come from [`caption_blocks`].

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use filmcraft_project::{Caption, ClipId, ItemId, Project, Sequence, TrackId, TrackItem, Transcript};
use filmcraft_time::{FrameRate, TICKS_PER_SECOND, Tick, TimeRange};

use crate::EditCtx;

/// A word of the sequence transcript.
#[derive(Clone, Debug, PartialEq)]
pub struct SeqWord {
    pub text: String,
    /// Sequence time.
    pub start: Tick,
    pub end: Tick,
    /// The track item it is heard through, and the media item whose transcript holds the word
    /// (for a clip of a subclip, the subclip's media item).
    pub clip: ClipId,
    pub item: ItemId,
    /// Index of the word in that media item's transcript.
    pub index: usize,
    /// Audio track index (0 = A1).
    pub track: usize,
    pub speaker: Option<String>,
    pub confidence: f32,
    /// A paragraph boundary set by hand (`Word::para`).
    pub para: Option<bool>,
}

impl SeqWord {
    pub fn normalized(&self) -> String {
        filmcraft_project::transcript::normalize_word(&self.text)
    }
    pub fn range(&self) -> TimeRange {
        TimeRange::from_bounds(self.start, self.end.max(self.start))
    }
}

/// Transcripts by media item (as in `Project::transcripts`).
pub type Transcripts = BTreeMap<ItemId, Arc<Transcript>>;

fn ticks(t: f64) -> Tick {
    Tick(t.round() as i64)
}

fn has_animated_time_remap(it: &TrackItem) -> bool {
    it.effects.iter().any(|e| e.enabled && e.effect == "time_remap" && e.params.values().any(filmcraft_project::Param::is_animated))
}

fn clip_playable(it: &TrackItem) -> bool {
    it.enabled && !it.reverse && it.frame_hold.is_none() && it.speed.is_finite() && it.speed > 0.0 && !has_animated_time_remap(it)
}

fn track_audible(track: &filmcraft_project::Track, any_solo: bool) -> bool {
    track.enabled && !track.muted && (!any_solo || track.solo)
}

/// The sequence transcript: words of every transcribed clip on the audible audio tracks, in
/// sequence time order (see the module docs for the rules). `media_of` names the media item that
/// holds the transcript of a track item's item (`Project::resolve_media`: a subclip's media item);
/// an item it can't resolve keeps its own id.
pub fn sequence_words(seq: &Sequence, transcripts: &Transcripts, media_of: impl Fn(ItemId) -> Option<ItemId>) -> Vec<SeqWord> {
    let mut out = collect_sequence_words(seq, transcripts, None, &|i| Some(media_of(i).unwrap_or(i)), 0);
    out.sort_by_key(|w| (w.start, w.track));
    capitalise_sentence_starts(&mut out);
    out
}

/// Like [`sequence_words`], resolving subclips to their parent media and recursively flattening
/// nested / multi-camera sequences.
pub fn sequence_words_in_project(project: &Project, seq: &Sequence) -> Vec<SeqWord> {
    let mut out = collect_sequence_words(seq, &project.transcripts, Some(project), &|i| project.resolve_media(i).map(|r| r.0), 0);
    out.sort_by_key(|w| (w.start, w.track));
    capitalise_sentence_starts(&mut out);
    out
}

/// Fast O(clips) check for whether the sequence currently has at least one transcript word.
pub fn has_sequence_words(project: &Project, seq: &Sequence) -> bool {
    has_sequence_words_depth(project, seq, 0)
}

fn has_sequence_words_depth(project: &Project, seq: &Sequence, depth: usize) -> bool {
    if project.transcripts.is_empty() || depth > 8 {
        return false;
    }
    let any_solo = seq.audio_tracks.iter().any(|t| t.solo);
    for track in &seq.audio_tracks {
        if !track_audible(track, any_solo) {
            continue;
        }
        for it in &track.items {
            if !clip_playable(it) {
                continue;
            }
            if let Some((media_id, _, _)) = project.resolve_media(it.item) {
                let Some(tr) = project.transcripts.get(&media_id) else { continue };
                let media_end = it.source_in + ticks(it.duration.0 as f64 * it.speed);
                let to_tl = |m: Tick| it.start + ticks((m - it.source_in).0 as f64 / it.speed);
                for wi in tr.words_in(TimeRange::from_bounds(it.source_in, media_end.max(it.source_in))) {
                    let w = &tr.words[wi];
                    let (a, b) = (to_tl(w.start), to_tl(w.end.max(w.start)));
                    let mid = Tick(a.0 + (b.0 - a.0) / 2);
                    if mid >= it.start && mid < it.end() {
                        return true;
                    }
                }
            } else if let Some(nested) = project.sequence(it.item)
                && has_sequence_words_depth(project, nested, depth + 1)
            {
                let nested_words = collect_sequence_words(nested, &project.transcripts, Some(project), &|i| project.resolve_media(i).map(|r| r.0), depth + 1);
                let to_tl = |m: Tick| it.start + ticks((m - it.source_in).0 as f64 / it.speed);
                if nested_words.iter().any(|w| {
                    let (a, b) = (to_tl(w.start), to_tl(w.end.max(w.start)));
                    let mid = Tick(a.0 + (b.0 - a.0) / 2);
                    mid >= it.start && mid < it.end()
                }) {
                    return true;
                }
            }
        }
    }
    false
}

/// `media_of` names the media item whose transcript a track item reads, `None` for one that plays
/// no media of its own (a nested sequence, read through `project`).
fn collect_sequence_words(
    seq: &Sequence,
    transcripts: &Transcripts,
    project: Option<&Project>,
    media_of: &dyn Fn(ItemId) -> Option<ItemId>,
    depth: usize,
) -> Vec<SeqWord> {
    let mut out: Vec<SeqWord> = Vec::new();
    let any_solo = seq.audio_tracks.iter().any(|t| t.solo);
    // Deduplicate only duplicate/split-mono tracks of the SAME media item so multi-mic / dual-ISO
    // recordings (Host lav on A1, Guest lav on A2) keep every speaker's dialogue.
    let mut claimed: HashMap<ItemId, Coverage> = HashMap::new();
    for (ti, track) in seq.audio_tracks.iter().enumerate() {
        if !track_audible(track, any_solo) {
            continue;
        }
        let mut mine: HashMap<ItemId, Vec<TimeRange>> = HashMap::new();
        for it in &track.items {
            if !clip_playable(it) {
                continue;
            }
            if let Some(media_id) = media_of(it.item) {
                let Some(tr) = transcripts.get(&media_id) else { continue };
                mine.entry(media_id).or_default().push(it.range());
                let cov = claimed.get(&media_id);
                let speed = it.speed;
                let media_end = it.source_in + ticks(it.duration.0 as f64 * speed);
                let to_tl = |m: Tick| it.start + ticks((m - it.source_in).0 as f64 / speed);
                for wi in tr.words_in(TimeRange::from_bounds(it.source_in, media_end.max(it.source_in))) {
                    let w = &tr.words[wi];
                    let (a, b) = (to_tl(w.start), to_tl(w.end.max(w.start)));
                    let mid = Tick(a.0 + (b.0 - a.0) / 2);
                    if mid < it.start || mid >= it.end() || cov.is_some_and(|c| c.contains(mid)) {
                        continue;
                    }
                    out.push(SeqWord {
                        text: w.text.clone(),
                        start: a.max(it.start),
                        end: b.min(it.end()).max(a.max(it.start)),
                        clip: it.id,
                        item: media_id,
                        index: wi,
                        track: ti,
                        speaker: tr.speaker_name(w),
                        confidence: w.confidence,
                        para: w.para,
                    });
                }
            } else if depth < 8
                && let Some(proj) = project
                && let Some(nested) = proj.sequence(it.item)
            {
                let nested_words = collect_sequence_words(nested, transcripts, Some(proj), media_of, depth + 1);
                let speed = it.speed;
                let to_tl = |m: Tick| it.start + ticks((m - it.source_in).0 as f64 / speed);
                for nw in nested_words {
                    let (a, b) = (to_tl(nw.start), to_tl(nw.end.max(nw.start)));
                    let mid = Tick(a.0 + (b.0 - a.0) / 2);
                    if mid < it.start || mid >= it.end() || claimed.get(&nw.item).is_some_and(|c| c.contains(mid)) {
                        continue;
                    }
                    mine.entry(nw.item).or_default().push(it.range());
                    out.push(SeqWord { start: a.max(it.start), end: b.min(it.end()).max(a.max(it.start)), clip: it.id, track: ti, ..nw });
                }
            }
        }
        for (media_id, ranges) in mine {
            claimed.entry(media_id).or_default().add(ranges);
        }
    }
    out
}

/// Abbreviations whose full stop does not end a sentence (lower case, outer punctuation trimmed).
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "st", "sr", "jr", "vs", "e.g", "i.e", "cf", "approx", "u.s", "u.s.a", "u.k", "a.m", "p.m", "etc", "inc", "ltd", "corp",
    "fig", "no", "vol",
];

/// Whether `text` ends a sentence: a full stop, question or exclamation mark or an ellipsis at its
/// end (before any closing quote or bracket), unless it is an abbreviation such as "Mr.".
pub fn ends_sentence(text: &str) -> bool {
    let core = text.trim_end_matches(['"', '\'', '\u{201d}', '\u{2019}', ')', ']', '\u{bb}']);
    core.ends_with(['.', '?', '!', '\u{2026}', '\u{3002}', '\u{ff1f}', '\u{ff01}'])
        && !ABBREVIATIONS.contains(&filmcraft_project::transcript::normalize_word(core).as_str())
}

/// `text` with its first letter made a capital, when it starts with a lower-case letter (after
/// any opening quote or bracket) and has no capital anywhere: a word with one ("I", a name,
/// "iPhone") is left as it is, and so is one that starts with a digit.
fn with_capital(text: &str) -> Option<String> {
    if text.chars().any(char::is_uppercase) {
        return None;
    }
    let (at, first) = text.char_indices().find(|(_, c)| c.is_alphanumeric())?;
    first.is_lowercase().then(|| format!("{}{}{}", &text[..at], first.to_uppercase(), &text[at + first.len_utf8()..]))
}

/// Sentence starts in the sequence transcript read with a capital: the first word, a word after one
/// that ends a sentence, a new speaker's first word and a word after a paragraph break set by
/// hand. Removing words can leave a sentence starting with what was a word inside it, and a
/// correction can leave one in lower case; the clip's own words are not changed (the same word
/// may be heard mid-sentence through another clip, and the source view lists them as they are),
/// only how the sequence reads. A filler mark passes the start on to the word after it.
pub fn capitalise_sentence_starts(words: &mut [SeqWord]) {
    let mut start = true;
    for i in 0..words.len() {
        if i > 0 {
            let (before, w) = (&words[i - 1], &words[i]);
            let speaker = w.speaker != before.speaker;
            start = start || ends_sentence(&before.text) || speaker || w.para == Some(true);
        }
        if words[i].text == filmcraft_project::transcript::FILLER_MARK {
            continue;
        }
        if start && let Some(text) = with_capital(&words[i].text) {
            words[i].text = text;
        }
        start = false;
    }
}

/// A clip transcript as the Text panel's source view lists it: every word of the media item, in
/// **media time** (`clip` is unset and `track` is 0, since no track item plays it).
pub fn source_words(t: &Transcript, item: ItemId) -> Vec<SeqWord> {
    t.words
        .iter()
        .enumerate()
        .map(|(i, w)| SeqWord {
            text: w.text.clone(),
            start: w.start,
            end: w.end.max(w.start),
            clip: ClipId(0),
            item,
            index: i,
            track: 0,
            speaker: t.speaker_name(w),
            confidence: w.confidence,
            para: w.para,
        })
        .collect()
}

/// Sorted, disjoint, non-empty `[start, end)` ranges: a point lookup is a binary search, so a
/// project with many clips and words is not checked range by range for every word.
#[derive(Debug, Default)]
struct Coverage(Vec<(Tick, Tick)>);

impl Coverage {
    /// Merge `ranges` in (empty and negative ones cover nothing).
    fn add(&mut self, ranges: Vec<TimeRange>) {
        let mut all: Vec<(Tick, Tick)> = std::mem::take(&mut self.0);
        all.extend(ranges.into_iter().filter(|r| r.end() > r.start).map(|r| (r.start, r.end())));
        all.sort_unstable();
        for (a, b) in all {
            match self.0.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => self.0.push((a, b)),
            }
        }
    }

    fn contains(&self, t: Tick) -> bool {
        let i = self.0.partition_point(|r| r.0 <= t);
        i.checked_sub(1).and_then(|i| self.0.get(i)).is_some_and(|r| t < r.1)
    }
}

/// Index of the word being spoken at `t` (the last word starting at or before `t` whose end is
/// after `t`, including an overlapping word from another audio track).
pub fn word_at(words: &[SeqWord], t: Tick) -> Option<usize> {
    let n = words.partition_point(|w| w.start <= t);
    words[..n].iter().rposition(|w| t < w.end)
}

/// The sequence words and an index for repeated playhead lookups while they are unchanged.
#[derive(Default)]
pub struct WordLookup {
    words: Vec<SeqWord>,
    max_ends: Vec<Tick>,
}

impl WordLookup {
    /// Takes words in sequence order (nondecreasing start time), as returned by [`sequence_words`].
    pub fn new(words: Vec<SeqWord>) -> Self {
        // Leaves are word ends, padded to a power of two. Each parent holds the maximum end of
        // its children, so an entire earlier range can be ruled out with one comparison.
        let leaves = words.len().next_power_of_two();
        let mut max_ends = vec![Tick(i64::MIN); 2 * leaves];
        for (leaf, word) in max_ends[leaves..].iter_mut().zip(&words) {
            *leaf = word.end;
        }
        for i in (1..leaves).rev() {
            max_ends[i] = max_ends[2 * i].max(max_ends[2 * i + 1]);
        }
        Self { words, max_ends }
    }

    pub fn words(&self) -> &[SeqWord] {
        &self.words
    }

    /// Like [`word_at`], but checks only logarithmically many starts and ranges, even on overlap.
    pub fn word_at(&self, t: Tick) -> Option<usize> {
        self.word_at_with_probe(t, || {})
    }

    // The probe lets unit tests count inspected boundaries; optimized builds inline the no-op.
    fn word_at_with_probe(&self, t: Tick, mut probe: impl FnMut()) -> Option<usize> {
        let first_future = self.words.partition_point(|word| {
            probe();
            word.start <= t
        });
        let leaves = self.max_ends.len() / 2;
        let mut node = leaves + first_future.checked_sub(1)?;
        let mut still_playing = |i: usize| {
            probe();
            t < self.max_ends[i]
        };
        if still_playing(node) {
            return Some(node - leaves);
        }
        // Ascending from the latest eligible leaf visits its earlier siblings from nearest to
        // farthest. No sibling on the right can qualify: it starts after the playhead.
        while node > 1 {
            if node & 1 != 0 && still_playing(node - 1) {
                node -= 1;
                // This range contains a match. Descend right first to find the last active word.
                while node < leaves {
                    let right = 2 * node + 1;
                    node = if still_playing(right) { right } else { right - 1 };
                }
                return Some(node - leaves);
            }
            node /= 2;
        }
        None
    }
}

/// Paragraphs (Text panel segments): runs of words split where the speaker changes or at a pause
/// of at least `gap`, unless the word says otherwise (`para`: a split or a join made by hand).
pub fn paragraphs(words: &[SeqWord], gap: Tick) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut a = 0;
    for i in 1..=words.len() {
        let split = i == words.len()
            || match words[i].para {
                Some(by_hand) => by_hand,
                None => words[i].speaker != words[i - 1].speaker || words[i].start - words[i - 1].end >= gap,
            };
        if split {
            if a < i {
                out.push(a..i);
            }
            a = i;
        }
    }
    out
}

/// How [`search_with`] compares words (Text panel ▸ Search settings).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchOptions {
    /// The last query word must be the whole word, not the start of one.
    pub whole_word: bool,
    /// Capitals must match.
    pub match_case: bool,
}

/// `s` without the punctuation and symbols around it, capitals and combining marks kept.
fn trim_word(s: &str) -> String {
    let s = s.trim_start_matches(|c: char| !c.is_alphanumeric());
    s.trim_end_matches(|c: char| !c.is_alphanumeric() && !filmcraft_project::transcript::is_combining_mark(c)).to_string()
}

/// Matches of `query` (one or more words, case and punctuation ignored; the last query word may be
/// a prefix) as word index ranges.
pub fn search(words: &[SeqWord], query: &str) -> Vec<std::ops::Range<usize>> {
    search_with(words, query, SearchOptions::default())
}

/// [`search`] with the Text panel's search settings.
pub fn search_with(words: &[SeqWord], query: &str, options: SearchOptions) -> Vec<std::ops::Range<usize>> {
    let form: fn(&str) -> String = if options.match_case { trim_word } else { filmcraft_project::transcript::normalize_word };
    let q: Vec<String> = query.split_whitespace().map(form).filter(|s| !s.is_empty()).collect();
    if q.is_empty() {
        return Vec::new();
    }
    let norm: Vec<String> = words.iter().map(|w| form(&w.text)).collect();
    let m = q.len();
    // The leading query words must match whole words; the last may be a prefix. Find every
    // occurrence of the leading words in one pass (KMP: a mismatch never restarts the query).
    let (lead, last) = (&q[..m - 1], &q[m - 1]);
    let mut fail = vec![0usize; lead.len()];
    for i in 1..lead.len() {
        let mut k = fail[i - 1];
        while k > 0 && lead[i] != lead[k] {
            k = fail[k - 1];
        }
        fail[i] = k + usize::from(lead[i] == lead[k]);
    }
    let mut starts = Vec::new();
    if lead.is_empty() {
        starts.extend(0..norm.len());
    } else {
        let mut k = 0;
        for (j, w) in norm.iter().enumerate() {
            while k > 0 && *w != lead[k] {
                k = fail[k - 1];
            }
            k += usize::from(*w == lead[k]);
            if k == lead.len() {
                starts.push(j + 1 - k);
                k = fail[k - 1];
            }
        }
    }
    let ends = |w: &String| if options.whole_word { w == last } else { w.starts_with(last.as_str()) };
    starts.into_iter().filter(|&i| norm.get(i + m - 1).is_some_and(ends)).map(|i| i..i + m).collect()
}

/// A word's text with a search match in it replaced: `first` and `last` are the texts of the first
/// and last matched words, `query_last` the last query word as typed. What the match did not
/// cover stays: the punctuation before the first word, the rest of a word matched by its start
/// (`rentals.` for `rental`) and the punctuation after it.
pub fn replaced_text(first: &str, last: &str, query_last: &str, with: &str) -> String {
    let lead: String = first.chars().take_while(|c| !c.is_alphanumeric()).collect();
    let tail_at = last.char_indices().rev().take_while(|(_, c)| !c.is_alphanumeric()).last().map_or(last.len(), |(i, _)| i);
    let core_at = last.char_indices().find(|(_, c)| c.is_alphanumeric()).map_or(tail_at, |(i, _)| i).min(tail_at);
    // the match is counted lowercased (as the search compares), then in the word's own characters:
    // lowercasing can make one character two (`İ`)
    let matched = trim_word(query_last).chars().flat_map(char::to_lowercase).count();
    let mut covered = 0;
    let rest: String = last[core_at..tail_at]
        .chars()
        .skip_while(|c| {
            let skip = covered < matched;
            covered += c.to_lowercase().count();
            skip
        })
        .collect();
    format!("{lead}{with}{rest}{}", &last[tail_at..])
}

/// Timeline range of words `a..=b`, snapped outward to frames.
pub fn word_range(words: &[SeqWord], a: usize, b: usize, rate: FrameRate) -> Option<TimeRange> {
    let (a, b) = (a.min(b), a.max(b));
    let s = words.get(a)?.start;
    let e = words.get(a..=b)?.iter().map(|w| w.end).max()?;
    let s = rate.snap(s);
    let mut e2 = rate.snap(e);
    if e2 < e || e2 <= s {
        e2 += rate.frame_duration();
    }
    Some(TimeRange::from_bounds(s, e2))
}

/// Media range of words `a..=b` of a clip transcript, snapped outward to the media's frames (for
/// Source-monitor In/Out from a text selection).
pub fn media_word_range(t: &Transcript, a: usize, b: usize, rate: FrameRate) -> Option<TimeRange> {
    let (a, b) = (a.min(b), a.max(b));
    let (s, e) = (t.words.get(a)?.start, t.words.get(b)?.end);
    let s = rate.snap(s);
    let mut e2 = rate.snap(e);
    if e2 < e || e2 <= s {
        e2 += rate.frame_duration();
    }
    Some(TimeRange::from_bounds(s, e2))
}

/// A pause in the transcript: the silence after word `after`, up to the next word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pause {
    pub after: usize,
    pub start: Tick,
    pub end: Tick,
}

/// The silences between words: for each word after the first, the time from the latest end of
/// the words before it to its start, with the index of the word before it. A word heard on a lower
/// track can last through words of a higher one: the time it covers is not a silence.
fn gaps(words: &[SeqWord]) -> impl Iterator<Item = (usize, Tick, Tick)> + '_ {
    let mut covered = words.first().map_or(Tick::ZERO, |w| w.end);
    words.iter().enumerate().skip(1).filter_map(move |(i, w)| {
        let gap = (w.start > covered).then_some((i - 1, covered, w.start));
        covered = covered.max(w.end);
        gap
    })
}

/// The pauses between consecutive words that last at least `min` (Text panel: shown as `[...]`).
pub fn pauses(words: &[SeqWord], min: Tick) -> Vec<Pause> {
    gaps(words).filter(|(_, a, b)| *b - *a >= min).map(|(after, start, end)| Pause { after, start, end }).collect()
}

/// Pauses between consecutive words of at least `min`, as the ranges to remove: each keeps `keep`
/// of silence next to both words and is snapped inward to frames (pauses shorter than one frame
/// after that are skipped).
pub fn find_pauses(words: &[SeqWord], min: Tick, keep: Tick, rate: FrameRate) -> Vec<TimeRange> {
    pause_ranges(words, min, keep, rate).into_iter().map(|(_, r)| r).collect()
}

/// [`find_pauses`] with the index of the word each pause follows.
pub fn pause_ranges(words: &[SeqWord], min: Tick, keep: Tick, rate: FrameRate) -> Vec<(usize, TimeRange)> {
    let mut out = Vec::new();
    for (i, a, b) in gaps(words) {
        if b - a < min {
            continue;
        }
        let s = a + keep;
        let e = b - keep;
        let mut s2 = rate.snap(s);
        if s2 < s {
            s2 += rate.frame_duration();
        }
        let e2 = rate.snap(e);
        if e2 > s2 {
            out.push((i, TimeRange::from_bounds(s2, e2)));
        }
    }
    out
}

/// The default filler words and phrases (configurable in preferences and per command).
pub const DEFAULT_FILLERS: &[&str] = &["um", "uh", "umm", "uhm", "erm", "er", "ah", "hmm", "mm", "mhm", "you know", "so", "like"];

/// Words before a phrase that make it part of the sentence ("do you know", "as you know", "what I
/// mean"), unless a comma or a full stop sets the phrase off from them.
const PHRASE_IN_SENTENCE_AFTER: &[&str] = &[
    "do", "does", "did", "dont", "doesnt", "didnt", "if", "as", "would", "wouldnt", "could", "couldnt", "will", "wont", "can", "cant", "should", "shouldnt",
    "what", "how", "whether", "because", "that", "who", "whom", "when", "where", "why", "than",
];

/// Words after a phrase that make it part of the sentence ("you know the guy", "you know how it
/// is", "I mean it"), unless a comma or a full stop sets the phrase off from them.
const PHRASE_IN_SENTENCE_BEFORE: &[&str] = &[
    "that",
    "what",
    "how",
    "why",
    "where",
    "who",
    "whom",
    "when",
    "whether",
    "if",
    "it",
    "him",
    "her",
    "them",
    "me",
    "us",
    "this",
    "these",
    "those",
    "about",
    "the",
    "a",
    "an",
    "my",
    "your",
    "his",
    "their",
    "our",
    "anything",
    "something",
    "nothing",
    "everything",
    "anyone",
    "someone",
    "everyone",
];

/// Whether `text` ends with punctuation that sets what follows apart: a comma, a full stop and
/// the like, before any closing quote or bracket.
fn sets_apart(text: &str) -> bool {
    text.trim_end_matches(['"', '\'', '\u{201d}', '\u{2019}', ')', ']']).ends_with([',', '.', '?', '!', ';', ':', '\u{2026}', '\u{2014}', '-'])
}

/// Whether the filler phrase at `words[a..b]` (two words or more) reads as part of its sentence:
/// a word from [`PHRASE_IN_SENTENCE_AFTER`] just before it, or one from
/// [`PHRASE_IN_SENTENCE_BEFORE`] just after it, with no punctuation between.
fn phrase_in_sentence(words: &[SeqWord], norm: &[String], a: usize, b: usize) -> bool {
    let before = a > 0 && !sets_apart(&words[a - 1].text) && PHRASE_IN_SENTENCE_AFTER.contains(&norm[a - 1].replace(['\'', '\u{2019}'], "").as_str());
    let after = b < words.len() && !sets_apart(&words[b - 1].text) && PHRASE_IN_SENTENCE_BEFORE.contains(&norm[b].as_str());
    before || after
}

/// A silence around "so" or "like" at least this long sets it apart, as a comma does.
const HABIT_PAUSE_SECONDS: f64 = 0.4;

/// Words after "so" that make it part of the sentence: "so that", "so much", "so good".
const SO_MEANS_BEFORE: &[&str] = &[
    "that",
    "what",
    "am",
    "is",
    "are",
    "was",
    "were",
    "do",
    "does",
    "did",
    "can",
    "could",
    "will",
    "would",
    "be",
    "should",
    "have",
    "has",
    "had",
    "much",
    "many",
    "far",
    "long",
    "few",
    "little",
    "often",
    "well",
    "on",
    "forth",
    "called",
    "as",
    "good",
    "bad",
    "great",
    "big",
    "small",
    "hard",
    "easy",
    "happy",
    "sad",
    "glad",
    "sorry",
    "proud",
    "tired",
    "excited",
    "cool",
    "nice",
    "funny",
    "weird",
    "important",
    "close",
    "fast",
    "quick",
    "slow",
    "sure",
    "true",
    "cute",
    "beautiful",
    "amazing",
    "crazy",
    "scared",
    "bored",
    "busy",
    "lucky",
    "grateful",
    "thankful",
    "special",
    "different",
    "hot",
    "cold",
    "late",
    "early",
    "loud",
    "quiet",
    "high",
    "low",
    "young",
    "old",
    "bright",
    "dark",
    "fun",
    "rare",
    "real",
    "strong",
    "weak",
    "simple",
    "stupid",
    "smart",
    "sick",
    "afraid",
    "upset",
    "angry",
    "mad",
    "kind",
];

/// Words before a trailing "so" that leave it as a filler ("…and so.").
const SO_TRAILS_AFTER: &[&str] = &["and", "but"];

/// Words before "like" that make it the verb or a comparison: "I like", "would you like", "looks
/// like", "just like", "something like".
const LIKE_MEANS_AFTER: &[&str] = &[
    "i",
    "you",
    "we",
    "they",
    "he",
    "she",
    "who",
    "people",
    "would",
    "wouldnt",
    "do",
    "dont",
    "does",
    "doesnt",
    "did",
    "didnt",
    "to",
    "really",
    "also",
    "might",
    "may",
    "will",
    "wont",
    "should",
    "could",
    "cant",
    "can",
    "look",
    "looks",
    "looked",
    "looking",
    "feel",
    "feels",
    "felt",
    "feeling",
    "seem",
    "seems",
    "seemed",
    "sound",
    "sounds",
    "sounded",
    "smell",
    "smells",
    "taste",
    "tastes",
    "act",
    "acts",
    "acted",
    "just",
    "something",
    "anything",
    "nothing",
    "more",
    "much",
    "exactly",
    "kind",
    "sort",
    "not",
    "dislike",
    "id",
    "youd",
    "wed",
    "theyd",
];

/// "be" and "go" before "like" and a quote or a reaction: "she was like, no", "I'm like, …".
const LIKE_QUOTES_AFTER: &[&str] = &["was", "is", "am", "are", "were", "be", "being", "been", "im", "youre", "hes", "shes", "theyre", "goes", "went", "go"];

/// Words for a number or an amount after "like": "like five minutes", "like a hundred people".
const AMOUNT_WORDS: &[&str] = &[
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "million",
    "billion",
    "half",
    "dozen",
    "couple",
    "few",
];

/// Whether a normalised word is a number or an amount: digits ("20", "5pm", "1,000") or a number word.
fn amount(norm: &str) -> bool {
    norm.starts_with(|c: char| c.is_ascii_digit()) || AMOUNT_WORDS.contains(&norm)
}

/// A normalised word without its apostrophes ("I'm" → "im").
fn bare(norm: &str) -> String {
    norm.replace(['\'', '\u{2019}'], "")
}

/// Words ending in "ly" that are nouns/names/non-intensifiers rather than "-ly" adverbs.
const NOT_ADVERB_LY: &[&str] = &[
    "only", "family", "kelly", "billy", "molly", "sally", "emily", "holly", "rally", "belly", "jelly", "silly", "bully", "folly", "tally", "alley", "valley",
    "trolley", "apply", "reply", "supply", "july", "italy",
];

/// Whether "so" or "like" at `i` is a verbal habit rather than a word of the sentence. Any other
/// word: always (the filler list decides).
///
/// - "so": at the start of a sentence or an answer, unless a word such as "that", "much" or "good"
///   follows it with no punctuation between; set apart on both sides (commas, pauses); or set
///   apart after "and" or "but" at the end ("…and so.").
/// - "like": set apart on both sides ("it was, like, huge"); before a number or an amount ("like
///   five minutes"); after "was", "I'm" and the like and before a comma, a pause or a quote ("she
///   was like, no"); or said twice ("like, like"). Never after a word that makes it the verb or a
///   comparison ("I like", "would you like", "looks like", "just like", "something like").
fn habit(words: &[SeqWord], norm: &[String], i: usize) -> bool {
    let pause = Tick::from_seconds_f64(HABIT_PAUSE_SECONDS);
    let new_speaker = |j: usize| words[j].speaker.is_some() && words[j].speaker != words[j - 1].speaker;
    let starts = i == 0 || ends_sentence(&words[i - 1].text) || new_speaker(i) || words[i].para == Some(true) || words[i].start - words[i - 1].end >= pause;
    let apart_before = starts || sets_apart(&words[i - 1].text);
    let last = i + 1 == words.len();
    let apart_after = last || sets_apart(&words[i].text) || new_speaker(i + 1) || words[i + 1].start - words[i].end >= pause;
    let prev = if i > 0 { bare(&norm[i - 1]) } else { String::new() };
    let next = if last { "" } else { norm[i + 1].as_str() };
    match norm[i].as_str() {
        "so" => {
            let is_adverb_ly = next.chars().count() > 4 && next.ends_with("ly") && !NOT_ADVERB_LY.contains(&next);
            (starts && (apart_after || !SO_MEANS_BEFORE.contains(&next) && !is_adverb_ly))
                || (apart_before && apart_after)
                || (apart_after && SO_TRAILS_AFTER.contains(&prev.as_str()))
        }
        "like" => {
            if !apart_before && LIKE_MEANS_AFTER.contains(&prev.as_str()) {
                return false;
            }
            let quote = !last && words[i + 1].text.starts_with(['"', '\u{201c}']);
            // Quotative "was like, no" / "I'm like, ..." introduces a following reaction or quote,
            // never a sentence-ending comparison ("what it was like.", "what she's like.").
            let introduces_quote = !last && !ends_sentence(&words[i].text) && (apart_after || quote) && LIKE_QUOTES_AFTER.contains(&prev.as_str());
            (apart_before && apart_after)
                || (!apart_after && (amount(next) || matches!(next, "a" | "an") && norm.get(i + 2).is_some_and(|n| amount(n))))
                || introduces_quote
                || next == "like"
        }
        _ => true,
    }
}

/// Filler words: word index ranges matching one of `fillers` (each a word or a phrase such as
/// "you know"; case and punctuation ignored), and every filler mark
/// ([`filmcraft_project::transcript::FILLER_MARK`]).
pub fn find_fillers(words: &[SeqWord], fillers: &[String]) -> Vec<std::ops::Range<usize>> {
    find_fillers_for_language(words, fillers, "en")
}

/// Like [`find_fillers`], gating English-specific habit heuristics (`"so"`, `"like"`, `"you know"`)
/// on English (or unspecified) language so non-English transcripts are not damaged.
pub fn find_fillers_for_language(words: &[SeqWord], fillers: &[String], language: &str) -> Vec<std::ops::Range<usize>> {
    let english = language.is_empty() || language.eq_ignore_ascii_case("en");
    let using_defaults = fillers.len() == DEFAULT_FILLERS.len() && fillers.iter().zip(DEFAULT_FILLERS).all(|(a, b)| a.eq_ignore_ascii_case(b));
    const UNIVERSAL_FILLERS: &[&str] = &["um", "uh", "er", "erm", "ah", "hmm", "uh-huh", "mm", "mmm"];
    let mut phrases: Vec<Vec<String>> = fillers
        .iter()
        .filter(|f| english || !using_defaults || UNIVERSAL_FILLERS.iter().any(|u| f.eq_ignore_ascii_case(u)))
        .map(|f| f.split_whitespace().map(filmcraft_project::transcript::normalize_word).filter(|s| !s.is_empty()).collect::<Vec<_>>())
        .filter(|p| !p.is_empty())
        .collect();
    // longest phrases first, so "you know" wins over a lone "you"
    phrases.sort_by_key(|p| std::cmp::Reverse(p.len()));
    let mut by_first: HashMap<&str, Vec<&[String]>> = HashMap::new();
    for p in &phrases {
        by_first.entry(p[0].as_str()).or_default().push(p.as_slice());
    }
    let mut raw: Vec<std::ops::Range<usize>> = Vec::new();
    let mut gone = vec![false; words.len()];
    // each round only adds words, and a few rounds settle any real transcript
    for _ in 0..8 {
        let mut kept = Vec::with_capacity(words.len());
        let mut view = Vec::with_capacity(words.len());
        let mut cut = 0;
        for (i, w) in words.iter().enumerate() {
            if gone[i] {
                cut += w.end.0 - w.start.0;
                continue;
            }
            let mut w = w.clone();
            (w.start, w.end) = (Tick(w.start.0 - cut), Tick(w.end.0 - cut));
            kept.push(i);
            view.push(w);
        }
        let found = fillers_once(&view, &by_first, english);
        if found.is_empty() {
            break;
        }
        for h in found {
            let r = kept[h.start]..kept[h.end - 1] + 1;
            gone[r.clone()].fill(true);
            raw.push(r);
        }
    }
    // Remove spans subsumed by a wider span (e.g. "um" inside "you um know") in O(H log H).
    raw.sort_by_key(|r| (r.start, std::cmp::Reverse(r.end)));
    let mut out: Vec<std::ops::Range<usize>> = Vec::with_capacity(raw.len());
    for r in raw {
        if out.last().is_some_and(|prev| prev.start <= r.start && r.end <= prev.end) {
            continue;
        }
        out.push(r);
    }
    out
}

/// Whether consecutive words `words[a..b]` belong to one continuous clause (no internal sentence/
/// clause punctuation, speaker change, manual paragraph break, or pause >= `HABIT_PAUSE_SECONDS`).
fn phrase_contiguous(words: &[SeqWord], a: usize, b: usize) -> bool {
    let pause = Tick::from_seconds_f64(HABIT_PAUSE_SECONDS);
    for k in a..b.saturating_sub(1) {
        if sets_apart(&words[k].text) {
            return false;
        }
        let next = &words[k + 1];
        if next.para == Some(true) || (next.speaker != words[k].speaker && (next.speaker.is_some() || words[k].speaker.is_some())) {
            return false;
        }
        if next.start - words[k].end >= pause {
            return false;
        }
    }
    true
}

/// One pass of [`find_fillers`] over `words` as they are.
fn fillers_once(words: &[SeqWord], by_first: &HashMap<&str, Vec<&[String]>>, english: bool) -> Vec<std::ops::Range<usize>> {
    let norm: Vec<String> = words.iter().map(SeqWord::normalized).collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < norm.len() {
        if words[i].text == filmcraft_project::transcript::FILLER_MARK {
            out.push(i..i + 1);
            i += 1;
            continue;
        }
        let hit = by_first.get(norm[i].as_str()).and_then(|cands| {
            cands.iter().copied().find(|p| {
                i + p.len() <= norm.len()
                    && p.iter().enumerate().all(|(k, w)| norm[i + k] == *w && words[i + k].text != filmcraft_project::transcript::FILLER_MARK)
                    && if p.len() < 2 {
                        !english || habit(words, &norm, i)
                    } else {
                        phrase_contiguous(words, i, i + p.len()) && (!english || !phrase_in_sentence(words, &norm, i, i + p.len()))
                    }
            })
        });
        match hit {
            Some(p) => {
                out.push(i..i + p.len());
                i += p.len();
            }
            None => i += 1,
        }
    }
    out
}

/// Timeline ranges removing the filler words `hits`: adjacent hits are coalesced first so two
/// consecutive fillers never strand a 1-frame blip between them, and each span snaps to the
/// nearest frames (never into the neighbouring kept words' frames).
pub fn filler_ranges(words: &[SeqWord], hits: &[std::ops::Range<usize>], rate: FrameRate) -> Vec<TimeRange> {
    let mut sorted: Vec<std::ops::Range<usize>> = hits.iter().filter(|h| !h.is_empty() && h.end <= words.len()).cloned().collect();
    sorted.sort_by_key(|h| h.start);
    let mut merged: Vec<std::ops::Range<usize>> = Vec::with_capacity(sorted.len());
    for h in sorted {
        match merged.last_mut() {
            Some(prev) if h.start <= prev.end => prev.end = prev.end.max(h.end),
            _ => merged.push(h),
        }
    }
    let mut out = Vec::new();
    for h in merged {
        let (a, b) = (h.start, h.end - 1);
        let mut s = rate.snap_nearest(words[a].start);
        let mut e = rate.snap_nearest(words[b].end);
        if a > 0 && s < words[a - 1].end {
            s = rate.snap(words[a - 1].end) + rate.frame_duration();
        }
        if let Some(n) = words.get(b + 1)
            && e > n.start
        {
            e = rate.snap(n.start);
        }
        if e > s {
            out.push(TimeRange::from_bounds(s, e));
        }
    }
    out
}

/// Sort and merge ranges (overlapping or touching).
pub fn merge_ranges(mut r: Vec<TimeRange>) -> Vec<TimeRange> {
    r.sort_by_key(|x| x.start);
    let mut out: Vec<TimeRange> = Vec::new();
    for x in r {
        match out.last_mut() {
            Some(l) if x.start <= l.end() => *l = TimeRange::from_bounds(l.start, l.end().max(x.end())),
            _ => out.push(x),
        }
    }
    out
}

/// Ripple-delete every range on every unlocked track (and sync-locked caption tracks) in a single
/// linear pass per track. Returns the total time removed.
pub fn ripple_delete_ranges(seq: &mut Sequence, ranges: Vec<TimeRange>, ctx: &mut EditCtx) -> Tick {
    let tracks: Vec<TrackId> = seq.all_tracks().filter(|t| !t.locked).map(|t| t.id).collect();
    let merged = merge_ranges(ranges);
    crate::remove_ranges_batch(seq, &tracks, &merged, true, ctx)
}

/// Lift every range from every unlocked track in a single linear pass per track: the clips are cut
/// out and the gaps stay, so nothing after them moves. Returns the total time lifted.
pub fn lift_ranges(seq: &mut Sequence, ranges: Vec<TimeRange>, ctx: &mut EditCtx) -> Tick {
    let tracks: Vec<TrackId> = seq.all_tracks().filter(|t| !t.locked).map(|t| t.id).collect();
    let merged = merge_ranges(ranges);
    crate::remove_ranges_batch(seq, &tracks, &merged, false, ctx)
}

/// Rules for Create Captions from a transcript (Premiere's dialog defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct CaptionRules {
    /// Maximum characters per line.
    pub max_chars: usize,
    /// Lines per caption (1 = single, 2 = double).
    pub lines: usize,
    /// Minimum caption duration; a short caption is extended into the silence after it, never
    /// over the next one.
    pub min_duration: Tick,
    /// Longest caption.
    pub max_duration: Tick,
    /// Frames left empty between consecutive captions.
    pub gap_frames: i64,
    /// A pause at least this long starts a new caption.
    pub break_pause: Tick,
}

impl Default for CaptionRules {
    fn default() -> Self {
        Self {
            max_chars: 42,
            lines: 2,
            min_duration: Tick(TICKS_PER_SECOND),
            max_duration: Tick(7 * TICKS_PER_SECOND),
            gap_frames: 0,
            break_pause: Tick(TICKS_PER_SECOND),
        }
    }
}

/// A caption block made from words.
#[derive(Clone, Debug, PartialEq)]
pub struct CaptionBlock {
    pub start: Tick,
    pub end: Tick,
    /// Lines joined by `\n`.
    pub text: String,
    pub speaker: Option<String>,
    /// The word index range it shows.
    pub words: std::ops::Range<usize>,
}

/// Lay words out as caption blocks: words fill lines of at most `max_chars` (a longer single word
/// gets a line of its own) and blocks of `lines` lines; a new block starts at a speaker change,
/// at a pause of `break_pause`, after `max_duration`, or after sentence-ending punctuation once the
/// block is past half full. Times are snapped to frames, blocks never overlap and keep
/// `gap_frames` between them.
pub fn caption_blocks(words: &[SeqWord], rules: &CaptionRules, rate: FrameRate) -> Vec<CaptionBlock> {
    let max_chars = rules.max_chars.max(1);
    let max_lines = rules.lines.max(1);
    let cap_chars = max_chars * max_lines;
    let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
    let mut a = 0;
    let mut lines: Vec<usize> = vec![0];
    for i in 0..words.len() {
        let w = &words[i];
        let len = w.text.chars().count();
        if i > a {
            let prev = &words[i - 1];
            let cur = *lines.last().unwrap_or(&0);
            let fits_line = cur + 1 + len <= max_chars;
            let fits = fits_line || lines.len() < max_lines;
            let used: usize = lines.iter().sum::<usize>() + lines.len() - 1;
            let sentence_end = prev.text.ends_with(['.', '?', '!']) && used * 2 >= cap_chars;
            let brk =
                !fits || w.speaker != prev.speaker || w.start - prev.end >= rules.break_pause || w.end - words[a].start > rules.max_duration || sentence_end;
            if brk {
                groups.push(a..i);
                a = i;
                lines = vec![len];
                continue;
            }
            if fits_line {
                if let Some(l) = lines.last_mut() {
                    *l += 1 + len;
                }
            } else {
                lines.push(len);
            }
        } else {
            lines = vec![len];
        }
    }
    if a < words.len() {
        groups.push(a..words.len());
    }
    // text, frame-snapped times
    let fd = rate.frame_duration();
    let gap = Tick(fd.0.saturating_mul(rules.gap_frames.clamp(0, 10_000)));
    let mut out: Vec<CaptionBlock> = Vec::new();
    for g in groups {
        let mut text_lines: Vec<String> = vec![String::new()];
        for w in &words[g.clone()] {
            let Some(l) = text_lines.last_mut() else { break };
            if l.is_empty() {
                l.push_str(&w.text);
            } else if l.chars().count() + 1 + w.text.chars().count() <= max_chars {
                l.push(' ');
                l.push_str(&w.text);
            } else {
                text_lines.push(w.text.clone());
            }
        }
        let start = rate.snap(words[g.start].start);
        let mut end = rate.snap(words[g.end - 1].end);
        if end < words[g.end - 1].end {
            end += fd;
        }
        out.push(CaptionBlock { start, end: end.max(start + fd), text: text_lines.join("\n"), speaker: words[g.start].speaker.clone(), words: g });
    }
    // no overlaps, minimum duration (into the silence after a block, never over the next one)
    for i in 0..out.len() {
        if i > 0 {
            let min_start = out[i - 1].end + gap;
            if out[i].start < min_start {
                out[i].start = min_start;
                out[i].end = out[i].end.max(min_start + fd);
            }
        }
        let next = out.get(i + 1).map(|n| n.start);
        let b = &mut out[i];
        if b.end - b.start < rules.min_duration {
            let want = b.start + rules.min_duration;
            let mut e = rate.snap(want);
            if e < want {
                e += fd;
            }
            b.end = e;
        }
        if let Some(n) = next {
            b.end = b.end.min(n - gap).max(b.start + fd);
        }
    }
    out
}

/// Caption blocks as captions (ids from `ctx`).
pub fn blocks_to_captions(blocks: &[CaptionBlock], ctx: &mut EditCtx) -> Vec<Caption> {
    blocks
        .iter()
        .map(|b| Caption {
            id: ClipId(ctx.alloc()),
            start: b.start,
            duration: b.end - b.start,
            text: b.text.clone(),
            speaker: b.speaker.clone(),
            cue_id: None,
            settings: String::new(),
        })
        .collect()
}

#[cfg(test)]
mod tests;
