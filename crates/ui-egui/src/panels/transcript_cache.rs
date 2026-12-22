//! Derived transcript data survives playhead movement, marks, markers, and unrelated project
//! edits, refreshing only when the transcripts or audible audio clip layout actually change.

use std::collections::{BTreeMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, Weak};

use filmcraft_edit::transcript::{Pause, SearchOptions, SeqWord, WordLookup, find_fillers_for_language, paragraphs, pauses, search_with};
use filmcraft_engine::Session;
use filmcraft_project::{ClipId, ItemId, Project, Sequence, Transcript};
use filmcraft_time::{Tick, TimeRange};

#[derive(Default)]
pub(crate) struct Content {
    pub paragraphs: Vec<Range<usize>>,
    /// Filler words and phrases, as word ranges.
    pub fillers: Vec<Range<usize>>,
    /// Whether word `i` is part of a filler.
    pub filler: Vec<bool>,
    /// The speakers in the order they first speak.
    pub speakers: Vec<String>,
    /// The single source media item backing all words, if there is only one.
    pub one_item: Option<ItemId>,
    word_lookup: WordLookup,
}

impl Content {
    pub fn words(&self) -> &[SeqWord] {
        self.word_lookup.words()
    }

    /// The word being spoken at `t`, as [`filmcraft_edit::transcript::word_at`] finds it.
    pub fn word_at(&self, t: Tick) -> Option<usize> {
        self.word_lookup.word_at(t)
    }
}

/// What a search found: the matches, and whether word `i` is in one.
#[derive(Default)]
pub(crate) struct Hits {
    pub ranges: Vec<Range<usize>>,
    pub flags: Vec<bool>,
}

/// Which transcript is shown: the active sequence's, or one clip's own (the source view).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum View {
    #[default]
    Sequence,
    Source(ItemId),
}

/// Minimal structural fingerprint of an audible clip placement that can affect sequence words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClipSig {
    depth: u8,
    track: usize,
    clip: ClipId,
    item: ItemId,
    resolved: Option<(ItemId, Option<TimeRange>)>,
    start: Tick,
    duration: Tick,
    source_in: Tick,
    speed_bits: u64,
    reverse: bool,
    frame_hold: Option<Tick>,
    time_remap: bool,
}

/// Structural key capturing only the project state that can change the derived transcript content:
/// the view, active sequence, audible audio clip placements (including nested sequences), and the
/// `Arc` identities of referenced transcripts. Ignores `mark_in`/`mark_out`, markers, video tracks,
/// captions, and unrelated effects.
struct TranscriptKey {
    view: View,
    active_sequence: Option<ItemId>,
    source_resolved: Option<(ItemId, Option<TimeRange>)>,
    clips: Vec<ClipSig>,
    transcripts: Vec<(ItemId, Weak<Transcript>)>,
}

impl TranscriptKey {
    fn for_session(session: &Session, view: View) -> Self {
        let project = &session.project;
        let active_sequence = session.state.active_sequence;
        let mut transcripts: BTreeMap<ItemId, Weak<Transcript>> = BTreeMap::new();
        let mut clips = Vec::new();
        let mut source_resolved = None;

        match view {
            View::Source(item) => {
                source_resolved = project.resolve_media(item).map(|(root, _, range)| (root, range));
                let root = source_resolved.map_or(item, |(r, _)| r);
                if let Some(tr) = project.transcripts.get(&root) {
                    transcripts.insert(root, Arc::downgrade(tr));
                }
            }
            View::Sequence => {
                if let Some(seq) = active_sequence.and_then(|id| project.sequence(id)) {
                    let mut visited = HashSet::new();
                    if let Some(id) = active_sequence {
                        visited.insert(id);
                    }
                    collect_sequence_sig(project, seq, 0, &mut visited, &mut clips, &mut transcripts);
                }
            }
        }

        Self { view, active_sequence, source_resolved, clips, transcripts: transcripts.into_iter().collect() }
    }

    fn matches(&self, other: &Self) -> bool {
        self.view == other.view
            && self.active_sequence == other.active_sequence
            && self.source_resolved == other.source_resolved
            && self.clips == other.clips
            && self.transcripts.len() == other.transcripts.len()
            && self.transcripts.iter().zip(&other.transcripts).all(|((ai, aw), (bi, bw))| ai == bi && aw.ptr_eq(bw))
    }
}

fn collect_sequence_sig(
    project: &Project,
    seq: &Sequence,
    depth: u8,
    visited: &mut HashSet<ItemId>,
    clips: &mut Vec<ClipSig>,
    transcripts: &mut BTreeMap<ItemId, Weak<Transcript>>,
) {
    if depth >= 8 {
        return;
    }
    let any_solo = seq.audio_tracks.iter().any(|t| t.solo);
    for (track_idx, track) in seq.audio_tracks.iter().enumerate() {
        if !track.enabled || track.muted || (any_solo && !track.solo) {
            continue;
        }
        for c in &track.items {
            if !c.enabled {
                continue;
            }
            let time_remap = c.effects.iter().any(|e| e.enabled && e.effect == "time_remap" && e.params.get("speed").is_some_and(|p| !p.keyframes.is_empty()));
            let resolved = project.resolve_media(c.item).map(|(root, _, range)| (root, range));
            clips.push(ClipSig {
                depth,
                track: track_idx,
                clip: c.id,
                item: c.item,
                resolved,
                start: c.start,
                duration: c.duration,
                source_in: c.source_in,
                speed_bits: c.speed.to_bits(),
                reverse: c.reverse,
                frame_hold: c.frame_hold,
                time_remap,
            });
            let root = resolved.map_or(c.item, |(r, _)| r);
            if let Some(tr) = project.transcripts.get(&root) {
                transcripts.entry(root).or_insert_with(|| Arc::downgrade(tr));
            }
            if let Some(nested) = project.sequence(c.item)
                && visited.insert(c.item)
            {
                collect_sequence_sig(project, nested, depth + 1, visited, clips, transcripts);
                visited.remove(&c.item);
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct TranscriptCache {
    // Fast-path weak key skips structural signature building when the Project Arc is unchanged.
    project: Weak<Project>,
    view: (View, Option<ItemId>),
    key: Option<TranscriptKey>,
    content: Arc<Content>,
    query: Option<(String, SearchOptions)>,
    hits: Arc<Hits>,
    pause_min: Option<Tick>,
    pauses: Arc<Vec<Pause>>,
}

impl TranscriptCache {
    pub fn view_content(&mut self, session: &Session, view: View) -> Arc<Content> {
        let view_id = (view, session.state.active_sequence);
        let project = Arc::downgrade(&session.project);
        if self.project.ptr_eq(&project) && self.view == view_id {
            return self.content.clone();
        }
        let next_key = TranscriptKey::for_session(session, view);
        if self.key.as_ref().is_some_and(|k| k.matches(&next_key)) {
            self.project = project;
            self.view = view_id;
            return self.content.clone();
        }

        let words = match view {
            View::Sequence => filmcraft_engine::transcript::sequence_words(session),
            View::Source(item) => filmcraft_engine::transcript::source_words(session, item),
        };
        let paragraphs = paragraphs(&words, Tick::from_seconds_f64(1.5));
        let lang = words.first().and_then(|w| session.project.transcripts.get(&w.item)).map_or("en", |t| t.language.as_str());
        let default_fillers: Vec<String> = filmcraft_edit::transcript::DEFAULT_FILLERS.iter().map(|f| f.to_string()).collect();
        let fillers = find_fillers_for_language(&words, &default_fillers, lang);
        let mut filler = vec![false; words.len()];
        for r in &fillers {
            filler[r.clone()].fill(true);
        }
        let mut speakers: Vec<String> = Vec::new();
        let mut seen_speakers: HashSet<&str> = HashSet::new();
        for w in &words {
            if let Some(n) = &w.speaker
                && seen_speakers.insert(n.as_str())
            {
                speakers.push(n.clone());
            }
        }
        let one_item = match view {
            View::Source(item) => Some(item),
            View::Sequence => words.first().map(|w| w.item).filter(|&first| words.iter().all(|w| w.item == first)),
        };
        self.content = Arc::new(Content { paragraphs, fillers, filler, speakers, one_item, word_lookup: WordLookup::new(words) });
        self.project = project;
        self.view = view_id;
        self.key = Some(next_key);
        self.query = None;
        self.pause_min = None;
        self.content.clone()
    }

    /// The search results in the content last asked for.
    pub fn hits(&mut self, query: &str, options: SearchOptions) -> Arc<Hits> {
        if self.query.as_ref().is_none_or(|(q, o)| q != query || *o != options) {
            let mut flags = vec![false; self.content.words().len()];
            // Search ranges can overlap. Mark their union in linear time rather than checking
            // every match for every word on every redraw.
            let mut marked = 0;
            let ranges = search_with(self.content.words(), query, options);
            for hit in &ranges {
                let start = hit.start.max(marked);
                if let Some(slice) = flags.get_mut(start..hit.end) {
                    slice.fill(true);
                }
                marked = marked.max(hit.end);
            }
            self.hits = Arc::new(Hits { ranges, flags });
            self.query = Some((query.to_owned(), options));
        }
        self.hits.clone()
    }

    /// The pauses of at least `min` in the content last asked for.
    pub fn pauses(&mut self, min: Tick) -> Arc<Vec<Pause>> {
        if self.pause_min != Some(min) {
            self.pauses = Arc::new(pauses(self.content.words(), min));
            self.pause_min = Some(min);
        }
        self.pauses.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn cached_sequence_refreshes_after_edit_undo_and_project_replacement() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        let clip = s.active_sequence().unwrap().audio_tracks[0].items[0].clone();
        let transcript = |middle: &str, middle_end: i64| {
            json!({"words": [
            {"text": "hello", "start": clip.source_in.0, "end": clip.source_in.0 + 100},
            {"text": middle, "start": clip.source_in.0 + 100, "end": clip.source_in.0 + middle_end},
            {"text": "hello", "start": clip.source_in.0 + 200, "end": clip.source_in.0 + 300}]})
        };
        s.execute("transcript.set", json!({"item": clip.item.0, "transcript": transcript("hello", 200)})).unwrap();
        let mut cache = TranscriptCache::default();
        let first = cache.view_content(&s, View::Sequence);
        assert_eq!(cache.hits("hello hello", SearchOptions::default()).flags, &[true, true, true]);
        assert_eq!(cache.hits("missing", SearchOptions::default()).flags, &[false, false, false]);
        let before_edit_end = first.words()[1].end;
        let during_word = first.words()[1].start + Tick(50);
        s.set_playhead(during_word);
        assert!(Arc::ptr_eq(&first, &cache.view_content(&s, View::Sequence)));
        assert_eq!(first.word_at(during_word), Some(1));
        assert_eq!(first.word_at(before_edit_end), Some(2));
        s.execute("transcript.set", json!({"item": clip.item.0, "transcript": transcript("world", 140)})).unwrap();
        let edited = cache.view_content(&s, View::Sequence);
        assert!(!Arc::ptr_eq(&first, &edited));
        assert_eq!(edited.words()[1].text, "world");
        assert_eq!(edited.word_at(during_word), None);
        assert_eq!(edited.word_at(before_edit_end), Some(2));
        assert_eq!(cache.hits("hello hello", SearchOptions::default()).flags, &[false, false, false]);
        s.undo();
        let undone = cache.view_content(&s, View::Sequence);
        assert_eq!(undone.words()[1].text, "hello");
        assert_eq!(undone.word_at(during_word), Some(1));
        s.execute("file.openDemoProject", json!({"force": true})).unwrap();
        assert!(cache.view_content(&s, View::Sequence).words().is_empty());
        assert!(cache.hits("hello", SearchOptions::default()).flags.is_empty());
    }

    #[test]
    fn changing_sequence_invalidates_content_without_a_project_edit() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        let mut cache = TranscriptCache::default();
        let first = cache.view_content(&s, View::Sequence);
        s.state.active_sequence = None;
        let empty = cache.view_content(&s, View::Sequence);
        assert!(!Arc::ptr_eq(&first, &empty));
        assert!(empty.words().is_empty());
    }

    #[test]
    fn the_source_view_lists_a_clips_own_words_with_fillers_pauses_and_speakers() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        let clip = s.active_sequence().unwrap().audio_tracks[0].items[0].clone();
        let sec = |x: f64| Tick::from_seconds_f64(x).0;
        // the words lie before the part of the media the clip plays: only the source view has them
        s.execute(
            "transcript.set",
            json!({"item": clip.item.0, "transcript": {"speakers": [{"name": "Host"}, {"name": "Guest"}], "words": [
            {"text": "Well,", "start": 0, "end": sec(0.01), "speaker": 0},
            {"text": "um", "start": sec(0.01), "end": sec(0.02), "speaker": 0},
            {"text": "yes.", "start": sec(2.0), "end": sec(2.01), "speaker": 1}]}}),
        )
        .unwrap();
        let mut cache = TranscriptCache::default();
        let source = cache.view_content(&s, View::Source(clip.item));
        assert_eq!(source.words().len(), 3);
        assert_eq!(source.words()[2].start, Tick(sec(2.0)), "media time");
        assert_eq!(source.fillers, vec![1..2]);
        assert_eq!(source.filler, [false, true, false]);
        assert_eq!(source.speakers, ["Host", "Guest"]);
        assert_eq!(source.paragraphs, [0..2, 2..3]);
        assert_eq!(cache.pauses(Tick::from_seconds_f64(3.0)).len(), 0);
        assert_eq!(cache.pauses(Tick::from_seconds_f64(1.0)).len(), 1);
        assert!(cache.hits("ye", SearchOptions { whole_word: true, ..Default::default() }).ranges.is_empty());
        let hits = cache.hits("ye", SearchOptions::default());
        assert_eq!(hits.ranges, vec![2..3]);
        assert_eq!(hits.flags, [false, false, true]);
        // back to the sequence: another view, other content. The query, options and pause
        // threshold last asked for in the source are asked for again, so only the view change
        // can refresh them; they give what a cache that never saw the source gives
        let sequence = cache.view_content(&s, View::Sequence);
        assert!(!Arc::ptr_eq(&source, &sequence));
        let mut fresh = TranscriptCache::default();
        fresh.view_content(&s, View::Sequence);
        let (hits, want) = (cache.hits("ye", SearchOptions::default()), fresh.hits("ye", SearchOptions::default()));
        assert_eq!((&hits.ranges, &hits.flags), (&want.ranges, &want.flags));
        assert_eq!(cache.pauses(Tick::from_seconds_f64(1.0)), fresh.pauses(Tick::from_seconds_f64(1.0)));
    }

    #[test]
    fn marks_and_markers_do_not_invalidate_cached_transcript_content() {
        let mut s = Session::default();
        s.execute("file.openDemoProject", json!({})).unwrap();
        let clip = s.active_sequence().unwrap().audio_tracks[0].items[0].clone();
        s.execute(
            "transcript.set",
            json!({"item": clip.item.0, "transcript": {"language": "en", "words": [
                {"text": "Hello", "start": clip.source_in.0, "end": clip.source_in.0 + 10_000_000_000i64},
                {"text": "world.", "start": clip.source_in.0 + 10_000_000_000i64, "end": clip.source_in.0 + 20_000_000_000i64},
            ]}}),
        )
        .unwrap();
        let mut cache = TranscriptCache::default();
        let before = cache.view_content(&s, View::Sequence);
        assert_eq!(before.words().len(), 2);
        // Selecting words sets mark_in / mark_out on the sequence, creating a new Arc<Project>,
        // but must NOT rebuild the transcript content or invalidate cached hits.
        s.execute("transcript.select", json!({"from": 0, "to": 1})).unwrap();
        assert!(Arc::ptr_eq(&before, &cache.view_content(&s, View::Sequence)));
        // Adding a sequence marker must NOT invalidate the transcript content either.
        s.execute("markers.add", json!({"time": 0, "name": "Beat"})).unwrap();
        assert!(Arc::ptr_eq(&before, &cache.view_content(&s, View::Sequence)));
        // Muting the audio track DOES change the audible transcript and must invalidate.
        let seq_id = s.state.active_sequence.unwrap();
        Arc::make_mut(&mut s.project).sequence_mut(seq_id).unwrap().audio_tracks[0].muted = true;
        let after_mute = cache.view_content(&s, View::Sequence);
        assert!(!Arc::ptr_eq(&before, &after_mute));
        assert!(after_mute.words().is_empty());
    }
}
