//! Deterministic tests of the transcript → sequence mapping and the text-based edits, on the
//! hand-made interview transcript (`tests/fixtures/interview.transcript.json`, 10 s, two speakers,
//! a 2 s pause after "show.", fillers "Um," and "uh", phrase "you know.").

use super::*;
use filmcraft_project::{Label, Project, SequenceSettings, TrackItem};
use filmcraft_time::FrameRate;

const R: FrameRate = FrameRate { num: 25, den: 1 };
const MEDIA: ItemId = ItemId(1);

fn s(x: f64) -> Tick {
    Tick((x * TICKS_PER_SECOND as f64).round() as i64)
}

fn fixture() -> Transcript {
    let mut t: Transcript = serde_json::from_str(include_str!("../../tests/fixtures/interview.transcript.json")).unwrap();
    t.normalize();
    t.check().unwrap();
    t
}

fn transcripts() -> Transcripts {
    let mut m = Transcripts::new();
    m.insert(MEDIA, Arc::new(fixture()));
    m
}

fn seq() -> Sequence {
    let mut p = Project::new("t");
    let id = p.new_sequence("s", SequenceSettings { frame_rate: R, ..Default::default() }, 1, 2, None);
    p.sequence(id).unwrap().clone()
}

fn clip(id: u64, start: f64, dur: f64, src_in: f64) -> TrackItem {
    TrackItem {
        custom_label_color: None,
        id: ClipId(id),
        item: MEDIA,
        name: "interview".into(),
        label: Label::Iris,
        start: s(start),
        duration: s(dur),
        source_in: s(src_in),
        speed: 1.0,
        reverse: false,
        enabled: true,
        link: None,
        group: None,
        effects: vec![],
        markers: vec![],
        gain_db: 0.0,
        frame_hold: None,
        scale_to_frame: false,
        essential: None,
        multicam: None,
        time_interpolation: Default::default(),
        maintain_pitch: false,
        hold_filters: false,
        field_options: None,
        source_channels: Vec::new(),
        audio_stream: 0,
        graphic: None,
    }
}

fn texts(w: &[SeqWord]) -> Vec<&str> {
    w.iter().map(|w| w.text.as_str()).collect()
}

fn media_dur(_: ItemId) -> Option<Tick> {
    Some(s(10.0))
}

fn whole() -> Sequence {
    let mut q = seq();
    q.audio_tracks[0].items.push(clip(100, 0.0, 10.0, 0.0));
    q
}

#[test]
fn words_map_through_the_clip() {
    let mut q = seq();
    // media 3.5 s – 6.5 s at timeline 2 s
    q.audio_tracks[0].items.push(clip(100, 2.0, 3.0, 3.5));
    let w = sequence_words(&q, &transcripts(), Some);
    assert_eq!(texts(&w), ["Um,", "today", "we", "talk", "about", "rivers."]);
    assert_eq!(w[0].start, s(2.2));
    assert_eq!(w[0].end, s(2.5));
    assert_eq!(w[5].end, s(4.4));
    assert!(w.iter().all(|x| x.clip == ClipId(100) && x.item == MEDIA && x.track == 0));
    assert_eq!(w[0].index, 4);
    assert_eq!(w[0].speaker.as_deref(), Some("Speaker 1"));
}

#[test]
fn a_cut_word_is_kept_by_its_midpoint_and_clamped() {
    let mut q = seq();
    // cut inside "show." (1.20–1.70, midpoint 1.45): the clip starts at media 1.4
    q.audio_tracks[0].items.push(clip(100, 0.0, 1.0, 1.4));
    let w = sequence_words(&q, &transcripts(), Some);
    // the sequence's first word, so it reads with a capital
    assert_eq!(texts(&w), ["Show."]);
    assert_eq!(w[0].start, Tick::ZERO);
    assert_eq!(w[0].end, s(0.3));
}

#[test]
fn speed_scales_word_times() {
    let mut q = seq();
    let mut c = clip(100, 0.0, 5.0, 0.0);
    c.speed = 2.0;
    q.audio_tracks[0].items.push(c);
    let w = sequence_words(&q, &transcripts(), Some);
    assert_eq!(w.len(), 20);
    assert_eq!((w[3].start, w[3].end), (s(0.6), s(0.85)));
}

#[test]
fn duplicate_tracks_read_once_and_disabled_or_reversed_clips_are_silent() {
    let mut q = whole();
    q.audio_tracks[1].items.push(clip(101, 0.0, 10.0, 0.0));
    let w = sequence_words(&q, &transcripts(), Some);
    assert_eq!(w.len(), 20);
    assert!(w.iter().all(|x| x.track == 0));
    q.audio_tracks[0].items[0].enabled = false;
    let w = sequence_words(&q, &transcripts(), Some);
    assert_eq!(w.len(), 20);
    assert!(w.iter().all(|x| x.track == 1));
    q.audio_tracks[1].items[0].reverse = true;
    assert!(sequence_words(&q, &transcripts(), Some).is_empty());
}

#[test]
fn two_clips_of_the_same_media_repeat_words_in_edit_order() {
    let mut q = seq();
    // "rivers." twice: media 5.3–5.9 at 0 s and again at 1 s
    q.audio_tracks[0].items.push(clip(100, 0.0, 1.0, 5.2));
    q.audio_tracks[0].items.push(clip(101, 1.0, 1.0, 5.2));
    let w = sequence_words(&q, &transcripts(), Some);
    // each starts a sentence here: the first word, and the one after "rivers."
    assert_eq!(texts(&w), ["Rivers.", "Rivers."]);
    assert_eq!(w[1].start, s(1.1));
    assert_eq!(w[1].clip, ClipId(101));
}

#[test]
fn search_word_at_and_paragraphs() {
    let w = sequence_words(&whole(), &transcripts(), Some);
    assert_eq!(search(&w, "rivers"), vec![9..10, 17..18]);
    assert_eq!(search(&w, "YOU kn"), vec![18..20]);
    assert_eq!(search(&w, "talk about"), vec![7..9]);
    assert!(search(&w, "  ").is_empty());
    assert_eq!(word_at(&w, s(4.2)), Some(5));
    assert_eq!(word_at(&w, s(2.5)), None); // in the pause
    assert_eq!(word_at(&w, s(0.1)), None);
    // pause ≥ 1.5 s after "show.", speaker change before "Thanks"
    assert_eq!(paragraphs(&w, s(1.5)), vec![0..4, 4..10, 10..20]);
}

#[test]
fn word_ranges_snap_outward() {
    let w = sequence_words(&whole(), &transcripts(), Some);
    // "Welcome to the show." 0.50–1.70 → frames 12..43 (0.48–1.72)
    let r = word_range(&w, 3, 0, R).unwrap();
    assert_eq!((r.start, r.end()), (s(0.48), s(1.72)));
    let m = media_word_range(&fixture(), 4, 9, R).unwrap();
    assert_eq!((m.start, m.end()), (s(3.68), s(5.92)));
    assert!(word_range(&w, 0, 99, R).is_none());
}

#[test]
fn extract_text_closes_the_gap() {
    let mut q = whole();
    let w = sequence_words(&q, &transcripts(), Some);
    let r = word_range(&w, 0, 3, R).unwrap();
    let mut next = 1000;
    let mut ctx = EditCtx { next_id: &mut next, media_duration: &media_dur, media_start: &|_| Tick::ZERO, min_duration: R.frame_duration() };
    let tracks: Vec<TrackId> = q.all_tracks().map(|t| t.id).collect();
    crate::extract(&mut q, &tracks, r, &mut ctx);
    q.check().unwrap();
    let w2 = sequence_words(&q, &transcripts(), Some);
    assert_eq!(w2.len(), 16);
    assert_eq!(w2[0].text, "Um,");
    assert_eq!(w2[0].start, s(3.70) - r.duration);
}

#[test]
fn pauses_are_found_and_removed_in_one_pass() {
    let mut q = whole();
    let w = sequence_words(&q, &transcripts(), Some);
    // only the 2 s pause after "show." is ≥ 1 s; 0.1 s is kept on each side
    let p = find_pauses(&w, s(1.0), s(0.1), R);
    assert_eq!(p.len(), 1);
    assert_eq!((p[0].start, p[0].end()), (s(1.80), s(3.60)));
    // 0.4 s threshold also finds 5.90→6.40 and 7.60→8.00
    let p2 = find_pauses(&w, s(0.4), s(0.1), R);
    assert_eq!(p2.len(), 3);
    let mut next = 1000;
    let mut ctx = EditCtx { next_id: &mut next, media_duration: &media_dur, media_start: &|_| Tick::ZERO, min_duration: R.frame_duration() };
    let removed = ripple_delete_ranges(&mut q, p2.clone(), &mut ctx);
    q.check().unwrap();
    assert_eq!(removed, p2.iter().map(|r| r.duration).fold(Tick::ZERO, |a, b| a + b));
    let w2 = sequence_words(&q, &transcripts(), Some);
    assert_eq!(texts(&w2), texts(&w));
    // the long pause is now 0.2 s
    assert_eq!(w2[4].start - w2[3].end, s(0.2));
    assert_eq!(w2.last().unwrap().end, s(10.0) - removed);
    assert!(find_pauses(&w2, s(0.4), s(0.1), R).is_empty());
}

#[test]
fn fillers_are_found_with_phrases_and_removed() {
    let mut q = whole();
    let w = sequence_words(&q, &transcripts(), Some);
    let defaults: Vec<String> = DEFAULT_FILLERS.iter().map(|x| x.to_string()).collect();
    // "rivers, you know." ends the fixture: set off by its comma, it is a filler
    assert_eq!(find_fillers(&w, &defaults), vec![4..5, 15..16, 18..20]);
    let mut fewer: Vec<String> = defaults.iter().filter(|f| f.as_str() != "you know").cloned().collect();
    let hits = find_fillers(&w, &fewer);
    assert_eq!(hits, vec![4..5, 15..16]);
    fewer.push("You know".into());
    fewer.push("you".into());
    assert_eq!(find_fillers(&w, &fewer), vec![4..5, 15..16, 18..20]);
    let ranges = filler_ranges(&w, &hits, R);
    // "Um," 3.70–4.00 → nearest frames 3.68–4.00; "uh" 8.20–8.50 → 8.20–8.48
    assert_eq!(ranges.iter().map(|r| (r.start, r.end())).collect::<Vec<_>>(), vec![(s(3.68), s(4.00)), (s(8.20), s(8.48))]);
    let mut next = 1000;
    let mut ctx = EditCtx { next_id: &mut next, media_duration: &media_dur, media_start: &|_| Tick::ZERO, min_duration: R.frame_duration() };
    ripple_delete_ranges(&mut q, ranges, &mut ctx);
    q.check().unwrap();
    let w2 = sequence_words(&q, &transcripts(), Some);
    assert_eq!(w2.len(), 18);
    assert_eq!(find_fillers(&w2, &defaults), vec![16..18]);
    assert_eq!(q.audio_tracks[0].items.len(), 3);
}

#[test]
fn merge_ranges_joins_overlaps() {
    let r = |a: f64, b: f64| TimeRange::from_bounds(s(a), s(b));
    let m = merge_ranges(vec![r(5.0, 6.0), r(1.0, 2.0), r(1.5, 3.0), r(3.0, 4.0)]);
    assert_eq!(m, vec![r(1.0, 4.0), r(5.0, 6.0)]);
}

fn check_blocks(b: &[CaptionBlock], rules: &CaptionRules) {
    for (i, x) in b.iter().enumerate() {
        assert!(x.end > x.start, "{x:?}");
        assert_eq!(R.snap(x.start), x.start);
        assert_eq!(R.snap(x.end), x.end);
        let lines: Vec<&str> = x.text.lines().collect();
        assert!(lines.len() <= rules.lines, "{x:?}");
        assert!(lines.iter().all(|l| l.chars().count() <= rules.max_chars), "{x:?}");
        if i > 0 {
            assert!(x.start >= b[i - 1].end + Tick(R.frame_duration().0 * rules.gap_frames), "{:?} overlaps {:?}", b[i - 1], x);
        }
    }
}

#[test]
fn captions_follow_line_length_speaker_and_pause_rules() {
    let w = sequence_words(&whole(), &transcripts(), Some);
    let rules = CaptionRules::default();
    let b = caption_blocks(&w, &rules, R);
    check_blocks(&b, &rules);
    assert_eq!(
        b.iter().map(|x| x.text.as_str()).collect::<Vec<_>>(),
        ["Welcome to the show.", "Um, today we talk about rivers.", "Thanks for having me. I uh love rivers,\nyou know."]
    );
    assert_eq!((b[0].start, b[0].end), (s(0.48), s(1.72)));
    assert_eq!(b[2].speaker.as_deref(), Some("Speaker 2"));
    assert_eq!(b[2].words, 10..20);

    // single 20-character lines, two-frame gaps, 3 s minimum
    let tight = CaptionRules { max_chars: 20, lines: 1, gap_frames: 2, min_duration: s(3.0), ..Default::default() };
    let b = caption_blocks(&w, &tight, R);
    check_blocks(&b, &tight);
    assert!(b.len() >= 5);
    // the first block is extended to 3 s (room before "Um,")
    assert_eq!(b[0].end - b[0].start, s(3.0));
    // every word is shown exactly once, in order
    let all: Vec<usize> = b.iter().flat_map(|x| x.words.clone()).collect();
    assert_eq!(all, (0..20).collect::<Vec<_>>());
}

#[test]
fn captions_never_overlap_with_dense_words() {
    // 30 one-frame words back to back
    let words: Vec<SeqWord> = (0..30)
        .map(|i| SeqWord {
            text: format!("w{i}."),
            start: R.tick_of(i),
            end: R.tick_of(i + 1),
            clip: ClipId(1),
            item: MEDIA,
            index: i as usize,
            track: 0,
            speaker: if i % 3 == 0 { Some("A".into()) } else { Some("B".into()) },
            confidence: 1.0,
            para: None,
        })
        .collect();
    let rules = CaptionRules { gap_frames: 1, ..Default::default() };
    let b = caption_blocks(&words, &rules, R);
    check_blocks(&b, &rules);
}

/// Higher-track coverage merges into sorted disjoint ranges and answers like the ranges it was
/// built from (a binary search, not a scan of every clip per word).
#[test]
fn coverage_merges_ranges_and_matches_a_linear_scan() {
    let r = |a: i64, b: i64| TimeRange::from_bounds(Tick(a), Tick(b));
    let ranges = [r(10, 20), r(15, 30), r(30, 35), r(50, 60), r(70, 70), r(90, 80), r(-5, 0)];
    let mut c = Coverage::default();
    c.add(ranges[..3].to_vec());
    c.add(ranges[3..].to_vec());
    assert_eq!(c.0, vec![(Tick(-5), Tick(0)), (Tick(10), Tick(35)), (Tick(50), Tick(60))]);
    for t in -10..100 {
        assert_eq!(c.contains(Tick(t)), ranges.iter().any(|x| x.contains(Tick(t))), "t = {t}");
    }
}

fn sw(text: &str, i: usize) -> SeqWord {
    SeqWord {
        text: text.into(),
        start: Tick(i as i64),
        end: Tick(i as i64 + 1),
        clip: ClipId(1),
        item: MEDIA,
        index: i,
        track: 0,
        speaker: None,
        confidence: 1.0,
        para: None,
    }
}

#[test]
fn a_paragraph_break_made_by_hand_wins_over_the_speaker_and_the_pause() {
    let mut words: Vec<SeqWord> = (0..6).map(|i| sw("w", i * 10)).collect();
    for (i, w) in words.iter_mut().enumerate() {
        w.speaker = Some(if i < 3 { "A" } else { "B" }.into());
    }
    let gap = Tick(5);
    // every word is 9 ticks after the one before: each is its own paragraph by the pause
    assert_eq!(paragraphs(&words, gap).len(), 6);
    assert_eq!(paragraphs(&words, Tick(100)), [0..3, 3..6], "the speaker change");
    words[3].para = Some(false);
    assert_eq!(paragraphs(&words, Tick(100)), vec![0..6], "joined by hand across the speaker change");
    words[1].para = Some(true);
    assert_eq!(paragraphs(&words, Tick(100)), [0..1, 1..6], "split by hand inside a speaker's run");
    words[2].para = Some(false);
    assert_eq!(paragraphs(&words, gap), [0..1, 1..4, 4..5, 5..6], "the joins hold across the pauses");
}

#[test]
fn search_settings_whole_word_and_capitals() {
    let words: Vec<SeqWord> = ["Mid", "term", "rentals.", "A", "rental", "Term"].iter().enumerate().map(|(i, t)| sw(t, i)).collect();
    let all = SearchOptions::default();
    assert_eq!(search_with(&words, "rental", all), [2..3, 4..5]);
    assert_eq!(search_with(&words, "rental", SearchOptions { whole_word: true, ..all }), vec![4..5]);
    assert_eq!(search_with(&words, "term", all), [1..2, 5..6]);
    assert_eq!(search_with(&words, "Term", SearchOptions { match_case: true, ..all }), vec![5..6]);
    assert_eq!(search_with(&words, "mid term", SearchOptions { match_case: true, ..all }), [], "the capital M");
    assert_eq!(search_with(&words, "Mid term rent", SearchOptions { match_case: true, ..all }), vec![0..3]);
}

#[test]
fn a_replacement_keeps_what_the_match_did_not_cover() {
    assert_eq!(replaced_text("rentals.", "rentals.", "rental", "lease"), "leases.");
    assert_eq!(replaced_text("rental", "rental", "rental", "lease"), "lease");
    assert_eq!(replaced_text("(mid", "term),", "term", "long term"), "(long term),");
    assert_eq!(replaced_text("\"Um,", "\"Um,", "um", ""), "\",");
    assert_eq!(replaced_text("Été,", "Été,", "ét", "Hiver"), "Hiveré,");
}

#[test]
fn pauses_are_listed_with_the_word_they_follow() {
    let mut words: Vec<SeqWord> = (0..4).map(|i| sw("w", i)).collect();
    words[2].start = Tick(50);
    words[2].end = Tick(60);
    words[3].start = Tick(60);
    words[3].end = Tick(70);
    assert_eq!(pauses(&words, Tick(10)), [Pause { after: 1, start: Tick(2), end: Tick(50) }]);
    assert!(pauses(&words, Tick(49)).is_empty());
    assert!(pauses(&words[..1], Tick(0)).is_empty());
}

/// A word on a lower track that lasts through two words of a higher track: the time between those
/// two is not a silence, so it is neither listed nor removed. The gap after it still is.
#[test]
fn a_word_heard_through_others_leaves_no_pause_under_it() {
    let r = FrameRate { num: 1, den: 1 };
    let f = r.frame_duration().0;
    let mut words: Vec<SeqWord> = (0..4).map(|i| sw("w", i)).collect();
    for (w, (a, b)) in words.iter_mut().zip([(0, 100), (60, 70), (80, 90), (150, 160)]) {
        (w.start, w.end) = (Tick(a * f), Tick(b * f));
    }
    assert_eq!(pauses(&words, Tick(5 * f)), [Pause { after: 2, start: Tick(100 * f), end: Tick(150 * f) }]);
    assert_eq!(pause_ranges(&words, Tick(5 * f), Tick::ZERO, r), [(2, TimeRange::from_bounds(Tick(100 * f), Tick(150 * f)))]);
}

/// Lowercasing can turn one character into two (`İ` into `i̇`): the rest of the word is counted
/// in the word's own characters, so nothing the match did not cover is dropped.
#[test]
fn a_replacement_counts_the_match_in_the_words_own_characters() {
    let words = [sw("İstanbul", 0)];
    assert_eq!(search(&words, "i\u{307}s"), vec![0..1]);
    assert_eq!(replaced_text("İstanbul", "İstanbul", "i\u{307}s", "X"), "Xtanbul");
    assert_eq!(replaced_text("İstanbul", "İstanbul", "İs", "X"), "Xtanbul");
}

/// A filler mark is a filler of its own: a configured phrase does not run on into it.
#[test]
fn a_filler_phrase_stops_at_a_filler_mark() {
    let mark = filmcraft_project::transcript::FILLER_MARK;
    let words: Vec<SeqWord> = ["a", mark, "a", "filler"].iter().enumerate().map(|(i, t)| sw(t, i)).collect();
    assert_eq!(find_fillers(&words, &["a filler".to_string()]), [1..2, 2..4]);
}

/// The straightforward search: restart the query at every position.
fn naive_search(words: &[SeqWord], query: &str) -> Vec<std::ops::Range<usize>> {
    let q: Vec<String> = query.split_whitespace().map(filmcraft_project::transcript::normalize_word).filter(|s| !s.is_empty()).collect();
    let norm: Vec<String> = words.iter().map(SeqWord::normalized).collect();
    let mut out = Vec::new();
    for i in 0..norm.len().saturating_sub(q.len().saturating_sub(1)) {
        if !q.is_empty() && q.iter().enumerate().all(|(k, qw)| if k + 1 == q.len() { norm[i + k].starts_with(qw.as_str()) } else { norm[i + k] == *qw }) {
            out.push(i..i + q.len());
        }
    }
    out
}

#[test]
fn phrase_search_matches_the_plain_search_on_repeated_words() {
    let mut x = 12345u32;
    let mut next = || {
        x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
        (x >> 16) as usize
    };
    for _ in 0..300 {
        let words: Vec<SeqWord> = (0..(next() % 30)).map(|i| sw(["a", "ab", "b"][next() % 3], i)).collect();
        let query: Vec<&str> = (0..(1 + next() % 5)).map(|_| ["a", "ab", "b"][next() % 3]).collect();
        let query = query.join(" ");
        assert_eq!(search(&words, &query), naive_search(&words, &query), "{query:?}");
    }
}

#[test]
fn a_long_repeated_prefix_does_not_make_search_quadratic() {
    let words: Vec<SeqWord> = (0..20_000).map(|i| sw("a", i)).collect();
    let query = format!("{}b", "a ".repeat(5_000));
    // (a quadratic search would need ~10^8 comparisons here; the result is the check, not a clock)
    assert!(search(&words, &query).is_empty());
}

/// Words said one after another, a quarter of a second each.
fn said(text: &str) -> Vec<SeqWord> {
    text.split_whitespace()
        .enumerate()
        .map(|(i, w)| SeqWord {
            text: w.into(),
            start: s(i as f64 * 0.25),
            end: s(i as f64 * 0.25 + 0.2),
            clip: ClipId(1),
            item: MEDIA,
            index: i,
            track: 0,
            speaker: None,
            confidence: 1.0,
            para: None,
        })
        .collect()
}

#[test]
#[allow(clippy::single_range_in_vec_init)] // each case lists the word ranges it expects
fn you_know_is_a_filler_unless_it_is_part_of_the_sentence() {
    let defaults: Vec<String> = DEFAULT_FILLERS.iter().map(|x| x.to_string()).collect();
    for (text, want) in [
        ("It was, you know, hard.", vec![2..4]),
        ("you know, I think so.", vec![0..2]),
        ("Well you know, it works.", vec![1..3]),
        ("It was hard, You know.", vec![3..5]),
        ("Do you know what I mean?", vec![]),
        ("As you know the plan changed.", vec![]),
        ("You know the guy from the shop?", vec![]),
        ("I don't know if you know how it is.", vec![]),
        ("Um, do you know, uh, where it is?", vec![0..1, 4..5]),
    ] {
        assert_eq!(find_fillers(&said(text), &defaults), want, "{text}");
    }
}

/// `said`, with a pause of a second before each word marked `|`.
fn said_with_pauses(text: &str) -> Vec<SeqWord> {
    let mut t = 0.0;
    let mut out = Vec::new();
    for w in text.split_whitespace() {
        if w == "|" {
            t += 1.0;
            continue;
        }
        let mut x = said(w).remove(0);
        (x.start, x.end, x.index) = (s(t), s(t + 0.2), out.len());
        out.push(x);
        t += 0.25;
    }
    out
}

#[test]
#[allow(clippy::single_range_in_vec_init)] // each case lists the word ranges it expects
fn so_is_a_filler_where_it_is_a_habit() {
    let defaults: Vec<String> = DEFAULT_FILLERS.iter().map(|x| x.to_string()).collect();
    for (text, want) in [
        ("So, I grew up here.", vec![0..1]),
        ("So I think it works.", vec![0..1]),
        ("Yes. So we left early.", vec![1..2]),
        ("It was, so, fine.", vec![2..3]),
        ("We tried and so.", vec![3..4]),
        ("So yeah.", vec![0..1]),
    ] {
        assert_eq!(find_fillers(&said(text), &defaults), want, "{text}");
    }
    // on its own between pauses
    assert_eq!(find_fillers(&said_with_pauses("we went | so | then it rained"), &defaults), vec![2..3]);
}

#[test]
fn so_that_and_so_good_are_not_fillers() {
    let defaults: Vec<String> = DEFAULT_FILLERS.iter().map(|x| x.to_string()).collect();
    for text in [
        "I left so that she could rest.",
        "It was so good.",
        "So good to see you.",
        "So much fun.",
        "I think so.",
        "Not so far.",
        "And so on and so forth.",
        "It rained, so we left.",
        "I was tired so I left.",
        "Ten minutes or so.",
        "So incredibly hard.",
    ] {
        assert_eq!(find_fillers(&said(text), &defaults), vec![], "{text}");
    }
}

#[test]
#[allow(clippy::single_range_in_vec_init)] // each case lists the word ranges it expects
fn like_is_a_filler_where_it_is_a_habit() {
    let defaults: Vec<String> = DEFAULT_FILLERS.iter().map(|x| x.to_string()).collect();
    for (text, want) in [
        ("It was, like, huge.", vec![2..3]),
        ("It took like five minutes.", vec![2..3]),
        ("About like 20 people came.", vec![1..2]),
        ("It was like a hundred.", vec![2..3]),
        ("And she was like, no way.", vec![3..4]),
        ("I'm like, no.", vec![1..2]),
        ("He was like \"why\".", vec![2..3]),
        ("It was like, like huge.", vec![2..3]),
        ("Like, I don't know.", vec![0..1]),
    ] {
        assert_eq!(find_fillers(&said(text), &defaults), want, "{text}");
    }
    assert_eq!(find_fillers(&said_with_pauses("it was | like | huge"), &defaults), vec![2..3]);
}

#[test]
fn like_that_carries_meaning_is_not_a_filler() {
    let defaults: Vec<String> = DEFAULT_FILLERS.iter().map(|x| x.to_string()).collect();
    for text in [
        "I like it.",
        "Would you like some?",
        "They like to run.",
        "It looks like rain.",
        "I feel like a kid.",
        "Just like that.",
        "Something like that.",
        "Like this.",
        "It was like a dream.",
        "It looks like 20 people.",
        "I like 5 of them.",
        "I'd like two.",
        "He likes it, likely.",
        "They look alike.",
        "She liked it.",
    ] {
        assert_eq!(find_fillers(&said(text), &defaults), vec![], "{text}");
    }
}

/// The words as they are once `hits` are cut with a ripple: later words move up by the time cut.
fn after_cut(words: &[SeqWord], hits: &[std::ops::Range<usize>]) -> Vec<SeqWord> {
    let mut cut = 0;
    let mut out = Vec::new();
    for (i, w) in words.iter().enumerate() {
        if hits.iter().any(|h| h.contains(&i)) {
            cut += w.end.0 - w.start.0;
            continue;
        }
        let mut w = w.clone();
        (w.start, w.end) = (Tick(w.start.0 - cut), Tick(w.end.0 - cut));
        out.push(w);
    }
    out
}

#[test]
#[allow(clippy::single_range_in_vec_init)] // each case lists the word ranges it expects
fn every_filler_is_listed_at_once_so_deleting_all_leaves_none() {
    let defaults: Vec<String> = DEFAULT_FILLERS.iter().map(|x| x.to_string()).collect();
    for (text, want) in [
        // "Like," is set apart once "um" is gone
        ("We build things. Yeah. um Like, Ethan, you like, kind of.", vec![4..5, 5..6]),
        ("Yeah. [filler] Like, Ethan.", vec![1..2, 2..3]),
        // "you know" once "um" is gone: one filler, the "um" inside it
        ("It works, you um know, every time.", vec![2..5]),
        // a start passes through a filler
        ("Right. uh So we left.", vec![1..2, 2..3]),
    ] {
        let words = said(text);
        let hits = find_fillers(&words, &defaults);
        assert_eq!(hits, want, "{text}");
        assert_eq!(find_fillers(&after_cut(&words, &hits), &defaults), vec![], "{text}: nothing is left to list after Delete all");
    }
}

#[test]
fn a_sentence_start_left_by_removed_words_reads_with_a_capital() {
    let mut q = seq();
    // "…the show. Um, today we talk…": the clip skips "Um,"
    let um = fixture().words[4].clone();
    q.audio_tracks[0].items.push(clip(100, 0.0, um.start.0 as f64 / TICKS_PER_SECOND as f64, 0.0));
    let rest = um.end.0 as f64 / TICKS_PER_SECOND as f64;
    q.audio_tracks[0].items.push(clip(101, 5.0, 1.0, rest));
    let w = sequence_words(&q, &transcripts(), Some);
    assert_eq!(texts(&w)[3..5], ["show.", "Today"]);
    // the clip's own words keep their text
    assert_eq!(fixture().words[5].text, "today");
}

#[test]
fn sentence_starts_read_with_a_capital_and_other_words_as_they_are() {
    let mut w = said("well, i think so. and then mr. smith said yes! \"maybe\" iPhone e.g. this [filler] okay");
    capitalise_sentence_starts(&mut w);
    assert_eq!(
        texts(&w),
        ["Well,", "i", "think", "so.", "And", "then", "mr.", "smith", "said", "yes!", "\"Maybe\"", "iPhone", "e.g.", "this", "[filler]", "okay"]
    );
    let mut w = said("one. [filler] two.");
    capitalise_sentence_starts(&mut w);
    assert_eq!(texts(&w), ["One.", "[filler]", "Two."]);
    let mut w = said("yes we did so");
    for (k, name) in ["A", "A", "B", "B"].iter().enumerate() {
        w[k].speaker = Some(name.to_string());
    }
    capitalise_sentence_starts(&mut w);
    assert_eq!(texts(&w), ["Yes", "we", "Did", "so"]);
    let mut w = said("one two");
    w[1].para = Some(true);
    capitalise_sentence_starts(&mut w);
    assert_eq!(texts(&w), ["One", "Two"]);
}

#[test]
fn dual_iso_tracks_muted_solo_and_filler_heuristics() {
    let mut q = seq();
    // Dual-ISO interview: Host on A1 (item 10), Guest on A2 (item 11) overlapping in time
    let mut c1 = clip(100, 0.0, 2.0, 0.0);
    c1.item = ItemId(10);
    let mut c2 = clip(101, 0.5, 2.0, 0.0);
    c2.item = ItemId(11);
    q.audio_tracks[0].items.push(c1);
    q.audio_tracks[1].items.push(c2);

    let mut ts = Transcripts::new();
    let mut host = Transcript { language: "en".into(), ..Default::default() };
    host.words.push(filmcraft_project::Word::new("Host", Tick::from_seconds_f64(0.1), Tick::from_seconds_f64(0.4)));
    let mut guest = Transcript { language: "en".into(), ..Default::default() };
    guest.words.push(filmcraft_project::Word::new("Guest", Tick::from_seconds_f64(0.1), Tick::from_seconds_f64(0.4)));
    ts.insert(ItemId(10), Arc::new(host));
    ts.insert(ItemId(11), Arc::new(guest));

    assert_eq!(texts(&sequence_words(&q, &ts, Some)), ["Host", "Guest"]);
    // Muting A2 hides Guest; soloing A2 hides Host
    q.audio_tracks[1].muted = true;
    assert_eq!(texts(&sequence_words(&q, &ts, Some)), ["Host"]);
    q.audio_tracks[1].muted = false;
    q.audio_tracks[1].solo = true;
    assert_eq!(texts(&sequence_words(&q, &ts, Some)), ["Guest"]);

    // Filler false-positive regressions
    let defaults: Vec<String> = DEFAULT_FILLERS.iter().map(|x| x.to_string()).collect();
    assert_eq!(find_fillers(&said("That is what it was like."), &defaults), vec![]);
    assert_eq!(find_fillers(&said("You know what I mean."), &defaults), vec![]);
    assert_eq!(find_fillers(&said("So what? So did I. So am I."), &defaults), vec![]);
    assert_eq!(find_fillers(&said("Thank you. Know your limits."), &defaults), vec![]);
    // Non-English default fillers skip English-only heuristics
    assert_eq!(find_fillers_for_language(&said("So, like, um"), &defaults, "es"), vec![2..3]);

    // Adjacent fillers coalesce into a single range without leaving a 1-frame blip
    let adj = said("Hello, um like, world");
    let hits = find_fillers(&adj, &defaults);
    assert_eq!(hits, vec![1..2, 2..3]);
    let ranges = filler_ranges(&adj, &hits, FrameRate::FPS_24);
    assert_eq!(ranges.len(), 1);
}

#[test]
fn batched_ripple_delete_matches_sequential_extract_with_links_and_reverse() {
    let mut base = seq();
    let mut v1 = clip(1, 0.0, 10.0, 1.0);
    v1.link = Some(42);
    let mut a1 = clip(2, 0.0, 10.0, 1.0);
    a1.link = Some(42);
    let mut rev = clip(3, 10.0, 6.0, 2.0);
    rev.reverse = true;
    base.video_tracks[0].items.push(v1);
    base.audio_tracks[0].items.push(a1);
    base.audio_tracks[0].items.push(rev);

    let ranges = vec![TimeRange::from_bounds(s(1.0), s(2.0)), TimeRange::from_bounds(s(4.0), s(5.5)), TimeRange::from_bounds(s(11.0), s(13.0))];

    let mut batched = base.clone();
    let mut next_b = 100u64;
    let no_limit = |_: ItemId| None;
    let from_zero = |_: ItemId| Tick::ZERO;
    let mut ctx_b = EditCtx { next_id: &mut next_b, media_duration: &no_limit, media_start: &from_zero, min_duration: R.frame_duration() };
    let cut_b = ripple_delete_ranges(&mut batched, ranges.clone(), &mut ctx_b);

    let mut sequential = base;
    let mut next_s = 100u64;
    let mut ctx_s = EditCtx { next_id: &mut next_s, media_duration: &no_limit, media_start: &from_zero, min_duration: R.frame_duration() };
    let tracks: Vec<TrackId> = sequential.all_tracks().filter(|t| !t.locked).map(|t| t.id).collect();
    for r in merge_ranges(ranges).into_iter().rev() {
        crate::extract(&mut sequential, &tracks, r, &mut ctx_s);
    }

    assert_eq!(cut_b, s(4.5));
    batched.check().unwrap();
    sequential.check().unwrap();
    let sig = |q: &Sequence| -> Vec<(usize, Tick, Tick, Tick, bool)> {
        q.all_tracks().enumerate().flat_map(|(ti, tr)| tr.items.iter().map(move |i| (ti, i.start, i.duration, i.source_in, i.reverse))).collect()
    };
    assert_eq!(sig(&batched), sig(&sequential));
    // Linked V1 and A1 pieces stay linked after batched splits
    assert_eq!(batched.video_tracks[0].items.len(), 3);
    for k in 0..3 {
        assert_eq!(batched.video_tracks[0].items[k].link, batched.audio_tracks[0].items[k].link);
        assert!(batched.video_tracks[0].items[k].link.is_some());
    }
}

#[test]
fn word_at_returns_the_earlier_word_after_an_overlap_ends() {
    let mut t = fixture();
    t.words.truncate(3);
    for (word, (start, end)) in t.words.iter_mut().zip([(0.2, 0.4), (1.0, 1.6), (2.04, 2.12)]) {
        word.start = s(start);
        word.end = s(end);
    }
    let mut q = seq();
    q.audio_tracks[0].items.push(clip(100, 1.4, 0.4, 2.0));
    q.audio_tracks[1].items.push(clip(101, 0.0, 1.8, 0.0));
    // The long word's midpoint is before the A1 clip, so it survives track deduplication.
    let w = sequence_words(&q, &Transcripts::from([(MEDIA, Arc::new(t))]), Some);
    assert_eq!(w.iter().map(|word| word.track).collect::<Vec<_>>(), [1, 1, 0]);
    assert_eq!(word_at(&w, s(1.48)), Some(2));
    assert_eq!(word_at(&w, s(1.56)), Some(1));
    assert_eq!(word_at(&w, s(1.6)), None);
}

#[test]
fn indexed_word_lookup_matches_overlap_and_gap_boundaries() {
    let mut t = fixture();
    t.words.truncate(3);
    for (word, (start, end)) in t.words.iter_mut().zip([(0.2, 0.4), (1.0, 1.6), (2.04, 2.12)]) {
        word.start = s(start);
        word.end = s(end);
    }
    let mut q = seq();
    q.audio_tracks[0].items.push(clip(100, 1.4, 0.4, 2.0));
    q.audio_tracks[1].items.push(clip(101, 0.0, 1.8, 0.0));
    let words = sequence_words(&q, &Transcripts::from([(MEDIA, Arc::new(t))]), Some);
    let lookup = WordLookup::new(words);

    for i in 0..=175 {
        let time = s(f64::from(i) / 100.0);
        assert_eq!(lookup.word_at(time), word_at(lookup.words(), time), "t={time:?}");
    }
    assert_eq!(lookup.word_at(s(1.48)), Some(2));
    assert_eq!(lookup.word_at(s(1.56)), Some(1));
    assert_eq!(lookup.word_at(s(1.6)), None);
    assert_eq!(WordLookup::default().word_at(s(0.0)), None);
}

#[test]
fn indexed_word_lookup_bounds_work_after_a_long_transcript() {
    const WORDS: usize = 20_000;
    let mut words: Vec<_> = (0..=WORDS)
        .map(|index| {
            // Synthetic ticks: short words, then a longer gap before the last word.
            let start = if index == WORDS { 4 * index + 100 } else { 4 * index } as i64;
            SeqWord {
                text: "word".into(),
                start: Tick(start),
                end: Tick(start + 2),
                clip: ClipId(1),
                item: MEDIA,
                index,
                track: 0,
                speaker: None,
                confidence: 1.0,
                para: None,
            }
        })
        .collect();
    let gap = 4 * WORDS as i64;

    let check = |lookup: WordLookup, expected| {
        let height = WORDS.next_power_of_two().ilog2() as usize;
        for t in gap..gap + 64 {
            let mut probes = 0;
            assert_eq!(lookup.word_at_with_probe(Tick(t), || probes += 1), expected);
            assert!((1..=3 * height + 4).contains(&probes), "{probes} inspected boundaries at tick {t}");
        }
    };
    check(WordLookup::new(words.clone()), None);

    // Expired words cannot hide the only still active word, even if it started long ago.
    words[0].end = Tick(gap + 64);
    check(WordLookup::new(words), Some(0));
}
