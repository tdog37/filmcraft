//! Text-based editing commands (`transcript.*`): the Text panel ▸ Transcript tab.
//!
//! Transcripts belong to media items (`Project::transcripts`, media time); the sequence transcript
//! is derived from them ([`filmcraft_edit::transcript::sequence_words`]). Words of the sequence
//! transcript are addressed by index (`from`, `to`, inclusive), as `transcript.inspect` lists them.
//!
//! Speech recognition goes through a [`Transcriber`]: [`Session::transcriber`] when a host or a
//! test installed one, else the Whisper model named by `model` from `<data dir>/models` (needs the
//! engine feature `whisper`; without it `transcript.generate` fails with a clear error, and agents
//! can still bring their own transcript with `transcript.set`).

use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

use serde_json::{Value, json};

use filmcraft_edit as edit;
use filmcraft_edit::transcript::{self as tx, CaptionRules, SeqWord};
use filmcraft_project::{CaptionFormat, CaptionTrack, ClipId, ItemId, ItemKind, Project, TrackId, Transcript};
use filmcraft_speech::{Options, SpeechError, Transcriber};
use filmcraft_time::{TICKS_PER_SECOND, Tick, TimeRange};

use crate::commands::{CommandSpec, always, bad, bool_p, f64_p, has_seq, str_p, u64_p};
use crate::{EngineError, Result, Session};

mod edits;
mod files;
pub mod sections;

type Run = fn(&mut Session, &Value) -> Result<Value>;
type Enabled = fn(&Session) -> std::result::Result<(), String>;

fn spec(id: &'static str, label: &'static str, menu: &'static [&'static str], params: &'static str, enabled: Enabled, run: Run, journal: bool) -> CommandSpec {
    CommandSpec { id, label, menu, shortcut: None, params, enabled, run, journal, named: crate::commands::NamedKeys::NONE }
}

/// Where downloaded speech models live (`<data dir>/models`).
pub fn models_dir() -> Option<std::path::PathBuf> {
    crate::autosave::default_data_dir().map(|d| d.join("models"))
}

/// Whether this build can transcribe with Whisper (feature `whisper`).
pub fn speech_available() -> bool {
    filmcraft_speech::available()
}

/// Whether a forced-aligner acoustic model is configured (`FILMCRAFT_ALIGNER` or `<models>/aligner`).
pub fn aligner_available() -> bool {
    let dir = std::env::var_os("FILMCRAFT_ALIGNER").filter(|v| !v.is_empty()).map(std::path::PathBuf::from).or_else(|| models_dir().map(|d| d.join("aligner")));
    dir.is_some_and(|d| d.join("final.mdl").is_file())
}

/// The words of the active sequence's transcript (resolving subclips and nested sequences).
pub fn sequence_words(s: &Session) -> Vec<SeqWord> {
    match s.active_sequence() {
        Some(q) => tx::sequence_words_in_project(&s.project, q),
        None => Vec::new(),
    }
}

/// The words of a media item's transcript as the Text panel's source view lists them (media time).
pub fn source_words(s: &Session, item: ItemId) -> Vec<SeqWord> {
    media_item(s, item).and_then(|m| s.project.transcripts.get(&m).map(|t| tx::source_words(t, m))).unwrap_or_default()
}

/// `item`, the clip whose own transcript a command works on: an item id. `None` when the key is
/// absent or null (the sequence transcript). Anything else (text, a fraction, a negative number)
/// is refused: read as absent, the command would work on the whole sequence instead; rounded, on
/// another item.
pub(super) fn item_p(p: &Value, cmd: &str) -> Result<Option<ItemId>> {
    let Some(v) = p.get("item").filter(|v| !v.is_null()) else { return Ok(None) };
    v.as_u64()
        .or_else(|| v.as_f64().filter(|f| f.fract() == 0.0 && (0.0..=9.0e15).contains(f)).map(|f| f as u64))
        .map(|i| Some(ItemId(i)))
        .ok_or_else(|| bad(cmd, "`item` is an item id: a whole number"))
}

/// The words a command works on: the transcript of `item` when it names one (media time, the
/// source view), else the sequence transcript.
fn view_words(s: &Session, p: &Value, cmd: &str) -> Result<Vec<SeqWord>> {
    match item_p(p, cmd)? {
        Some(i) => {
            let item = media_item(s, i).filter(|m| s.project.transcripts.contains_key(m)).ok_or_else(|| bad(cmd, "the item has no transcript"))?;
            Ok(source_words(s, item))
        }
        None => Ok(sequence_words(s)),
    }
}

/// Whether the command works on a clip's own transcript (`item`), as [`view_words`] decides it.
pub(super) fn source_view_p(p: &Value) -> bool {
    p.get("item").is_some_and(|v| !v.is_null())
}

/// A word index from `key`: a whole number, 0 or more. `None` when the key is absent. Anything
/// else (a negative or fractional number, text) is refused: rounded to an index, it would name a
/// word the caller did not.
pub(super) fn index_p(p: &Value, key: &str, cmd: &str) -> Result<Option<usize>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else { return Ok(None) };
    whole(v).map(Some).ok_or_else(|| bad(cmd, format!("`{key}` is a word index: a whole number, 0 or more")))
}

/// A whole number, 0 or more, as an index (`3` or `3.0`; not `-1`, `1.5` or `"3"`).
fn whole(v: &Value) -> Option<usize> {
    v.as_u64().or_else(|| v.as_f64().filter(|f| f.fract() == 0.0 && (0.0..=9.0e15).contains(f)).map(|f| f as u64)).and_then(|n| usize::try_from(n).ok())
}

/// `mode`, one of two names: whether it is the second. The first when the key is absent. A value
/// that is neither name, or is not text, is refused rather than read as the first.
fn second_mode_p(p: &Value, cmd: &str, first: &str, second: &str) -> Result<bool> {
    match p.get("mode") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::String(m)) if m == first => Ok(false),
        Some(Value::String(m)) if m == second => Ok(true),
        Some(other) => Err(bad(cmd, format!("`mode` is {first} or {second}, not {other}"))),
    }
}

/// The frame rate the words of [`view_words`] are timed against.
fn view_rate(s: &Session, p: &Value) -> filmcraft_time::FrameRate {
    item_p(p, "").ok().flatten().and_then(|i| crate::clip_ops::source_view(s, i)).map(|v| v.rate).unwrap_or_else(|| s.sequence_rate())
}

fn has_transcript(s: &Session) -> std::result::Result<(), String> {
    let q = s.active_sequence().ok_or_else(|| "no active sequence".to_string())?;
    if tx::has_sequence_words(&s.project, q) { Ok(()) } else { Err("the sequence has no transcript (Transcribe first)".into()) }
}

fn has_transcripts(s: &Session) -> std::result::Result<(), String> {
    if s.project.transcripts.is_empty() { Err("there are no transcripts".into()) } else { Ok(()) }
}

/// Why speech-to-text can't run in this build (no installed transcriber, built without `whisper`).
pub(crate) const NO_SPEECH: &str =
    "speech-to-text is not available in this build (built without the `whisper` feature); import a transcript with transcript.set instead";

/// `transcript.generate` can run: a host installed a transcriber or the build has speech-to-text
/// (#97: it reported enabled and then always failed).
pub(crate) fn can_transcribe(s: &Session) -> std::result::Result<(), String> {
    if s.transcriber.is_some() || speech_available() { Ok(()) } else { Err(NO_SPEECH.into()) }
}

/// `transcript.downloadModel` can run: built with `speech-download` (#98).
fn can_download(_: &Session) -> std::result::Result<(), String> {
    if cfg!(feature = "speech-download") {
        Ok(())
    } else {
        Err("model downloads are not available in this build (built without the `speech-download` feature)".into())
    }
}

/// The media item behind a project item (subclips resolve to their parent).
fn media_item(s: &Session, item: ItemId) -> Option<ItemId> {
    s.project.resolve_media(item).map(|(root, _, _)| root)
}

fn ids_p(p: &Value, k: &str) -> Option<Vec<ItemId>> {
    p.get(k).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(ItemId).collect())
}

/// Collect enabled audio clip item ids from `seq`, descending into nested sequences.
fn sequence_audio_items(project: &Project, seq: &filmcraft_project::Sequence, depth: usize, out: &mut Vec<ItemId>) {
    if depth > 8 {
        return;
    }
    for track in &seq.audio_tracks {
        for it in &track.items {
            if !it.enabled {
                continue;
            }
            if let Some(nested) = project.sequence(it.item) {
                sequence_audio_items(project, nested, depth + 1, out);
            } else {
                out.push(it.item);
            }
        }
    }
}

/// Items to transcribe: `items` / `item`, else if `sequence: true` the active sequence's enabled
/// audio clips directly, else the Project panel selection, else the active sequence's enabled audio
/// clips. Subclips resolve to their media; duplicates are removed.
fn targets(s: &Session, p: &Value) -> Vec<ItemId> {
    let sequence_only = bool_p(p, "sequence").unwrap_or(false);
    let mut raw = ids_p(p, "items").or_else(|| u64_p(p, "item").map(|i| vec![ItemId(i)])).unwrap_or_default();
    if raw.is_empty() && !sequence_only {
        raw = s.state.project_selection.clone();
    }
    if raw.is_empty()
        && let Some(q) = s.active_sequence()
    {
        sequence_audio_items(&s.project, q, 0, &mut raw);
    }
    let mut seen: HashSet<ItemId> = HashSet::new();
    let mut out = Vec::new();
    for i in raw {
        if let Some(m) = media_item(s, i)
            && seen.insert(m)
        {
            out.push(m);
        }
    }
    out
}

/// The longest media item `transcript.generate` reads. 6 hours of mono 16 kHz audio is about
/// 1.4 GB here; while Whisper analyses it, the padded copy (about 1.4 GB), the power spectrum
/// (about 1.7 GB) and the mel spectrogram (about 0.7 GB) are alive too, so the peak is near 5 GB.
/// Those buffers are reserved fallibly, so a refusal is an error, but a system that
/// over-commits memory may not refuse.
const MAX_TRANSCRIBE_SECONDS: i64 = 6 * 3600;
/// How much audio is decoded at a time. The whole of a long recording in one read is over the
/// media layer's per-buffer limit (`MAX_AUDIO_BUFFER_BYTES`: a 70-minute stereo file at 16 kHz
/// already is), so it is read in pieces and downmixed as it goes.
const AUDIO_CHUNK_SECONDS: i64 = 300;
const MAX_AUDIO_CHUNK_BYTES: u64 = 64 * 1024 * 1024;

fn audio_chunk_frames(rate: i64, source_rate: u32, channels: u32) -> Option<i64> {
    audio_chunk_frames_with_usize_limit(rate, source_rate, channels, usize::MAX as u64)
}

fn audio_chunk_frames_with_usize_limit(rate: i64, source_rate: u32, channels: u32, usize_limit: u64) -> Option<i64> {
    if channels > filmcraft_media::MAX_AUDIO_CHANNELS {
        return None;
    }
    let channels = channels.max(1);
    let bytes_per_frame = u64::from(channels).saturating_mul(std::mem::size_of::<f32>() as u64);
    let max_frames = MAX_AUDIO_CHUNK_BYTES / bytes_per_frame;
    // Decoders may add two interpolation samples to the source window.
    let source_frame_budget = max_frames.checked_sub(2)?;
    let source_rate =
        if source_rate == 0 || source_rate > filmcraft_media::MAX_AUDIO_SAMPLE_RATE { filmcraft_media::MAX_AUDIO_SAMPLE_RATE } else { source_rate };
    let rate = u32::try_from(rate).ok()?;
    if rate == 0 {
        return None;
    }
    let source_limited = (u128::from(source_frame_budget) * u128::from(rate) / u128::from(source_rate)).min(i64::MAX as u128) as i64;
    let output_limited = i64::try_from(max_frames).unwrap_or(i64::MAX);
    // resample_source_frames checks `frames * source_rate + output_rate - 1` in usize.
    let arithmetic_limited = (u128::from(usize_limit).saturating_sub(u128::from(rate - 1)) / u128::from(source_rate)).min(i64::MAX as u128) as i64;
    let mut frames = AUDIO_CHUNK_SECONDS.saturating_mul(i64::from(rate)).min(output_limited).min(source_limited).min(arithmetic_limited);
    while frames > 0 {
        let source_frames = filmcraft_media::resample_source_frames(frames as usize, source_rate, rate).ok()?.saturating_add(2);
        if u64::try_from(source_frames).ok()?.saturating_mul(bytes_per_frame) <= MAX_AUDIO_CHUNK_BYTES {
            return Some(frames);
        }
        frames -= 1;
    }
    None
}

/// Mono 16 kHz audio of a media item: `Ok(None)` when it has no audio, `Err` when its audio
/// cannot be read (a decoding error, or longer than [`MAX_TRANSCRIBE_SECONDS`]).
fn item_audio(s: &Session, item: ItemId) -> std::result::Result<Option<Vec<f32>>, String> {
    let Some(project_item) = s.project.item(item) else { return Ok(None) };
    let dur = match &project_item.kind {
        ItemKind::Media(m) => m.duration(),
        _ => return Ok(None),
    };
    if project_item.as_media().is_some_and(|media| media.offline) {
        return Err(format!("{}: media is offline", project_item.name));
    }
    let name = &project_item.name;
    // Preserve any pending flag left by an earlier media request while isolating this read's deferrals.
    struct RestorePending(bool);
    impl Drop for RestorePending {
        fn drop(&mut self) {
            if self.0 {
                filmcraft_media::pending::mark();
            }
        }
    }
    let _restore_pending = RestorePending(filmcraft_media::pending::take());
    let Some(src) = s.source(item) else {
        if filmcraft_media::pending::take() {
            return Err(format!("{name}: media is still loading"));
        }
        return Ok(None);
    };
    if filmcraft_media::pending::take() {
        return Err(format!("{name}: media is still loading"));
    }
    // The recorded status may belong to the missing original even when resolve selected a live
    // proxy. Only the resolved source tells us whether this read would return the silent slate.
    let offline_status = s.media.offline_status(item);
    if src.is_offline_slate() {
        let detail = offline_status.as_ref().map_or_else(|| "offline fallback source".to_string(), |offline| offline.error.clone());
        return Err(format!("{name}: media is offline: {detail}"));
    }
    if !src.info().has_audio() {
        return Ok(None);
    }
    let sr = filmcraft_speech::SAMPLE_RATE;
    let rate = i64::from(sr);
    let live_dur = src.info().duration;
    let effective_dur = if live_dur > Tick::ZERO { live_dur } else { dur };
    let len = effective_dur.to_units_floor(rate).max(0);
    if len > MAX_TRANSCRIBE_SECONDS.saturating_mul(rate) {
        return Err(format!("{name}: longer than {} hours, too long to transcribe in one go", MAX_TRANSCRIBE_SECONDS / 3600));
    }
    let audio_info = src.audio_info();
    let channels = audio_info.map_or(1, |audio| audio.channels);
    let source_rate = audio_info.map_or(filmcraft_media::MAX_AUDIO_SAMPLE_RATE, |audio| audio.sample_rate);
    let chunk =
        audio_chunk_frames(rate, source_rate, channels).ok_or_else(|| format!("{name}: invalid audio format ({source_rate} Hz, {channels} channels)"))?;
    let mut out: Vec<f32> = Vec::new();
    out.try_reserve_exact(usize::try_from(len).unwrap_or(0)).map_err(|e| format!("{name}: not enough memory for its audio ({e})"))?;
    let native_downsample = audio_info.map(|a| a.sample_rate).filter(|&r| r > sr && r <= filmcraft_media::MAX_AUDIO_SAMPLE_RATE);
    let effective_chunk = if native_downsample.is_some() { chunk.saturating_sub(32).max(1) } else { chunk };
    let mut start = 0i64;
    while start < len {
        let frames = usize::try_from(effective_chunk.min(len - start)).unwrap_or(0);
        if frames == 0 {
            break;
        }
        let mut mixed = if let Some(src_rate) = native_downsample {
            let ratio = f64::from(src_rate) / f64::from(sr);
            let pad = ((filmcraft_speech::RESAMPLE_HALF_LOBES as f64) * ratio).ceil() as i64 + 2;
            let src_start = ((start as f64 * ratio).floor() as i64 - pad).max(0);
            let src_end = (((start + frames as i64) as f64 * ratio).ceil() as i64 + pad).max(src_start);
            let src_frames = usize::try_from(src_end - src_start).unwrap_or(0);
            let buf = src.audio(src_start, src_frames, src_rate).map_err(|e| format!("{name}: cannot read its audio: {e}"))?;
            let mono = filmcraft_speech::downmix(&buf.channels);
            filmcraft_speech::resample_window_mono(&mono, src_start, src_rate, start, frames, sr)
        } else {
            let buf = src.audio(start, frames, sr).map_err(|e| format!("{name}: cannot read its audio: {e}"))?;
            filmcraft_speech::downmix(&buf.channels)
        };
        // Keep exact sample alignment with `start`: pad short reads with silence instead of drifting all later timestamps.
        if mixed.len() < frames {
            mixed.resize(frames, 0.0);
        } else if mixed.len() > frames {
            mixed.truncate(frames);
        }
        out.extend(mixed);
        start = start.saturating_add(frames as i64);
    }
    if filmcraft_media::pending::take() {
        return Err(format!("{name}: media is still loading"));
    }
    Ok(Some(out))
}

fn speech_err(e: SpeechError) -> EngineError {
    EngineError::Other(e.to_string())
}

/// The transcriber to use: the installed one, else the named catalogue model.
fn transcriber(s: &Session, p: &Value) -> Result<Arc<dyn Transcriber>> {
    if let Some(t) = &s.transcriber {
        return Ok(t.clone());
    }
    // Settings ▸ Media Analysis & Transcription ▸ Speech model
    let model = str_p(p, "model").unwrap_or(&s.prefs.media_analysis.whisper_model);
    if filmcraft_speech::models::find(model).is_none() {
        return Err(speech_err(SpeechError::UnknownModel(model.into())));
    }
    if !filmcraft_speech::available() {
        return Err(EngineError::Other(NO_SPEECH.into()));
    }
    let dir = models_dir().ok_or_else(|| EngineError::Other("no data directory for speech models".into()))?;
    filmcraft_speech::load(&dir, model).map_err(speech_err)
}

/// The forced aligner's model folder for `transcript.generate`, if it is to run: `align` names
/// the folder, or is `true` for `FILMCRAFT_ALIGNER` (else the speech models folder's `aligner`)
/// or `false` for none; without `align`, `FILMCRAFT_ALIGNER` turns it on when set.
fn aligner_dir(p: &Value) -> Result<Option<std::path::PathBuf>> {
    let env = || std::env::var_os("FILMCRAFT_ALIGNER").filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    match p.get("align") {
        None | Some(Value::Null) => Ok(env()),
        Some(Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) => env()
            .or_else(|| models_dir().map(|d| d.join("aligner")))
            .map(Some)
            .ok_or_else(|| EngineError::Other("no data directory for the aligner model".into())),
        Some(Value::String(d)) if !d.is_empty() => Ok(Some(d.into())),
        Some(_) => Err(bad("transcript.generate", "`align` is true, false or the aligner model's folder")),
    }
}

fn generate(s: &mut Session, p: &Value) -> Result<Value> {
    let items = targets(s, p);
    if items.is_empty() {
        return Err(bad("transcript.generate", "nothing to transcribe (pass `items`, select clips, or open a sequence with audio)"));
    }
    let explicit_align = matches!(p.get("align"), Some(Value::String(d)) if !d.is_empty());
    let aligner = aligner_dir(p)?.map(|d| filmcraft_speech::align::load_cached(&d)).transpose().map_err(speech_err)?;
    let t = transcriber(s, p)?;
    // Settings ▸ Media Analysis & Transcription: language (or auto-detect) and speaker labelling
    let ma = &s.prefs.media_analysis;
    let default_language = if ma.language_auto_detect { None } else { Some(ma.default_language.clone()) };
    let opts = Options {
        language: match str_p(p, "language") {
            Some(l) => Some(l).filter(|l| !l.is_empty() && *l != "auto").map(str::to_string),
            None => default_language,
        },
        diarize: bool_p(p, "diarize").unwrap_or(ma.speaker_labeling != "off"),
        max_speakers: u64_p(p, "maxSpeakers").map(|n| n.clamp(1, 32) as usize).unwrap_or(Options::default().max_speakers),
    };
    let mut done: Vec<(ItemId, Transcript)> = Vec::new();
    let mut skipped = Vec::new();
    let mut unreadable: Vec<String> = Vec::new();
    let mut aligned = Vec::new();
    for item in items {
        let audio = match item_audio(s, item) {
            Ok(Some(audio)) => audio,
            Ok(None) => {
                skipped.push(item.0);
                continue;
            }
            Err(e) => {
                log::warn!("transcript.generate: {e}");
                skipped.push(item.0);
                unreadable.push(e);
                continue;
            }
        };
        let mut tr = t.transcribe(&audio, &opts, &mut |_, _| true).map_err(speech_err)?;
        tr.normalize();
        // Re-time the recogniser's words with the forced aligner, skipping incompatible non-English
        // transcripts unless the caller explicitly passed a custom aligner folder.
        aligned.push(aligner.as_ref().and_then(|a| {
            let non_english = !tr.language.is_empty() && !tr.language.eq_ignore_ascii_case("en");
            if !explicit_align && non_english && a.dictionary_hit_rate(&tr.words) < 0.25 {
                log::warn!("transcript.generate: skipping forced aligner for non-English clip ({})", tr.language);
                return None;
            }
            let r = a.align(&audio, &mut tr.words);
            tr.normalize();
            // Re-run speaker diarization on the aligned word boundaries when diarization is
            // enabled and alignment placed words, so speaker turns land cleanly on true edges.
            if opts.diarize && r.placed > 0 {
                let dparams = filmcraft_speech::diarize::Params { max_speakers: opts.max_speakers, ..Default::default() };
                filmcraft_speech::diarize::diarize(&audio, &mut tr, &dparams);
            }
            Some(json!({"placed": r.placed, "kept": r.kept, "unknown": r.unknown, "pieces": r.pieces, "failedPieces": r.failed_pieces}))
        }));
        done.push((item, tr));
    }
    if done.is_empty() {
        // say why a clip with audio could not be read, not that there was no audio
        if let Some(e) = unreadable.first() {
            return Err(EngineError::Other(e.clone()));
        }
        return Err(EngineError::Other("none of the clips has audio to transcribe".into()));
    }
    let report: Vec<Value> = done
        .iter()
        .zip(aligned)
        .map(|((i, t), a)| {
            let mut v = json!({"item": i.0, "words": t.words.len(), "speakers": t.speakers.len(), "language": t.language, "source": t.source});
            if let Some(a) = a {
                v["aligned"] = a;
            }
            v
        })
        .collect();
    s.edit("Transcribe", move |pr, _| {
        for (i, t) in done {
            pr.transcripts.insert(i, Arc::new(t));
        }
        Ok(())
    })?;
    Ok(json!({"items": report, "skipped": skipped, "errors": unreadable}))
}

/// `transcript.align`: re-time existing clip transcripts against their audio with the forced
/// aligner without re-running speech recognition.
fn align_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "transcript.align";
    let dir = match aligner_dir(p)? {
        Some(d) => d,
        None => models_dir().map(|d| d.join("aligner")).ok_or_else(|| bad(cmd, "no aligner model folder configured"))?,
    };
    let aligner = filmcraft_speech::align::load_cached(&dir).map_err(speech_err)?;
    let items: Vec<ItemId> = targets(s, p).into_iter().filter(|i| s.project.transcripts.contains_key(i)).collect();
    if items.is_empty() {
        return Err(bad(cmd, "no transcribed clips to align"));
    }
    let mut updated: Vec<(ItemId, Transcript, Value)> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    for item in items {
        let Some(existing) = s.project.transcripts.get(&item).cloned() else { continue };
        let audio = match item_audio(s, item) {
            Ok(Some(a)) => a,
            Ok(None) => continue,
            Err(e) => {
                errors.push(e);
                continue;
            }
        };
        let mut tr = (*existing).clone();
        tr.normalize();
        let r = aligner.align(&audio, &mut tr.words);
        tr.normalize();
        let stats = json!({"item": item.0, "placed": r.placed, "kept": r.kept, "unknown": r.unknown, "pieces": r.pieces, "failedPieces": r.failed_pieces});
        updated.push((item, tr, stats));
    }
    if updated.is_empty() {
        if let Some(e) = errors.first() {
            return Err(EngineError::Other(e.clone()));
        }
        return Err(EngineError::Other("none of the clips has audio to align".into()));
    }
    let report: Vec<Value> = updated.iter().map(|(_, _, st)| st.clone()).collect();
    s.edit("Align Transcript", move |pr, _| {
        for (item, tr, _) in updated {
            pr.transcripts.insert(item, Arc::new(tr));
        }
        Ok(())
    })?;
    Ok(json!({"items": report, "errors": errors}))
}

/// Enabled audio placements, including media inside nested sequences, without recursive walks.
fn audio_placements(project: &Project) -> impl Iterator<Item = (ItemId, ClipId, ItemId)> + '_ {
    project.sequences().filter_map(|item| item.as_sequence().map(|q| (item.id, q))).flat_map(|(sequence, q)| {
        q.audio_tracks.iter().flat_map(|track| &track.items).filter(|clip| clip.enabled).map(move |clip| (sequence, clip.id, clip.item))
    })
}

/// Transcribe newly placed audio once per underlying media item. This runs after the outermost
/// editing command so every placement route shares the same scope, including paste and expansion.
pub(crate) fn auto_transcribe_sequence_clips(s: &mut Session, before: &Project) -> Result<()> {
    let old: HashSet<_> = audio_placements(before).collect();
    let items: BTreeSet<_> = audio_placements(&s.project)
        .filter(|placement| !old.contains(placement))
        .filter_map(|(_, _, item)| s.project.resolve_media(item))
        .filter(|(root, media, _)| media.info.has_audio() && !s.project.transcripts.contains_key(root))
        .map(|(root, _, _)| root.0)
        .collect();
    if items.is_empty() {
        return Ok(());
    }
    // Fold the transcript into the placement's undo step. Preserve the whole history, including
    // its bounded oldest entry and merge key; generate's own edit must not consume another slot.
    let history = s.history.clone();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| generate(s, &json!({"items": items}))))
        .unwrap_or_else(|_| Err(EngineError::Other("internal error during automatic transcription (see the crash log); the clips were placed".into())));
    s.history = history;
    result.map(|_| ())
}

fn set(s: &mut Session, p: &Value) -> Result<Value> {
    let item = u64_p(p, "item").map(ItemId).ok_or_else(|| bad("transcript.set", "`item` is required"))?;
    let item = media_item(s, item).ok_or_else(|| bad("transcript.set", "no such media item"))?;
    let v = p.get("transcript").cloned().ok_or_else(|| bad("transcript.set", "`transcript` is required"))?;
    let mut t: Transcript = serde_json::from_value(v).map_err(|e| bad("transcript.set", e.to_string()))?;
    if t.source.is_empty() {
        t.source = "imported".into();
    }
    t.normalize();
    t.check().map_err(|e| bad("transcript.set", e))?;
    let n = t.words.len();
    s.edit("Set Transcript", move |pr, _| {
        pr.transcripts.insert(item, Arc::new(t));
        Ok(())
    })?;
    Ok(json!({"item": item.0, "words": n}))
}

fn delete(s: &mut Session, p: &Value) -> Result<Value> {
    let items: Vec<ItemId> = match ids_p(p, "items").or_else(|| u64_p(p, "item").map(|i| vec![ItemId(i)])) {
        Some(v) => v.into_iter().filter_map(|i| media_item(s, i)).collect(),
        None => s.project.transcripts.keys().copied().collect(),
    };
    let n = items.iter().filter(|i| s.project.transcripts.contains_key(i)).count();
    if n == 0 {
        return Err(EngineError::Other("no transcript to delete".into()));
    }
    s.edit("Delete Transcript", move |pr, _| {
        for i in items {
            pr.transcripts.remove(&i);
        }
        Ok(())
    })?;
    Ok(json!({"deleted": n}))
}

fn word_json(i: usize, w: &SeqWord) -> Value {
    json!({"i": i, "text": w.text, "start": w.start.0, "end": w.end.0, "speaker": w.speaker, "clip": w.clip.0, "item": w.item.0, "index": w.index, "confidence": w.confidence})
}

fn inspect(s: &mut Session, p: &Value) -> Result<Value> {
    let words = view_words(s, p, "transcript.inspect")?;
    let gap = Tick::from_seconds_f64(f64_p(p, "paragraphGapSeconds").filter(|x| x.is_finite()).unwrap_or(1.5).max(0.0));
    let paras: Vec<Value> = tx::paragraphs(&words, gap)
        .into_iter()
        .map(|r| {
            let text = words[r.clone()].iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
            json!({"from": r.start, "to": r.end - 1, "speaker": words[r.start].speaker, "start": words[r.start].start.0, "end": words[r.end - 1].end.0, "text": text})
        })
        .collect();
    let speakers: Vec<String> = {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut v: Vec<String> = Vec::new();
        for w in &words {
            if let Some(n) = w.speaker.as_deref()
                && seen.insert(n)
            {
                v.push(n.to_string());
            }
        }
        v
    };
    // a clip's current word is under the Source monitor's playhead, and only while that clip is
    // open there
    let current = match item_p(p, "transcript.inspect")?.and_then(|i| media_item(s, i)) {
        None => tx::word_at(&words, s.playhead()),
        Some(media) if s.state.source_item == Some(media) => tx::word_at(&words, s.state.source_playhead),
        Some(_) => None,
    };
    Ok(json!({
        "words": words.iter().enumerate().map(|(i, w)| word_json(i, w)).collect::<Vec<_>>(),
        "paragraphs": paras,
        "speakers": speakers,
        "current": current,
        "items": s.project.transcripts.iter().map(|(i, t)| json!({"item": i.0, "words": t.words.len(), "language": t.language, "source": t.source, "speakers": t.speakers.iter().map(|k| &k.name).collect::<Vec<_>>()})).collect::<Vec<_>>(),
    }))
}

pub(crate) fn search_options(p: &Value) -> tx::SearchOptions {
    tx::SearchOptions { whole_word: bool_p(p, "wholeWord").unwrap_or(false), match_case: bool_p(p, "matchCase").unwrap_or(false) }
}

fn search(s: &mut Session, p: &Value) -> Result<Value> {
    let q = str_p(p, "query").ok_or_else(|| bad("transcript.search", "`query` is required"))?;
    let words = view_words(s, p, "transcript.search")?;
    let hits: Vec<Value> = tx::search_with(&words, q, search_options(p))
        .into_iter()
        .map(|r| json!({"from": r.start, "to": r.end - 1, "start": words[r.start].start.0, "end": words[r.end - 1].end.0}))
        .collect();
    Ok(json!({"matches": hits}))
}

/// Timeline range of the words `from..=to` (frame-snapped outward).
fn range_p(s: &Session, p: &Value, cmd: &str) -> Result<TimeRange> {
    let words = sequence_words(s);
    let from = index_p(p, "from", cmd)?.ok_or_else(|| bad(cmd, "`from` (word index) is required"))?;
    let to = index_p(p, "to", cmd)?.unwrap_or(from);
    tx::word_range(&words, from, to, s.sequence_rate()).ok_or_else(|| bad(cmd, format!("word index out of range (the transcript has {} words)", words.len())))
}

fn range_json(r: TimeRange) -> Value {
    json!({"start": r.start.0, "end": r.end().0})
}

fn select(s: &mut Session, p: &Value) -> Result<Value> {
    let r = range_p(s, p, "transcript.select")?;
    let fd = s.sequence_rate().frame_duration();
    // clicking from word to word is one undo step, not one per click
    s.edit_sequence_as("Mark Transcript Selection", Some("transcript.select"), |q, _, _| {
        q.mark_in = Some(r.start);
        q.mark_out = Some(r.end() - fd);
        Ok(())
    })?;
    s.set_playhead(r.start);
    Ok(range_json(r))
}

fn extract_or_lift(s: &mut Session, p: &Value, extract: bool) -> Result<Value> {
    let cmd = if extract { "transcript.extract" } else { "transcript.lift" };
    let r = range_p(s, p, cmd)?;
    let tg = s.targeting().targeted;
    // the cut goes to the clipboard, as the sequence's own Lift and Extract do: Paste puts the
    // words back somewhere else
    let cut = s.edit_sequence(if extract { "Extract Text" } else { "Lift Text" }, |q, ctx, st| {
        let cut = crate::commands::cut_range(q, &tg, r, ctx, st.copy_paste_sequence_markers);
        if extract {
            edit::extract(q, &tg, r, ctx);
            if st.ripple_sequence_markers {
                crate::sequence_tools::ripple_markers(&mut q.markers, r.end(), -r.duration);
            }
        } else {
            edit::lift(q, &tg, r, ctx);
        }
        q.mark_in = None;
        q.mark_out = None;
        Ok(cut)
    })?;
    let copied = crate::commands::store_cut(s, cut);
    s.set_playhead(r.start);
    let mut out = range_json(r);
    out["copied"] = json!(copied);
    Ok(out)
}

/// Copy the words `from..=to` (their clips on the targeted tracks) without changing the sequence.
fn copy(s: &mut Session, p: &Value) -> Result<Value> {
    let r = range_p(s, p, "transcript.copy")?;
    let tg = s.targeting().targeted;
    let q = s.active_sequence().ok_or(EngineError::NoSequence)?;
    // the copied pieces get ids of their own when pasted; nothing here is written to the project
    let mut next = s.project.next_id;
    let (no_limit, from_zero) = (|_: ItemId| None, |_: ItemId| Tick::ZERO);
    let mut ctx = edit::EditCtx { next_id: &mut next, media_duration: &no_limit, media_start: &from_zero, min_duration: s.sequence_rate().frame_duration() };
    let cut = crate::commands::cut_range(q, &tg, r, &mut ctx, s.state.copy_paste_sequence_markers);
    // nothing to copy: an error, and the clipboard keeps what it held (a Paste then would put
    // back something else than these words)
    let copied = crate::commands::store_cut(s, cut);
    if copied == 0 {
        return Err(EngineError::Other("no clips under those words on the targeted tracks: nothing was copied".into()));
    }
    let mut out = range_json(r);
    out["copied"] = json!(copied);
    Ok(out)
}

/// Paste the clipboard before word `at` (the word count: after the last word; absent, or 0 with
/// no words: at the playhead), pushing what follows later (`mode` `"overwrite"` writes over it
/// instead).
fn paste(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "transcript.paste";
    let insert = !second_mode_p(p, cmd, "insert", "overwrite")?;
    if s.state.clipboard.is_empty() {
        return Err(EngineError::Other("nothing to paste: cut or copy text first".into()));
    }
    let words = sequence_words(s);
    let at = match index_p(p, "at", cmd)? {
        None => s.playhead(),
        // after the last word of none: where the playhead is
        Some(0) if words.is_empty() => s.playhead(),
        Some(i) => before_word(&words, i, s.sequence_rate()).ok_or_else(|| bad(cmd, "word index out of range"))?,
    };
    let prev_playhead = s.playhead();
    s.set_playhead(at);
    if let Err(e) = crate::commands::paste(s, insert) {
        s.set_playhead(prev_playhead);
        return Err(e);
    }
    Ok(json!({"start": at.0, "end": s.playhead().0}))
}

/// The frame words go to when they are put before word `i` (the word count: after the last
/// word): the frame at or before its start, where the word's own range starts (the nearest frame
/// can be inside the word), or after the last word the first frame at or after its end.
fn before_word(words: &[SeqWord], i: usize, rate: filmcraft_time::FrameRate) -> Option<Tick> {
    match (words.get(i), words.last()) {
        (Some(w), _) => Some(rate.snap(w.start)),
        (None, Some(last)) if i == words.len() => {
            let frame = rate.snap(last.end);
            Some(if frame < last.end { frame + rate.frame_duration() } else { frame })
        }
        _ => None,
    }
}

/// `transcript.move`: the words `from..=to` and their footage go before word `at` (the word
/// count: after the last word), as one undo step. Where they were closes up, what follows `at`
/// moves later, and the moved words are selected where they now are. The clipboard is left as it
/// was: a move is not a Cut.
fn move_words(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "transcript.move";
    let words = sequence_words(s);
    let from = index_p(p, "from", cmd)?.ok_or_else(|| bad(cmd, "`from` (a word index) is required"))?;
    let to = index_p(p, "to", cmd)?.unwrap_or(from);
    let (from, to) = (from.min(to), from.max(to));
    let at = index_p(p, "at", cmd)?.ok_or_else(|| bad(cmd, "`at` (the word to put them before) is required"))?;
    if to >= words.len() || at > words.len() {
        return Err(bad(cmd, format!("word index out of range (the transcript has {} words)", words.len())));
    }
    if (from..=to + 1).contains(&at) {
        return Err(bad(cmd, "the words are already there: `at` is one of them or the word after them"));
    }
    let rate = s.sequence_rate();
    let r = tx::word_range(&words, from, to, rate).ok_or_else(|| bad(cmd, "word index out of range"))?;
    let dest = before_word(&words, at, rate).ok_or_else(|| bad(cmd, "word index out of range"))?;
    // where that is once the moved words' gap has closed (a word shorter than a frame can share
    // the moved words' first or last frame: it goes to their edge)
    let dest = if dest >= r.end() {
        dest - r.duration
    } else if dest > r.start {
        r.start
    } else {
        dest
    };
    // Verify every audio track carrying the moved words is targeted and unlocked so sync-locked
    // extract never destroys untargeted audio behind the user's back.
    if let Some(q) = s.active_sequence() {
        let tg = s.targeting().targeted;
        let needed: BTreeSet<usize> = words[from..=to].iter().map(|w| w.track).collect();
        for ti in needed {
            if let Some(track) = q.audio_tracks.get(ti) {
                if track.locked {
                    return Err(EngineError::Other(format!("audio track {} is locked: unlock it to move text", track.name)));
                }
                if !tg.contains(&track.id) {
                    return Err(EngineError::Other(format!("audio track {} is not targeted: target it to move text", track.name)));
                }
            }
        }
    }
    let n = to - from;
    let (new_from, new_to) = if at > to { (at - n - 1, at - 1) } else { (at, at + n) };
    let kept = (s.state.clipboard.clone(), s.state.clipboard_markers.clone(), s.state.clipboard_transitions.clone(), s.state.caption_clipboard.clone());
    let out = s.edit_group("Move Text", |s| {
        let cut = extract_or_lift(s, &json!({"from": from, "to": to}), true)?;
        if cut["copied"].as_u64() == Some(0) {
            return Err(EngineError::Other("no clips under those words on the targeted tracks".into()));
        }
        s.set_playhead(dest);
        crate::commands::paste(s, true)?;
        let end = s.playhead();
        // Recompute landed word indices from [dest, end) so shared-frame words stay accurate.
        let words = sequence_words(s);
        let in_landed: Vec<usize> = words
            .iter()
            .enumerate()
            .filter(|(_, w)| {
                let mid = Tick(w.start.0 + (w.end.0 - w.start.0) / 2);
                mid >= dest && mid < end
            })
            .map(|(i, _)| i)
            .collect();
        let (sel_from, sel_to) = match (in_landed.first(), in_landed.last()) {
            (Some(&a), Some(&b)) => (a, b),
            _ => (new_from, new_to),
        };
        if sel_to < words.len() {
            select(s, &json!({"from": sel_from, "to": sel_to}))?;
        }
        Ok(json!({"from": sel_from, "to": sel_to, "start": dest.0, "end": end.0}))
    });
    (s.state.clipboard, s.state.clipboard_markers, s.state.clipboard_transitions, s.state.caption_clipboard) = kept;
    out
}

fn rename_speaker(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "transcript.renameSpeaker";
    let raw_name = str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).ok_or_else(|| bad(cmd, "`name` is required"))?;
    let name = filmcraft_project::transcript::sanitize_speaker_name(raw_name);
    if name.is_empty() {
        return Err(bad(cmd, "`name` is required"));
    }
    let item = item_p(p, cmd)?;
    // `speaker`: the current name, or an index (needs `item`)
    let (old_name, index) = match p.get("speaker") {
        Some(Value::String(n)) => (Some(filmcraft_project::transcript::sanitize_speaker_name(n)), None),
        Some(v) if v.is_u64() => (None, v.as_u64().map(|n| n as usize)),
        _ => return Err(bad(cmd, "`speaker` (name, or index with `item`) is required")),
    };
    if index.is_some() && item.is_none() {
        return Err(bad(cmd, "a speaker index needs `item`"));
    }
    let scope =
        if bool_p(p, "all").unwrap_or(false) && item.is_none() { s.project.transcripts.keys().copied().collect() } else { edits::speaker_items(s, p, cmd)? };
    let mut n = 0;
    let mut next = s.project.transcripts.clone();
    for id in scope {
        let Some(t) = next.get_mut(&id) else { continue };
        let tt = Arc::make_mut(t);
        let matches: Vec<usize> = tt
            .speakers
            .iter()
            .enumerate()
            .filter(|&(k, sp)| old_name.as_ref().is_some_and(|o| *o == filmcraft_project::transcript::sanitize_speaker_name(&sp.name)) || index == Some(k))
            .map(|(k, _)| k)
            .collect();
        if matches.is_empty() {
            continue;
        }
        // Merge into an existing speaker of the target name instead of leaving duplicate labels.
        let mut target_idx = tt.speakers.iter().position(|sp| filmcraft_project::transcript::sanitize_speaker_name(&sp.name) == name);
        for k in matches.into_iter().rev() {
            match target_idx {
                Some(dst) if dst != k => {
                    tt.remove_speaker(k as u32, Some(dst as u32));
                    if k < dst {
                        target_idx = Some(dst - 1);
                    }
                    n += 1;
                }
                Some(_) => {
                    tt.speakers[k].name = name.clone();
                    n += 1;
                }
                None => {
                    tt.speakers[k].name = name.clone();
                    target_idx = Some(k);
                    n += 1;
                }
            }
        }
    }
    if n == 0 {
        return Err(EngineError::Other("no such speaker".into()));
    }
    s.edit("Rename Speaker", move |pr, _| {
        pr.transcripts = next;
        Ok(())
    })?;
    Ok(json!({"renamed": n}))
}

/// Remove `ranges` from the timeline: `mode` `"extract"` (the default) closes the gaps, `"lift"`
/// leaves them.
fn remove_ranges(s: &mut Session, cmd: &str, label: &str, p: &Value, ranges: Vec<TimeRange>, removed: usize) -> Result<Value> {
    let lift = second_mode_p(p, cmd, "extract", "lift")?;
    if ranges.is_empty() {
        return Ok(json!({"removed": 0, "ticks": 0}));
    }
    let total = s.edit_sequence(label, |q, ctx, st| {
        if lift {
            Ok(tx::lift_ranges(q, ranges, ctx))
        } else {
            let merged = tx::merge_ranges(ranges);
            let total = tx::ripple_delete_ranges(q, merged.clone(), ctx);
            if st.ripple_sequence_markers {
                for r in merged.iter().rev() {
                    if r.duration > Tick::ZERO {
                        crate::sequence_tools::ripple_markers(&mut q.markers, r.end(), -r.duration);
                    }
                }
            }
            Ok(total)
        }
    })?;
    Ok(json!({"removed": removed, "ticks": total.0, "seconds": total.0 as f64 / TICKS_PER_SECOND as f64}))
}

/// Word indices from the array `k`: `None` when the key is absent or null (every one), an empty
/// array for none. Anything else (one number instead of an array, an entry that is not a word
/// index) is refused: read as absent, it would remove every one instead of those named.
fn indices_p(p: &Value, k: &str, cmd: &str) -> Result<Option<Vec<usize>>> {
    let Some(v) = p.get(k).filter(|v| !v.is_null()) else { return Ok(None) };
    let refused = || bad(cmd, format!("`{k}` is a list of word indices, such as [3]"));
    v.as_array().ok_or_else(refused)?.iter().map(|x| whole(x).ok_or_else(refused)).collect::<Result<Vec<_>>>().map(Some)
}

/// The filler words from `fillers`: the default list when the key is absent or null. Anything
/// else that is not a list of words (one word instead of a list, an entry that is not text) is
/// refused: read as absent, it would remove every default filler instead of those named.
pub(crate) fn fillers_p(p: &Value, cmd: &str) -> Result<Vec<String>> {
    let Some(v) = p.get("fillers").filter(|v| !v.is_null()) else { return Ok(tx::DEFAULT_FILLERS.iter().map(|f| f.to_string()).collect()) };
    let refused = || bad(cmd, "`fillers` is a list of words, such as [\"um\", \"you know\"]");
    v.as_array().ok_or_else(refused)?.iter().map(|x| x.as_str().map(str::to_string).ok_or_else(refused)).collect()
}

pub(crate) fn min_pause_p(p: &Value) -> Tick {
    Tick::from_seconds_f64(f64_p(p, "minSeconds").unwrap_or(1.0).max(0.0))
}

fn remove_pauses(s: &mut Session, p: &Value) -> Result<Value> {
    let words = sequence_words(s);
    let keep = Tick::from_seconds_f64(f64_p(p, "keepSeconds").filter(|x| x.is_finite()).unwrap_or(0.15).max(0.0));
    // `after`: only the pauses that follow these words (one result of a review, or a few)
    let only: Option<HashSet<usize>> = indices_p(p, "after", "transcript.removePauses")?.map(|v| v.into_iter().collect());
    let ranges: Vec<TimeRange> = tx::pause_ranges(&words, min_pause_p(p), keep, s.sequence_rate())
        .into_iter()
        .filter(|(i, _)| only.as_ref().is_none_or(|o| o.contains(i)))
        .map(|(_, r)| r)
        .collect();
    let count = ranges.len();
    remove_ranges(s, "transcript.removePauses", "Remove Pauses", p, ranges, count)
}

fn remove_fillers(s: &mut Session, p: &Value) -> Result<Value> {
    let words = sequence_words(s);
    // `at`: only the filler words that start at these words
    let only: Option<HashSet<usize>> = indices_p(p, "at", "transcript.removeFillers")?.map(|v| v.into_iter().collect());
    let lang = words.first().and_then(|w| s.project.transcripts.get(&w.item)).map_or("en", |t| t.language.as_str());
    let hits: Vec<_> = tx::find_fillers_for_language(&words, &fillers_p(p, "transcript.removeFillers")?, lang)
        .into_iter()
        .filter(|h| only.as_ref().is_none_or(|o| o.contains(&h.start)))
        .collect();
    let ranges = tx::filler_ranges(&words, &hits, s.sequence_rate());
    remove_ranges(s, "transcript.removeFillers", "Remove Filler Words", p, ranges, hits.len())
}

/// Remove every search result (or only those starting at the words `at`) from the timeline.
fn remove_matches(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "transcript.removeMatches";
    let q = str_p(p, "query").filter(|q| !q.trim().is_empty()).ok_or_else(|| bad(cmd, "`query` is required"))?;
    let words = sequence_words(s);
    let only: Option<HashSet<usize>> = indices_p(p, "at", cmd)?.map(|v| v.into_iter().collect());
    let hits: Vec<_> = tx::search_with(&words, q, search_options(p)).into_iter().filter(|h| only.as_ref().is_none_or(|o| o.contains(&h.start))).collect();
    let ranges = tx::filler_ranges(&words, &hits, s.sequence_rate());
    remove_ranges(s, cmd, "Remove Search Results", p, ranges, hits.len())
}

fn create_captions(s: &mut Session, p: &Value) -> Result<Value> {
    let words = sequence_words(s);
    let d = CaptionRules::default();
    let min_dur = f64_p(p, "minSeconds").filter(|x| x.is_finite()).map(|x| Tick::from_seconds_f64(x.max(0.0))).unwrap_or(d.min_duration);
    let max_dur = f64_p(p, "maxSeconds").filter(|x| x.is_finite()).map(|x| Tick::from_seconds_f64(x.max(0.0))).unwrap_or(d.max_duration);
    let rules = CaptionRules {
        max_chars: u64_p(p, "maxChars").map(|n| n as usize).unwrap_or(d.max_chars),
        lines: u64_p(p, "lines").map(|n| n as usize).unwrap_or(d.lines),
        min_duration: min_dur,
        max_duration: max_dur.max(min_dur),
        gap_frames: p.get("gapFrames").and_then(Value::as_i64).unwrap_or(d.gap_frames).clamp(0, 10_000),
        break_pause: d.break_pause,
    };
    // a filler mark is not something anyone reads
    let words: Vec<SeqWord> = words.into_iter().filter(|w| w.text != filmcraft_project::transcript::FILLER_MARK).collect();
    let blocks = tx::caption_blocks(&words, &rules, s.sequence_rate());
    if blocks.is_empty() {
        return Err(bad("transcript.createCaptions", "the transcript has no text to caption (only filler marks)"));
    }
    let format = str_p(p, "format").and_then(CaptionFormat::from_name).unwrap_or_default();
    let name = str_p(p, "name").unwrap_or("Transcript").to_string();
    let n = blocks.len();
    let tid = s.edit_sequence("Create Captions", |q, ctx, st| {
        let tid = TrackId(ctx.alloc());
        let mut t = CaptionTrack::new(tid, name, format);
        t.captions = tx::blocks_to_captions(&blocks, ctx);
        q.caption_tracks.insert(0, t);
        st.caption_selection.clear();
        Ok(tid)
    })?;
    Ok(json!({"track": tid.0, "captions": n}))
}

fn models(_: &mut Session, _: &Value) -> Result<Value> {
    let dir = models_dir();
    Ok(json!({
        "available": filmcraft_speech::available(),
        "default": filmcraft_speech::models::DEFAULT_MODEL,
        "dir": dir.as_ref().map(|d| d.to_string_lossy().to_string()),
        "models": filmcraft_speech::models::catalogue().iter().map(|m| json!({
            "id": m.id, "name": m.name, "multilingual": m.multilingual, "description": m.description,
            "license": m.license, "source": m.source, "size": m.size(),
            "installed": dir.as_ref().is_some_and(|d| filmcraft_speech::models::installed(d, m)),
        })).collect::<Vec<_>>(),
    }))
}

/// Download a catalogue model into `<data dir>/models` (feature `speech-download`). Hosts show
/// the size, source and licence (`transcript.models`) and ask before running this.
fn download_model(_: &mut Session, p: &Value) -> Result<Value> {
    let id = str_p(p, "model").unwrap_or(filmcraft_speech::models::DEFAULT_MODEL);
    let m = filmcraft_speech::models::find(id).ok_or_else(|| speech_err(SpeechError::UnknownModel(id.into())))?;
    let dir = models_dir().ok_or_else(|| EngineError::Other("no data directory for speech models".into()))?;
    #[cfg(feature = "speech-download")]
    {
        filmcraft_speech::models::download(&dir, m, &mut |_, _, _| true).map_err(speech_err)?;
        Ok(json!({"model": m.id, "dir": filmcraft_speech::models::model_dir(&dir, m).to_string_lossy()}))
    }
    #[cfg(not(feature = "speech-download"))]
    {
        let _ = (m, dir);
        Err(EngineError::Other("model downloads are not available in this build (built without the `speech-download` feature)".into()))
    }
}

pub fn commands() -> Vec<CommandSpec> {
    let mut v = base_commands();
    v.extend(edits::commands());
    v.extend(files::commands());
    v.extend(sections::commands());
    v
}

fn base_commands() -> Vec<CommandSpec> {
    vec![
        spec(
            "transcript.generate",
            "Transcribe…",
            &["Sequence", "Transcript"],
            r#"{"items":[id]?,"sequence":bool?,"model":"whisper-base"?,"language":"en|auto"?,"diarize":bool?,"maxSpeakers":n?,"align":bool|"folder"?}"#,
            can_transcribe,
            generate,
            true,
        ),
        spec(
            "transcript.align",
            "Re-time Transcript Words",
            &["Sequence", "Transcript"],
            r#"{"items":[id]?,"item":id?,"sequence":bool?,"align":"folder"?}"#,
            has_transcripts,
            align_cmd,
            true,
        ),
        spec(
            "transcript.set",
            "Import Transcript",
            &[],
            r#"{"item":id,"transcript":{"language":str,"speakers":[{"name":str}],"words":[{"text":str,"start":tick,"end":tick,"speaker":n?}]}}"#,
            always,
            set,
            true,
        ),
        spec("transcript.delete", "Delete Transcript", &["Sequence", "Transcript"], r#"{"items":[id]?}"#, has_transcripts, delete, true),
        spec(
            "transcript.inspect",
            "Inspect Transcript",
            &[],
            r#"{"paragraphGapSeconds":f?,"item":id? (that clip's transcript, media time)}"#,
            always,
            inspect,
            false,
        ),
        spec("transcript.search", "Search Transcript", &[], r#"{"query":str,"wholeWord":bool?,"matchCase":bool?,"item":id?}"#, always, search, false),
        spec("transcript.models", "List Speech Models", &[], "{}", always, models, false),
        spec("transcript.downloadModel", "Download Speech Model", &[], r#"{"model":"whisper-base"?}"#, can_download, download_model, true),
        spec("transcript.select", "Mark Selected Text", &[], r#"{"from":word,"to":word?}"#, has_transcript, select, true),
        spec("transcript.extract", "Extract Selected Text", &[], r#"{"from":word,"to":word?}"#, has_transcript, |s, p| extract_or_lift(s, p, true), true),
        spec("transcript.lift", "Lift Selected Text", &[], r#"{"from":word,"to":word?}"#, has_transcript, |s, p| extract_or_lift(s, p, false), true),
        spec("transcript.copy", "Copy Selected Text", &[], r#"{"from":word,"to":word?}"#, has_transcript, copy, true),
        spec(
            "transcript.move",
            "Move Selected Text",
            &[],
            r#"{"from":word,"to":word?,"at":word (the word count: after the last word)}"#,
            has_transcript,
            move_words,
            true,
        ),
        spec(
            "transcript.paste",
            "Paste Text",
            &[],
            r#"{"at":word? (before this word; the word count: after the last),"mode":"insert|overwrite"?}"#,
            has_seq,
            paste,
            true,
        ),
        spec(
            "transcript.renameSpeaker",
            "Rename Speaker…",
            &[],
            r#"{"speaker":"Speaker 1"|index,"name":str,"item":id?}"#,
            has_transcripts,
            rename_speaker,
            true,
        ),
        spec(
            "transcript.removePauses",
            "Remove Pauses",
            &["Sequence", "Transcript"],
            r#"{"minSeconds":f?,"keepSeconds":f?,"mode":"extract|lift"?,"after":[word]? (only the pauses after these words)}"#,
            has_transcript,
            remove_pauses,
            true,
        ),
        spec(
            "transcript.removeFillers",
            "Remove Filler Words",
            &["Sequence", "Transcript"],
            r#"{"fillers":[str]?,"mode":"extract|lift"?,"at":[word]? (only the filler words starting at these words)}"#,
            has_transcript,
            remove_fillers,
            true,
        ),
        spec(
            "transcript.removeMatches",
            "Remove Search Results",
            &[],
            r#"{"query":str,"wholeWord":bool?,"matchCase":bool?,"mode":"extract|lift"?,"at":[word]? (only the results starting at these words)}"#,
            has_transcript,
            remove_matches,
            true,
        ),
        spec(
            "transcript.createCaptions",
            "Create Captions from Transcript…",
            &["Sequence", "Transcript"],
            r#"{"maxChars":n?,"lines":1|2?,"minSeconds":f?,"maxSeconds":f?,"gapFrames":n?,"format":str?,"name":str?}"#,
            has_transcript,
            create_captions,
            true,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::{MAX_AUDIO_CHUNK_BYTES, audio_chunk_frames, audio_chunk_frames_with_usize_limit};
    use filmcraft_media::MediaSource as _;

    #[test]
    fn audio_chunks_fit_the_buffer_budget_for_wide_sources() {
        for channels in [0, 32, filmcraft_media::MAX_AUDIO_CHANNELS] {
            let frames = audio_chunk_frames(16_000, 16_000, channels).unwrap();
            let bytes_per_frame = u64::from(channels.max(1)) * std::mem::size_of::<f32>() as u64;
            let bytes = u64::try_from(frames).unwrap().saturating_mul(bytes_per_frame);
            assert!(frames > 0, "channels={channels}");
            assert!(bytes <= MAX_AUDIO_CHUNK_BYTES, "channels={channels}, bytes={bytes}");
        }
        assert!(audio_chunk_frames(16_000, 16_000, u32::MAX).is_none(), "unrepresentable channel counts are refused safely");
    }

    #[test]
    fn high_sample_rate_audio_chunks_fit_the_source_buffer_budget() {
        for (source_rate, channels) in [(384_000, 32), (384_000, filmcraft_media::MAX_AUDIO_CHANNELS), (0, 2), (384_001, 2)] {
            let output_frames = audio_chunk_frames(16_000, source_rate, channels).unwrap() as usize;
            let effective_source_rate =
                if source_rate == 0 || source_rate > filmcraft_media::MAX_AUDIO_SAMPLE_RATE { filmcraft_media::MAX_AUDIO_SAMPLE_RATE } else { source_rate };
            let source_frames = filmcraft_media::resample_source_frames(output_frames, effective_source_rate, 16_000).unwrap() + 2;
            let source_bytes = source_frames * channels.max(1) as usize * std::mem::size_of::<f32>();
            assert!(source_bytes <= MAX_AUDIO_CHUNK_BYTES as usize, "rate={source_rate}, channels={channels}, source window uses {source_bytes} bytes");
        }
    }

    #[test]
    fn audio_chunks_keep_resampling_arithmetic_within_32_bit_usize() {
        let frames = audio_chunk_frames_with_usize_limit(16_000, 48_000, 2, u64::from(u32::MAX)).unwrap() as u64;
        let resample_product = frames * 48_000 + 15_999;
        assert!(resample_product <= u64::from(u32::MAX), "frames={frames}, checked arithmetic={resample_product}");
    }

    struct MismatchedAudioSource {
        original: filmcraft_media::MediaInfo,
        proxy: filmcraft_media::MediaInfo,
    }

    impl filmcraft_media::MediaSource for MismatchedAudioSource {
        fn info(&self) -> &filmcraft_media::MediaInfo {
            &self.original
        }

        fn video_frame(&self, _req: filmcraft_media::FrameRequest) -> filmcraft_media::Result<std::sync::Arc<filmcraft_frame::VideoFrame>> {
            Err(filmcraft_media::MediaError::NoStream("video"))
        }

        fn audio(&self, _start: i64, frames: usize, sample_rate: u32) -> filmcraft_media::Result<filmcraft_frame::AudioBuffer> {
            let actual = self.proxy.audio().ok_or(filmcraft_media::MediaError::NoStream("audio"))?;
            let source_frames = filmcraft_media::resample_source_frames(frames, actual.sample_rate, sample_rate)?.saturating_add(2);
            filmcraft_media::validate_audio_buffer_shape(actual.channels as usize, source_frames)?;
            filmcraft_media::validate_audio_buffer_shape(actual.channels as usize, frames)?;
            Ok(filmcraft_frame::AudioBuffer::silence(sample_rate, actual.channels as usize, frames))
        }

        fn audio_info(&self) -> Option<&filmcraft_media::AudioStreamInfo> {
            self.proxy.audio()
        }
    }

    fn audio_info(sample_rate: u32, channels: u32) -> filmcraft_media::MediaInfo {
        filmcraft_media::MediaInfo {
            name: "test".into(),
            kind: filmcraft_media::MediaKind::AudioOnly,
            duration: filmcraft_time::Tick::ZERO,
            video: None,
            audio_streams: vec![filmcraft_media::AudioStreamInfo { sample_rate, channels, codec: "pcm".into(), bits_per_sample: Some(32) }],
            container: "test".into(),
            start_timecode: None,
            file_size: None,
        }
    }

    #[test]
    fn chunk_sizing_uses_the_active_proxy_audio_dimensions() {
        let source = MismatchedAudioSource { original: audio_info(48_000, 2), proxy: audio_info(192_000, 8) };
        let audio = source.audio_info().unwrap();
        let frames = audio_chunk_frames(16_000, audio.sample_rate, audio.channels).unwrap() as usize;
        let decoded = source.audio(0, frames, 16_000).unwrap();
        assert_eq!(decoded.channels.len(), 8);
        assert_eq!(decoded.channels[0].len(), frames);
    }
}

#[cfg(test)]
#[path = "transcript/tests.rs"]
mod edit_tests;
