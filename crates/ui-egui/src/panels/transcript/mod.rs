//! The Text panel's Transcript tab.
//!
//! It shows one of two transcripts, chosen at the bottom left: the **sequence** transcript (the
//! words heard in the active sequence, in sequence time) or the **source** transcript (every word
//! of the clip in the Source monitor, in media time). Either reads as paragraphs: the speaker at
//! the left (a menu: give the paragraph to another speaker, rename, add or remove one), the
//! paragraph's timecodes, then its words, with pauses shown as `[···]`, filler words dimmed and
//! markers drawn in their colour before the word they sit on.
//!
//! - Click a word, Shift+click or drag to select: the selection marks In and Out (in the sequence,
//!   or in the Source monitor for the source view).
//! - Sequence view: Lift / Extract cut the selection out of the timeline, and Cut, Copy and Paste
//!   move it: the words' clips go to the clipboard and Paste inserts them before the word chosen.
//!   Source view: Insert / Overwrite put the selection into it.
//! - Double-click a paragraph (or the pen) to correct its text; Return applies, Escape cancels.
//! - The filter next to the search steps through search results, filler words, pauses or one
//!   speaker's paragraphs; results can be deleted one at a time or all at once, by extract or lift,
//!   and search results replaced.
//! - Moving: in the sequence view a grip beside the selected words drags them; a blue line shows
//!   the gap between words they will go to, and dropping moves them and their footage there.
//! - Sections: a marker with a duration tints the words it spans and writes its name where they
//!   begin, with a closing mark after the last one. Add Marker (M, or the word's menu) with words
//!   selected marks them as a section; clicking the name (or Option+click on a tinted word)
//!   selects the section's words, and the Sections filter steps from one section to the next.
//!
//! Every action is an engine command (`transcript.*`); every widget registers an automation id
//! (`text.transcript.*`).

use std::sync::Arc;

use egui::{Color32, Rect, pos2, vec2};
use filmcraft_edit::transcript::{Pause, SearchOptions};
use filmcraft_engine::transcript::sections::{self, Section};
use filmcraft_project::{ItemId, Marker};
use filmcraft_time::Tick;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::marker_properties::Owner;
use super::transcript_cache::{Content, Hits, View};
use crate::FilmcraftApp;
use crate::dock::PanelKind;
use crate::native_dialogs::FileDialog;
use crate::theme::Tokens;

mod bar;
mod list;

/// What the results bar steps through.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Filter {
    #[default]
    Text,
    Fillers,
    Pauses,
    Speakers,
    Sections,
}

impl Filter {
    const ALL: [Filter; 5] = [Filter::Text, Filter::Fillers, Filter::Pauses, Filter::Speakers, Filter::Sections];
    fn id(self) -> &'static str {
        match self {
            Filter::Text => "text",
            Filter::Fillers => "fillers",
            Filter::Pauses => "pauses",
            Filter::Speakers => "speakers",
            Filter::Sections => "sections",
        }
    }
    fn label(self) -> &'static str {
        match self {
            Filter::Text => tl!("Text"),
            Filter::Fillers => tl!("Filler words"),
            Filter::Pauses => tl!("Pauses"),
            Filter::Speakers => tl!("Speakers"),
            Filter::Sections => tl!("Sections"),
        }
    }
}

/// A paragraph being corrected: its words and the text typed so far.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Editing {
    pub from: usize,
    pub to: usize,
    pub text: String,
    /// What the words read when the correction began. Words that no longer read so were changed
    /// from somewhere else (an undo, a command), and the correction is dropped.
    pub original: String,
    /// The text field has yet to take the keyboard.
    pub focus: bool,
    /// The characters to select once the field has the keyboard: the words the correction was
    /// opened on, so typing replaces them.
    pub select: Option<(usize, usize)>,
}

/// The Transcript tab's own state (kept with the workspace, except what is being typed).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TranscriptUi {
    /// Show the Source monitor clip's transcript, not the sequence's.
    pub source: bool,
    /// Switch between the two with the monitor in use.
    pub follow_monitor: bool,
    pub filter: Filter,
    /// The speaker the Speakers filter lists.
    pub speaker: Option<String>,
    pub replace_open: bool,
    pub whole_word: bool,
    pub match_case: bool,
    pub show_pauses: bool,
    pub show_fillers: bool,
    pub show_low_confidence: bool,
    /// Draw the sequence's markers (the clip's, in the source view) at the words they sit on.
    pub show_markers: bool,
    pub auto_scroll: bool,
    /// The shortest silence shown and listed as a pause, in seconds.
    pub min_pause: f32,
    /// Deleting a result lifts it (leaves the gap) instead of extracting it.
    pub lift: bool,
    pub text_size: f32,
    /// Transcribe…: the language (empty: the setting) and whether speakers are told apart.
    pub language: String,
    pub separate_speakers: bool,
    #[serde(skip)]
    pub result: usize,
    #[serde(skip)]
    pub replace_with: String,
    #[serde(skip)]
    pub editing: Option<Editing>,
    #[serde(skip)]
    pub name_draft: String,
    /// A word to bring into view on the next frame.
    #[serde(skip)]
    pub scroll_to: Option<usize>,
    /// Bring the current result into view once the results are listed again: after choosing a
    /// filter, typing a search or deleting a result.
    #[serde(skip)]
    pub reveal: bool,
    #[serde(skip)]
    drag_anchor: Option<usize>,
    /// The selected words being dragged by their grip, to be moved where they are dropped.
    #[serde(skip)]
    moving: Option<(usize, usize)>,
    #[serde(skip)]
    last_current: Option<usize>,
    #[serde(skip)]
    shown: Option<(u64, bool, Option<u64>)>,
    #[serde(skip)]
    speaker_menu_pi: Option<usize>,
    #[serde(skip)]
    sizes: Sizes,
}

/// What a paragraph's drawn size depends on.
#[derive(Clone, Default)]
struct SizesFor {
    content: Arc<Content>,
    /// The pauses marked in the text (`None`: no marks).
    pauses: Option<Arc<Vec<Pause>>>,
    /// The words the markers are drawn before, and the word a section's closing mark follows.
    marks: Vec<(usize, Option<usize>)>,
    /// The list's width, the text size, pixels per point, and whether the speaker has a column.
    metrics: [f32; 3],
    wide: bool,
}

impl SizesFor {
    fn same(&self, o: &SizesFor) -> bool {
        Arc::ptr_eq(&self.content, &o.content)
            && self.pauses.as_ref().map(Arc::as_ptr) == o.pauses.as_ref().map(Arc::as_ptr)
            && self.marks == o.marks
            && self.metrics == o.metrics
            && self.wide == o.wide
    }
}

/// Each paragraph's size as last drawn. A paragraph out of view takes this much room and is not
/// laid out, so a long transcript costs what is on screen. Holding the content keeps its
/// allocation from being reused by another transcript while the sizes are kept.
#[derive(Clone, Default)]
struct Sizes {
    of: SizesFor,
    drawn: Vec<Option<egui::Vec2>>,
}

impl Sizes {
    /// An estimate of a paragraph's height from its word count, for one not measured yet: the
    /// measured paragraphs' height per word, at least a heading and a line of text.
    fn per_word(&self, paragraphs: &[std::ops::Range<usize>], text_size: f32) -> impl Fn(usize) -> f32 + use<> {
        let (h, n) = self.drawn.iter().zip(paragraphs).filter_map(|(s, p)| s.map(|s| (s.y, p.len()))).fold((0.0, 0), |(h, n), (y, k)| (h + y, n + k));
        let each = if n > 0 { h / n as f32 } else { text_size * 0.25 };
        let least = 18.0 + text_size * 1.4;
        move |words| (each * words as f32).max(least)
    }

    /// Forget the sizes when they were measured for another transcript or layout.
    fn keep_for(&mut self, of: SizesFor) {
        if !self.of.same(&of) || self.drawn.len() != of.content.paragraphs.len() {
            self.drawn = vec![None; of.content.paragraphs.len()];
            self.of = of;
        }
    }
}

impl std::fmt::Debug for Sizes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sizes").field("paragraphs", &self.drawn.len()).finish()
    }
}

// Measurements, not state: two tabs set the same way are equal whatever they have drawn.
impl PartialEq for Sizes {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Default for TranscriptUi {
    fn default() -> Self {
        Self {
            source: false,
            follow_monitor: false,
            filter: Filter::Text,
            speaker: None,
            replace_open: false,
            whole_word: false,
            match_case: false,
            show_pauses: true,
            show_fillers: true,
            show_low_confidence: false,
            show_markers: true,
            auto_scroll: true,
            min_pause: 1.0,
            lift: false,
            text_size: 13.0,
            language: String::new(),
            separate_speakers: true,
            result: 0,
            replace_with: String::new(),
            editing: None,
            name_draft: String::new(),
            scroll_to: None,
            reveal: false,
            drag_anchor: None,
            moving: None,
            last_current: None,
            shown: None,
            speaker_menu_pi: None,
            sizes: Sizes::default(),
        }
    }
}

impl TranscriptUi {
    /// How many of the shown transcript's paragraphs have been laid out and measured.
    pub fn measured_paragraphs(&self) -> usize {
        self.sizes.drawn.iter().filter(|s| s.is_some()).count()
    }
}

/// A recogniser confidence under this is a word worth a second look.
const LOW_CONFIDENCE: f32 = 0.6;

/// The colour behind a result the filter lists, and behind the current one. Both come from the
/// theme, so they follow it.
fn hit_fill(t: &Tokens, current: bool) -> Color32 {
    if current { t.accent.gamma_multiply(0.4) } else { t.hover }
}

/// Relative luminance (WCAG 2) of an opaque colour.
fn luminance(c: Color32) -> f32 {
    let f = |v: u8| {
        let v = f32::from(v) / 255.0;
        if v <= 0.03928 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    0.2126 * f(c.r()) + 0.7152 * f(c.g()) + 0.0722 * f(c.b())
}

/// The contrast ratio of two opaque colours (WCAG 2: 1 to 21).
fn contrast(a: Color32, b: Color32) -> f32 {
    let (a, b) = (luminance(a), luminance(b));
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

/// A fill as it is seen: over the background it is painted on.
fn over(fill: Color32, back: Color32) -> Color32 {
    let keep = 1.0 - f32::from(fill.a()) / 255.0;
    let mix = |f: u8, b: u8| (f32::from(f) + f32::from(b) * keep).round().clamp(0.0, 255.0) as u8;
    Color32::from_rgb(mix(fill.r(), back.r()), mix(fill.g(), back.g()), mix(fill.b(), back.b()))
}

/// The colour for the quiet labels (timecodes, pause marks) on `back`: the faintest of the
/// theme's text colours that still reads at 4.5 to 1 there (WCAG 1.4.3).
fn quiet_text(t: &Tokens, back: Color32) -> Color32 {
    [t.text_faint, t.text_dim].into_iter().find(|&c| contrast(c, back) >= 4.5).unwrap_or(t.text)
}

/// The tint behind a section's words: the marker's colour laid over the list's background, as
/// strong as it can be while the words on it, all in the text colour, read at 4.5 to 1 (WCAG
/// 1.4.3). Opaque, so it looks the same wherever it is drawn.
fn section_fill(t: &Tokens, color: Color32) -> Color32 {
    let mix = |alpha: f32| {
        let m = |c: u8, b: u8| (f32::from(c) * alpha + f32::from(b) * (1.0 - alpha)).round() as u8;
        Color32::from_rgb(m(color.r(), t.app_bg.r()), m(color.g(), t.app_bg.g()), m(color.b(), t.app_bg.b()))
    };
    let mut alpha = 0.45;
    loop {
        let fill = mix(alpha);
        if alpha <= 0.1 || contrast(t.text, fill) >= 4.5 {
            return fill;
        }
        alpha -= 0.025;
    }
}

/// The media item whose transcript the source view shows: the Source monitor's clip.
pub(crate) fn source_media(app: &FilmcraftApp) -> Option<ItemId> {
    let item = app.session.state.source_item?;
    app.session.project.resolve_media(item).map(|(root, _, _)| root)
}

/// The view the tab shows now (`None`: the source view with no clip in the Source monitor).
pub(crate) fn view(app: &FilmcraftApp) -> Option<View> {
    if app.ui.transcript.source { source_media(app).map(View::Source) } else { Some(View::Sequence) }
}

/// The command that marks the words `a..=b` of the shown transcript.
pub(crate) fn select_command(view: View, a: usize, b: usize) -> (String, Value) {
    match view {
        View::Sequence => ("transcript.select".into(), json!({"from": a.min(b), "to": a.max(b)})),
        View::Source(item) => ("transcript.selectSource".into(), json!({"item": item.0, "from": a.min(b), "to": a.max(b)})),
    }
}

/// A file chooser to open once the frame is drawn.
enum Later {
    Export(&'static str, Option<ItemId>),
    Import(ItemId),
    Merge(ItemId),
    /// Mark these words as an unnamed section, then open Edit Marker on it to name it.
    NameSection(Value),
}

pub(crate) fn show(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let mut st = std::mem::take(&mut app.ui.transcript);
    if st.follow_monitor {
        match app.ui.focused {
            PanelKind::Source => st.source = true,
            PanelKind::Program | PanelKind::Timeline => st.source = false,
            _ => {}
        }
    }
    let mut out = Asked::default();
    let bottom_y = (rect.max.y - 28.0).max(rect.min.y);
    let bottom = Rect::from_min_max(pos2(rect.min.x, bottom_y), rect.max);
    let body_rect = Rect::from_min_max(rect.min, pos2(rect.max.x, bottom.min.y));
    body(app, ui, body_rect, &mut st, &mut out);
    bar::bottom_bar(app, ui, bottom, &mut st, &mut out);
    app.ui.transcript = st;
    run(app, ui, out.actions, out.post_sel);
    for l in out.later {
        match l {
            Later::NameSection(p) => name_new_section(app, ui.ctx(), p),
            l => choose_file(app, l),
        }
    }
}

/// Mark a section with no name and open Edit Marker on it, its name field ready to type in.
fn name_new_section(app: &mut FilmcraftApp, ctx: &egui::Context, p: Value) {
    let item = p.get("item").and_then(Value::as_u64).map(ItemId);
    match crate::menus::invoke(app, ctx, "transcript.markSection", p) {
        Ok(v) => {
            let id = v["marker"].as_u64();
            let owner = match item {
                Some(i) => Some(Owner::Source(i.0)),
                None => app.session.state.active_sequence.map(|q| Owner::Sequence(q.0)),
            };
            if let (Some(m), Some(owner)) = (markers_of(app, item).into_iter().find(|m| Some(m.id.0) == id), owner) {
                super::marker_properties::open_owned(app, &m, owner);
            }
        }
        Err(e) => app.ui.status = e,
    }
}

/// The selected words, unless the tab last showed them in another project, sequence, or view:
/// another project or clip may reuse the same ids, and the word numbers mean other words there.
/// The tab forgets them when it is next drawn; a shortcut or a menu command that comes first sees
/// nothing selected.
pub(crate) fn selection(app: &FilmcraftApp) -> Option<(usize, usize)> {
    let target = if app.ui.transcript.source { source_media(app).map(|i| i.0) } else { app.session.state.active_sequence.map(|i| i.0) };
    let current = (app.session.document_epoch, app.ui.transcript.source, target);
    let stale = app.ui.transcript.shown.is_some_and(|shown| shown != current);
    app.ui.transcript_sel.filter(|_| !stale)
}

/// Add Marker (M, a monitor's button, the Markers menu) while the Transcript tab has the keyboard
/// and two or more of its words are selected: the words become a section, named from what they
/// say. With one word selected, a text field in use, or from `engine.execute`, it is an ordinary
/// marker at the playhead.
pub(crate) fn section_from_selection(app: &FilmcraftApp, ctx: &egui::Context, id: &str, params: &Value) -> Option<(String, Value)> {
    if id != "markers.add"
        || app.engine_call
        || app.ui.focused != PanelKind::Text
        || app.ui.text_tab != "Transcript"
        || ctx.text_edit_focused()
        || !params.as_object().is_none_or(|m| m.is_empty())
    {
        return None;
    }
    let (a, b) = selection(app).filter(|(a, b)| a != b)?;
    let mut p = json!({"from": a.min(b), "to": a.max(b)});
    if app.ui.transcript.source {
        p["item"] = json!(source_media(app)?.0);
    }
    Some(("transcript.markSection".into(), p))
}

/// Keep-silence duration for `transcript.removePauses`: 0.15 s normally, scaled down for short
/// minimum pause thresholds (< 0.4 s) so removing short pauses still trims silence.
fn pause_keep_seconds(min_pause: f32) -> f64 {
    let min = f64::from(min_pause.max(0.05));
    if min < 0.4 { (min * 0.25).min(0.15) } else { 0.15 }
}

/// The actions of one gesture, in order: one that fails stops the rest (an Insert after the marks
/// for it failed would insert what was marked before) and its error goes on the status line.
/// `post_sel` is applied only when every action succeeds, preventing optimistic selection loss on
/// failure.
fn run(app: &mut FilmcraftApp, ui: &egui::Ui, actions: Vec<(String, Value)>, post_sel: Option<Option<(usize, usize)>>) {
    let ctx = ui.ctx().clone();
    let mut moved_sel: Option<(usize, usize)> = None;
    for (cmd, p) in actions {
        match crate::menus::invoke(app, &ctx, &cmd, p) {
            Ok(v) => {
                if cmd == "transcript.move"
                    && let (Some(a), Some(b)) = (v.get("from").and_then(Value::as_u64), v.get("to").and_then(Value::as_u64))
                {
                    moved_sel = Some((a as usize, b as usize));
                }
                report_action_status(app, &cmd, &v);
            }
            Err(e) => {
                app.ui.status = e;
                return;
            }
        }
    }
    if let Some(sel) = moved_sel {
        app.ui.transcript_sel = Some(sel);
    } else if let Some(sel) = post_sel {
        app.ui.transcript_sel = sel;
    }
}

/// Put a concise summary on the status line after bulk transcript actions.
fn report_action_status(app: &mut FilmcraftApp, cmd: &str, v: &Value) {
    let secs = v.get("seconds").and_then(Value::as_f64).filter(|s| s.is_finite() && *s > 0.0);
    match cmd {
        "transcript.removePauses" => {
            let n = v["removed"].as_u64().unwrap_or(0);
            app.ui.status = match secs {
                Some(s) => tlf!("Removed {n} pauses ({s} s)", n = n, s = format!("{s:.1}")),
                None => tlf!("Removed {n} pauses", n = n),
            };
        }
        "transcript.removeFillers" => {
            let n = v["removed"].as_u64().unwrap_or(0);
            app.ui.status = match secs {
                Some(s) => tlf!("Removed {n} filler words ({s} s)", n = n, s = format!("{s:.1}")),
                None => tlf!("Removed {n} filler words", n = n),
            };
        }
        "transcript.removeMatches" => {
            let n = v["removed"].as_u64().unwrap_or(0);
            app.ui.status = match secs {
                Some(s) => tlf!("Removed {n} matches ({s} s)", n = n, s = format!("{s:.1}")),
                None => tlf!("Removed {n} matches", n = n),
            };
        }
        "transcript.replace" => {
            let n = v["replaced"].as_u64().unwrap_or(0);
            let skipped = v["skipped"].as_u64().unwrap_or(0);
            app.ui.status =
                if skipped > 0 { tlf!("Replaced {n} matches ({skipped} skipped)", n = n, skipped = skipped) } else { tlf!("Replaced {n} matches", n = n) };
        }
        "transcript.createCaptions" => {
            let n = v["captions"].as_u64().unwrap_or(0);
            app.ui.status = tlf!("Created {n} captions", n = n);
        }
        "transcript.align" => {
            let placed: u64 = v["items"].as_array().map_or(0, |a| a.iter().filter_map(|i| i["placed"].as_u64()).sum());
            app.ui.status = tlf!("Aligned {placed} words", placed = placed);
        }
        "transcript.generate" => {
            let failed = v["failedPieces"].as_u64().unwrap_or(0);
            if failed > 0 {
                app.ui.status = tlf!("Transcription completed with {failed} failed pieces", failed = failed);
            }
        }
        _ => {}
    }
}

fn choose_file(app: &mut FilmcraftApp, l: Later) {
    let report = |app: &mut FilmcraftApp, r: Result<Value, filmcraft_engine::EngineError>, done: String| {
        app.ui.status = match r {
            Ok(_) => done,
            Err(e) => e.to_string(),
        }
    };
    // ids are only unique within a project: one opened while a dialog was open may reuse them
    let document = app.session.document_epoch;
    match l {
        Later::Export(ext, item) => {
            // named after the clip, or the sequence
            let name = match item.or(app.session.state.active_sequence).and_then(|i| app.session.project.item(i)) {
                Some(i) => i.name.clone(),
                None => tl!("Transcript").to_string(),
            };
            // the sequence's transcript is of the sequence it was asked for: not of another one
            // made active while the dialog was open
            let sequence = app.session.state.active_sequence;
            app.pick_ui(FileDialog::save_as(tl!("Transcript"), &[ext], &format!("{name}.{ext}")), move |app, paths| {
                let Some(path) = paths.into_iter().next() else { return };
                if app.session.document_epoch != document {
                    app.ui.status = tl!("Not exported: another project is open now. Export its transcript again.").into();
                    return;
                }
                if item.is_none() && app.session.state.active_sequence != sequence {
                    app.ui.status = tl!("Not exported: another sequence is active now. Export its transcript again.").into();
                    return;
                }
                let mut p = json!({"path": path, "format": ext});
                if let Some(i) = item {
                    p["item"] = json!(i.0);
                }
                let r = app.session.execute("transcript.exportFile", p);
                report(app, r, tl!("Transcript exported").to_string());
            });
        }
        Later::Import(item) => {
            app.pick_ui(FileDialog::open_file(tl!("Transcript"), &["json"]), move |app, paths| {
                let Some(path) = paths.into_iter().next() else { return };
                if app.session.document_epoch != document {
                    app.ui.status = tl!("Not imported: another project is open now. Import the transcript again.").into();
                    return;
                }
                let r = app.session.execute("transcript.import", json!({"item": item.0, "path": path}));
                report(app, r, tl!("Transcript imported").to_string());
            });
        }
        Later::Merge(item) => {
            app.pick_ui(FileDialog::open_file(tl!("Corrected transcript text"), &["txt"]), move |app, paths| {
                let Some(path) = paths.into_iter().next() else { return };
                if app.session.document_epoch != document {
                    app.ui.status = tl!("Not merged: another project is open now. Merge the corrected text again.").into();
                    return;
                }
                let r = app.session.execute("transcript.mergeText", json!({"item": item.0, "path": path}));
                let done = match &r {
                    Ok(v) => tlf!("Merged the corrected text: {n} words changed", n = v["changed"].as_u64().unwrap_or(0)),
                    Err(_) => String::new(),
                };
                report(app, r, done);
            });
        }
        Later::NameSection(_) => {}
    }
}

/// The transcript on show this frame, and what is selected and found in it.
struct Shown {
    /// The clip, in the source view.
    item: Option<ItemId>,
    view: View,
    content: Arc<Content>,
    hits: Arc<Hits>,
    pauses: Arc<Vec<Pause>>,
    query: String,
    /// The selection as it was made (anchor first).
    sel: Option<(usize, usize)>,
    /// What the filter lists, as word ranges (a pause: the word it follows).
    results: Vec<(usize, usize)>,
    current: Option<(usize, usize)>,
    /// How a delete removes: `extract` or `lift`.
    mode: &'static str,
    /// The transcript one file command works on: the clip's, or the only clip of the sequence.
    one_item: Option<ItemId>,
    /// The speakers a paragraph can be given to.
    menu_speakers: Vec<String>,
    /// The markers of the sequence (or clip, in the source view), fetched once per frame.
    markers: Vec<Marker>,
    /// The sections: the markers with a duration over the words, in the order they start.
    sections: Vec<Section>,
}

impl Shown {
    fn with_item(&self, mut v: Value) -> Value {
        if let Some(i) = self.item {
            v["item"] = json!(i.0);
        }
        v
    }
    /// The words `from..=to` as one text, or `None` when there are no such words.
    fn text_of(&self, from: usize, to: usize) -> Option<String> {
        self.content.words.get(from..=to).map(|words| words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" "))
    }
    /// Whether the correction `e` is still over the paragraph it was opened on, reading what it
    /// read then.
    fn still_reads(&self, e: &Editing) -> bool {
        self.content.paragraphs.get(self.para_of(e.from)).is_some_and(|p| p.start == e.from && p.end == e.to + 1)
            && self.text_of(e.from, e.to).is_some_and(|text| text == e.original)
    }
    fn para_of(&self, i: usize) -> usize {
        let paras = &self.content.paragraphs;
        paras.partition_point(|p| p.end <= i).min(paras.len().saturating_sub(1))
    }
    /// The selection, first word first.
    fn span(&self) -> Option<(usize, usize)> {
        self.sel.map(|(a, b)| (a.min(b), a.max(b)))
    }
    fn selected(&self, i: usize) -> bool {
        self.span().is_some_and(|(a, b)| i >= a && i <= b)
    }
    /// The command that moves the shown transcript's playhead.
    fn go(&self, time: Tick) -> (String, Value) {
        let cmd = if self.item.is_some() { "source.setPlayhead" } else { "playhead.set" };
        (cmd.into(), json!({"time": time.0}))
    }
}

/// What the frame's widgets asked for; applied once the list is drawn.
#[derive(Default)]
struct Asked {
    actions: Vec<(String, Value)>,
    later: Vec<Later>,
    start_edit: Option<usize>,
    clicked_pause: Option<usize>,
    new_sel: Option<(usize, usize)>,
    /// Selection to apply only after every action in `actions` succeeds (`Some(None)` clears).
    post_sel: Option<Option<(usize, usize)>>,
    commit_sel: bool,
    commit_edit: Option<Editing>,
    cancel_edit: bool,
    /// The words drawn this frame and where (in the list's scrolled space).
    drawn: Vec<(usize, Rect)>,
    /// The last word drawn on a section's tint: its index, the section, its rectangle and where
    /// the next widget goes after it (another widget drawn since breaks the band).
    band: Option<(usize, usize, Rect, egui::Pos2)>,
}

/// What the tab reads this frame, or `None` when the transcript has no words.
fn shown(app: &mut FilmcraftApp, st: &mut TranscriptUi, item: Option<ItemId>) -> Option<Shown> {
    let view = item.map_or(View::Sequence, View::Source);
    let content = app.transcript_cache.view_content(&app.session, view);
    let words = &content.words;
    if words.is_empty() {
        return None;
    }
    let n = words.len();
    let one_item = item.or(content.one_item);
    let query = app.ui.transcript_search.clone();
    let hits = app.transcript_cache.hits(&query, SearchOptions { whole_word: st.whole_word, match_case: st.match_case });
    let pauses = app.transcript_cache.pauses(Tick::from_seconds_f64(f64::from(st.min_pause.clamp(0.05, 30.0))));
    if st.filter == Filter::Speakers && st.speaker.as_ref().is_none_or(|s| !content.speakers.contains(s)) {
        st.speaker = content.speakers.first().cloned();
    }
    let markers = markers_of(app, item);
    let sections = sections::sections(words, &markers);
    let results: Vec<(usize, usize)> = match st.filter {
        Filter::Text => hits.ranges.iter().map(|r| (r.start, r.end - 1)).collect(),
        Filter::Fillers => content.fillers.iter().map(|r| (r.start, r.end - 1)).collect(),
        Filter::Pauses => pauses.iter().map(|p| (p.after, p.after)).collect(),
        Filter::Speakers => content.paragraphs.iter().filter(|p| words[p.start].speaker == st.speaker).map(|p| (p.start, p.end - 1)).collect(),
        Filter::Sections => sections.iter().map(|x| (x.from, x.to)).collect(),
    };
    st.result = st.result.min(results.len().saturating_sub(1));
    if std::mem::take(&mut st.reveal)
        && let Some(&(i, _)) = results.get(st.result)
    {
        st.scroll_to = Some(i);
    }
    let menu_speakers: Vec<String> = match item.and_then(|i| app.session.project.transcripts.get(&i)) {
        Some(tr) => {
            let mut seen = std::collections::HashSet::new();
            tr.speakers.iter().filter(|k| seen.insert(k.name.as_str())).map(|k| k.name.clone()).collect()
        }
        None => content.speakers.clone(),
    };
    Some(Shown {
        item,
        view,
        hits,
        pauses,
        query,
        sel: app.ui.transcript_sel.filter(|(a, b)| *a < n && *b < n),
        current: results.get(st.result).copied(),
        results,
        mode: if st.lift { "lift" } else { "extract" },
        one_item,
        menu_speakers,
        markers,
        sections,
        content,
    })
}

fn clear_interaction(app: &mut FilmcraftApp, st: &mut TranscriptUi) {
    app.ui.transcript_sel = None;
    st.editing = None;
    st.drag_anchor = None;
    st.moving = None;
}

fn body(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect, st: &mut TranscriptUi, out: &mut Asked) {
    let t = app.tokens;
    let item = if st.source { source_media(app) } else { None };
    if !st.source && app.session.active_sequence().is_none() {
        clear_interaction(app, st);
        crate::dock::placeholder(ui, rect, &t, tl!("Open a sequence to see its transcript"));
        return;
    }
    if st.source && item.is_none() {
        clear_interaction(app, st);
        crate::dock::placeholder(ui, rect, &t, tl!("Open a clip in the Source monitor to see its transcript"));
        return;
    }
    // another transcript is on show: what was selected or typed belonged to the last one. Another
    // project may reuse the same ids, so it counts too
    let showing = (app.session.document_epoch, st.source, item.map(|i| i.0).or(app.session.state.active_sequence.map(|i| i.0)));
    if st.shown != Some(showing) {
        if st.shown.is_some() {
            app.ui.transcript_sel = None;
        }
        st.editing = None;
        st.result = 0;
        st.drag_anchor = None;
        st.moving = None;
        st.shown = Some(showing);
    }
    let Some(cx) = shown(app, st, item) else {
        clear_interaction(app, st);
        bar::empty_state(app, ui, rect, item, out);
        return;
    };
    // the words under the text field were changed from somewhere else: what was typed belonged
    // to the words as they were
    if st.editing.as_ref().is_some_and(|e| !cx.still_reads(e)) {
        st.editing = None;
    }
    let bar = Rect::from_min_size(rect.min + vec2(10.0, 2.0), vec2((rect.width() - 20.0).max(0.0), 26.0));
    let mut top = bar::toolbar(app, ui, bar, st, &cx, out);
    bar::export_menu(app, ui, bar, &cx, out);
    bar::options_menu(app, ui, bar, st, &cx, out);
    if st.filter != Filter::Text || !cx.query.trim().is_empty() {
        top = bar::results_bar(app, ui, Rect::from_min_size(pos2(bar.min.x, top), vec2(bar.width(), 24.0)), st, &cx, out);
    }
    let list = Rect::from_min_max(pos2(rect.min.x + 6.0, top + 2.0), pos2(rect.max.x - 6.0, (rect.max.y - 2.0).max(top + 2.0)));
    list::paragraphs(app, ui, list, st, &cx, out);
    finish(app, ui, st, &cx, out);
}

/// The markers of the sequence, or of the clip (`item`) in the source view.
fn markers_of(app: &FilmcraftApp, item: Option<ItemId>) -> Vec<Marker> {
    match item {
        Some(i) => filmcraft_engine::clip_ops::source_view(&app.session, i).map(|v| v.markers).unwrap_or_default(),
        None => app.session.active_sequence().map(|q| q.markers.clone()).unwrap_or_default(),
    }
}

/// Apply what the frame's widgets asked for.
fn finish(app: &mut FilmcraftApp, ui: &egui::Ui, st: &mut TranscriptUi, cx: &Shown, out: &mut Asked) {
    let words = &cx.content.words;
    if let Some(i) = out.clicked_pause {
        let at = cx.pauses.iter().find(|p| p.after == i).map_or(words[i].end, |p| p.start);
        out.actions.push(cx.go(at));
    }
    if let Some(s) = out.new_sel {
        app.ui.transcript_sel = Some(s);
    }
    if st.drag_anchor.is_some() && !ui.input(|i| i.pointer.primary_down()) {
        st.drag_anchor = None;
        out.commit_sel = app.ui.transcript_sel.is_some();
    }
    if out.commit_sel
        && let Some((a, b)) = app.ui.transcript_sel
    {
        out.actions.push(select_command(cx.view, a, b));
    }
    // Escape lets go of the selected words and the In and Out they marked (an export after an
    // edit is then of the whole sequence); in the correction field it only closes the field
    if app.ui.focused == PanelKind::Text
        && app.ui.transcript_sel.is_some()
        && st.editing.is_none()
        && !out.cancel_edit
        && !ui.ctx().text_edit_focused()
        && crate::framework::escape_pressed(ui.ctx())
    {
        app.ui.transcript_sel = None;
        out.actions.push(("markers.clearInOut".into(), if cx.item.is_some() { json!({"target": "source"}) } else { json!({}) }));
    }
    // Close or commit an active correction BEFORE opening a new one, so switching paragraphs via
    // double-click doesn't immediately wipe the newly opened editor.
    let mut committed_change = false;
    if out.cancel_edit {
        st.editing = None;
    } else if let Some(e) = out.commit_edit.take() {
        let typed: Vec<&str> = e.text.split_whitespace().collect();
        // nothing typed: nothing to undo
        if typed.join(" ") != e.original {
            // The correction is applied alone. Whatever else this frame asked for (the click
            // that took the keyboard from the field) names words by their place, and the
            // correction may move them.
            committed_change = true;
            out.actions.clear();
            if typed.len() != e.to + 1 - e.from {
                out.post_sel = Some(None);
            }
            out.actions.push(("transcript.editText".into(), cx.with_item(json!({"from": e.from, "to": e.to, "text": e.text}))));
        }
        st.editing = None;
    }
    if !committed_change
        && let Some(i) = out.start_edit
        && let Some(p) = cx.content.paragraphs.get(cx.para_of(i))
        && let Some(text) = cx.text_of(p.start, p.end.saturating_sub(1))
    {
        // the selected words when the word is among them, else the word itself, inside the paragraph
        let (a, b) = cx.span().filter(|&(a, b)| a <= i && i <= b).unwrap_or((i, i));
        let (a, b) = (a.max(p.start), b.min(p.end.saturating_sub(1)));
        let chars = |from: usize, to: usize| cx.text_of(from, to).map_or(0, |t| t.chars().count());
        let start = if a > p.start { chars(p.start, a - 1) + 1 } else { 0 };
        let select = Some((start, start + chars(a, b)));
        st.editing = Some(Editing { from: p.start, to: p.end.saturating_sub(1), original: text.clone(), text, focus: true, select });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::ThemeKind;

    /// Timecodes and pause marks read on the list, and a pause mark on both result fills, in every
    /// theme (WCAG 1.4.3: 4.5 to 1).
    #[test]
    fn timecodes_and_pause_marks_read_in_every_theme() {
        for kind in [ThemeKind::Dark, ThemeKind::Medium, ThemeKind::Light] {
            let t = Tokens::for_kind(kind);
            for (what, back) in
                [("on the list", t.app_bg), ("on a result", over(hit_fill(&t, false), t.app_bg)), ("on the current result", over(hit_fill(&t, true), t.app_bg))]
            {
                let ratio = contrast(quiet_text(&t, back), back);
                assert!(ratio >= 4.5, "a quiet label {what} in the {} theme: {ratio:.2} to 1", kind.pref_name());
            }
        }
    }

    /// Words read against both result fills in every theme (WCAG 1.4.3 asks for 4.5 to 1). A
    /// listed result keeps the word's own colour, plain or the dimmer one of a filler word; the
    /// current result is drawn in the plain text colour.
    #[test]
    fn words_read_against_the_result_fills_in_every_theme() {
        for kind in [ThemeKind::Dark, ThemeKind::Medium, ThemeKind::Light] {
            let t = Tokens::for_kind(kind);
            let listed = over(hit_fill(&t, false), t.app_bg);
            let current = over(hit_fill(&t, true), t.app_bg);
            for (what, text, fill) in [("a result", t.text, listed), ("a filler word in a result", t.text_dim, listed), ("the current result", t.text, current)]
            {
                let ratio = contrast(text, fill);
                assert!(ratio >= 4.5, "{what} in the {} theme: {ratio:.2} to 1", kind.pref_name());
            }
            assert_ne!(listed, current, "the current result is told from the others in the {} theme", kind.pref_name());
        }
    }

    /// A section's words read on its tint in every theme, whatever the marker's colour: the 16
    /// label colours, white and black (WCAG 1.4.3: 4.5 to 1). A
    /// label colour's tint still shows against the list's background, so the section is seen (a
    /// custom colour can be the background's own; the name and closing mark still show it).
    #[test]
    fn words_read_on_every_section_tint_in_every_theme() {
        let mut colors: Vec<Color32> = filmcraft_project::Label::ALL
            .iter()
            .map(|l| {
                let c = l.rgb();
                Color32::from_rgb(c[0], c[1], c[2])
            })
            .collect();
        colors.extend([Color32::WHITE, Color32::BLACK]);
        for kind in [ThemeKind::Dark, ThemeKind::Medium, ThemeKind::Light] {
            let t = Tokens::for_kind(kind);
            for &c in &colors {
                let fill = section_fill(&t, c);
                let ratio = contrast(t.text, fill);
                assert!(ratio >= 4.5, "a word on a {c:?} section in the {} theme: {ratio:.2} to 1", kind.pref_name());
                if c == Color32::WHITE || c == Color32::BLACK {
                    continue;
                }
                let apart = [fill.r().abs_diff(t.app_bg.r()), fill.g().abs_diff(t.app_bg.g()), fill.b().abs_diff(t.app_bg.b())];
                assert!(apart.iter().any(|&d| d >= 12), "a {c:?} section shows on the {} theme's background ({fill:?})", kind.pref_name());
            }
        }
    }
}
