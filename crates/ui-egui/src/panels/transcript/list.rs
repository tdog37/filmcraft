//! Virtualized paragraph list, words, inline text editor, speaker menus, drag-to-move grip,
//! and markers/section badges for the Text panel's Transcript tab.

use egui::{Color32, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use filmcraft_edit::transcript::word_at;
use filmcraft_engine::transcript::sections::Section;
use filmcraft_project::Marker;
use filmcraft_time::{FrameRate, Tick, TimeDisplay, format_time};
use serde_json::{Value, json};

use crate::FilmcraftApp;
use crate::theme::Tokens;

use super::super::marker_properties::{self, Owner};
use super::{Asked, Editing, Filter, LOW_CONFIDENCE, Later, Shown, SizesFor, TranscriptUi, hit_fill, over, quiet_text, section_fill, select_command};

/// How the paragraph list is laid out and what it follows this frame.
struct Lay {
    /// The list's width, and where the words begin: after the speaker column, or (narrow, the
    /// speaker over the words) after a gutter for the selection's grip.
    full: f32,
    column: f32,
    wide: bool,
    size: f32,
    /// How the paragraphs' timecodes are written.
    rate: FrameRate,
    drop_frame: bool,
    /// The word at the playhead, and whether the list scrolls to it.
    current: Option<usize>,
    follow: bool,
    scroll_to: Option<usize>,
    /// Whether pause marks are shown after pauses this frame.
    show_pauses: bool,
    /// Precomputed WCAG-compliant quiet text colour on `app_bg`.
    quiet: Color32,
    /// The markers drawn in the text, in word order, and whose they are.
    marks: Vec<Mark>,
    owner: Option<Owner>,
    /// The section (an index into `marks`) whose tint is behind word `i` (empty when no sections).
    tint: Vec<Option<usize>>,
    /// The sections' closing marks: the word each follows, and the section, in word order.
    ends: Vec<(usize, usize)>,
    dragging: bool,
    pointer: Option<egui::Pos2>,
}

impl Lay {
    fn has_pause_after(&self, cx: &Shown, i: usize) -> bool {
        self.show_pauses && cx.pauses.binary_search_by_key(&i, |p| p.after).is_ok()
    }
    /// A paragraph's "start - end" timecodes.
    fn times(&self, from: Tick, to: Tick) -> String {
        let tc = |x: Tick| format_time(x, self.rate, self.drop_frame, TimeDisplay::Timecode, 48_000);
        format!("{} - {}", tc(from), tc(to))
    }
    fn timecode(&self, x: Tick) -> String {
        format_time(x, self.rate, self.drop_frame, TimeDisplay::Timecode, 48_000)
    }
    /// The markers drawn before word `i` (`i` the word count: after the last word).
    fn marks_at(&self, i: usize) -> std::ops::Range<usize> {
        self.marks.partition_point(|m| m.word < i)..self.marks.partition_point(|m| m.word <= i)
    }
    /// The sections whose closing mark follows word `i`.
    fn ends_at(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        let from = self.ends.partition_point(|e| e.0 < i);
        self.ends[from..].iter().take_while(move |e| e.0 == i).map(|e| e.1)
    }
    /// The word the list scrolls to this frame.
    fn target(&self) -> Option<usize> {
        self.scroll_to.or(self.current.filter(|_| self.follow))
    }
}

/// A marker in the text: drawn before word `word`, the word it sits on or the next one spoken
/// (the word count: after the last word). A section's (`span`: its words) is drawn before its
/// first word, as its name on its tint.
struct Mark {
    word: usize,
    color: Color32,
    marker: Marker,
    span: Option<(usize, usize)>,
    fill: Color32,
}

/// The markers of what is shown, sections included.
fn marks(app: &FilmcraftApp, cx: &Shown) -> Vec<Mark> {
    let words = &cx.content.words;
    let mut out: Vec<Mark> = cx
        .markers
        .iter()
        .map(|m| {
            let c = m.custom_color.map_or_else(|| app.session.prefs.labels.rgb(m.color), |c| c.0);
            let color = Color32::from_rgb(c[0], c[1], c[2]);
            let span = cx.sections.iter().find(|x| x.marker.id == m.id).map(|x| (x.from, x.to));
            let word = span.map_or_else(|| words.partition_point(|w| w.end <= m.start), |s| s.0);
            let fill = if span.is_some() { section_fill(&app.tokens, color) } else { Color32::TRANSPARENT };
            Mark { word, color, fill, marker: m.clone(), span }
        })
        .collect();
    out.sort_by_key(|m| (m.word, m.marker.start));
    out
}

/// Select a section's words, as one piece (In and Out on them).
pub(super) fn select_section(cx: &Shown, x: &Section, out: &mut Asked) {
    out.new_sel = Some((x.from, x.to));
    out.actions.push(("transcript.selectSection".into(), cx.with_item(json!({"marker": x.marker.id.0}))));
}

/// How far past the list's edges a paragraph is still drawn.
const DRAW_MARGIN: f32 = 240.0;

fn lay(app: &FilmcraftApp, ui: &egui::Ui, list: Rect, st: &mut TranscriptUi, cx: &Shown) -> Lay {
    let words = &cx.content.words;
    let (ph, rate, df) = match cx.item.and_then(|i| filmcraft_engine::clip_ops::source_view(&app.session, i)) {
        Some(v) => (app.session.state.source_playhead, v.rate, false),
        None => (app.session.playhead(), app.session.sequence_rate(), app.session.active_sequence().is_some_and(|q| q.settings.drop_frame)),
    };
    let current = word_at(words, ph);
    let follow = st.auto_scroll && current != st.last_current && st.editing.is_none() && st.drag_anchor.is_none() && st.moving.is_none();
    st.last_current = current;
    let show_pauses = st.show_pauses || st.filter == Filter::Pauses;
    let wide = list.width() >= 430.0;
    let marks = if st.show_markers { marks(app, cx) } else { Vec::new() };
    let has_sections = marks.iter().any(|m| m.span.is_some());
    let mut tint = if has_sections { vec![None; words.len()] } else { Vec::new() };
    let mut ends = Vec::new();
    for (k, m) in marks.iter().enumerate() {
        if let Some((a, b)) = m.span {
            // where sections overlap, the one that starts later is on top
            tint[a..=b].fill(Some(k));
            ends.push((b, k));
        }
    }
    ends.sort_unstable();
    Lay {
        full: (list.width() - 16.0).max(40.0),
        column: if wide { 118.0 } else { 12.0 },
        wide,
        size: st.text_size.clamp(9.0, 28.0),
        rate,
        drop_frame: df,
        current,
        follow,
        scroll_to: st.scroll_to.take(),
        show_pauses,
        quiet: quiet_text(&app.tokens, app.tokens.app_bg),
        marks,
        owner: match cx.item {
            Some(i) => Some(Owner::Source(i.0)),
            None => app.session.state.active_sequence.map(|q| Owner::Sequence(q.0)),
        },
        tint,
        ends,
        dragging: st.drag_anchor.is_some() && ui.input(|i| i.pointer.primary_down()),
        pointer: ui.input(|i| i.pointer.latest_pos()),
    }
}

/// The paragraphs: speaker, timecodes, words.
pub(super) fn paragraphs(app: &mut FilmcraftApp, ui: &mut egui::Ui, list: Rect, st: &mut TranscriptUi, cx: &Shown, out: &mut Asked) {
    ui.painter().rect_filled(list, 3.0, app.tokens.app_bg);
    let lay = lay(app, ui, list, st, cx);
    let marks = lay.show_pauses;
    st.sizes.keep_for(SizesFor {
        content: cx.content.clone(),
        pauses: marks.then(|| cx.pauses.clone()),
        marks: lay.marks.iter().map(|m| (m.word, m.span.map(|s| s.1))).collect(),
        metrics: [lay.full, lay.size, ui.ctx().pixels_per_point()],
        wide: lay.wide,
    });
    let target = lay.target();
    let scroll_salt = ("transcript-scroll", st.source, cx.item.map(|i| i.0).or(app.session.state.active_sequence.map(|q| q.0)), st.filter == Filter::Speakers);
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(list.shrink(6.0)).id_salt("transcript-list"));
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .id_salt(scroll_salt)
        .scroll_source(egui::scroll_area::ScrollSource { drag: egui::scroll_area::DragScroll::Never, ..egui::scroll_area::ScrollSource::ALL })
        .show(&mut child, |ui| {
            ui.set_width(lay.full);
            let view = ui.clip_rect().expand(DRAW_MARGIN);
            let per_word = st.sizes.per_word(&cx.content.paragraphs, lay.size);
            for (pi, pr) in cx.content.paragraphs.iter().enumerate() {
                if st.filter == Filter::Speakers && cx.content.words[pr.start].speaker != st.speaker {
                    continue;
                }
                // the paragraph being corrected keeps its text field, and the one the list
                // scrolls to is drawn so its word can ask for the scroll
                let editing = st.editing.as_ref().is_some_and(|e| e.from == pr.start);
                let wanted = editing || target.is_some_and(|i| pr.contains(&i));
                let top = ui.cursor().min.y;
                match st.sizes.drawn[pi].filter(|size| !wanted && (top + size.y < view.min.y || top > view.max.y)) {
                    Some(size) => {
                        ui.allocate_space(size);
                    }
                    // not measured yet and out of view (below or above): take an estimate of its
                    // height, so scrolling never lays out every off-screen paragraph (paragraphs
                    // before a word the list scrolls to are measured so the scroll lands true)
                    None if !wanted && target.is_none_or(|i| i < pr.start) && (top > view.max.y || top + per_word(pr.len()) < view.min.y) => {
                        ui.allocate_space(vec2(lay.full, per_word(pr.len())));
                    }
                    None => {
                        let size = paragraph(app, ui, st, cx, &lay, out, pi);
                        if !editing {
                            st.sizes.drawn[pi] = Some(size);
                        }
                    }
                }
                ui.add_space(10.0);
            }
            if lay.dragging {
                drag_select_edge(ui, st, &lay, out);
            }
            if cx.item.is_none() && st.editing.is_none() {
                mover(app, ui, st, cx, &lay, out);
            }
        });
}

/// Edge-scroll smoothly during drag selection and extend selection when the pointer is in the
/// left or right margin of a drawn line.
fn drag_select_edge(ui: &mut egui::Ui, st: &TranscriptUi, lay: &Lay, out: &mut Asked) {
    let (Some(anchor), Some(p)) = (st.drag_anchor, lay.pointer) else { return };
    scroll_near_edge(ui, p);
    if out.new_sel.is_none()
        && let Some(&(i, _)) = out.drawn.iter().min_by(|a, b| {
            let dist = |r: &Rect| {
                let dy = if p.y < r.min.y { r.min.y - p.y } else { (p.y - r.max.y).max(0.0) };
                let dx = if p.x < r.min.x { r.min.x - p.x } else { (p.x - r.max.x).max(0.0) };
                dy * 4.0 + dx
            };
            dist(&a.1).total_cmp(&dist(&b.1))
        })
    {
        out.new_sel = Some((anchor, i));
    }
}

/// Smoothly scroll the list when a dragged pointer approaches its top or bottom edge.
fn scroll_near_edge(ui: &mut egui::Ui, p: egui::Pos2) {
    let clip = ui.clip_rect();
    let dt = ui.ctx().input(|i| i.stable_dt).clamp(0.001, 0.05);
    let step = 420.0 * dt;
    if p.y < clip.min.y + EDGE_SCROLL {
        ui.scroll_with_delta(vec2(0.0, step));
        ui.ctx().request_repaint();
    } else if p.y > clip.max.y - EDGE_SCROLL {
        ui.scroll_with_delta(vec2(0.0, -step));
        ui.ctx().request_repaint();
    }
}

/// How far into the list's edge a dragged bite scrolls it.
const EDGE_SCROLL: f32 = 28.0;

/// The grip beside the selected words, and where they go while it is dragged: a blue line at
/// the gap between words nearest the pointer (every gap is a cut point), and on release the move
/// (`transcript.move`: one undo step). A drop on the words themselves or next to them leaves them
/// where they are. The keyboard does the same with Cut and Paste.
fn mover(app: &mut FilmcraftApp, ui: &mut egui::Ui, st: &mut TranscriptUi, cx: &Shown, lay: &Lay, out: &mut Asked) {
    let t = app.tokens;
    let Some((a, b)) = st.moving.or(cx.span()) else { return };
    let mine: Vec<Rect> = out.drawn.iter().filter(|(i, _)| (a..=b).contains(i)).map(|(_, r)| *r).collect();
    if let (Some(first), Some(last)) = (mine.first(), mine.last()) {
        // the grip: a bar in the gutter left of the words, anchored to the column edge so marker
        // badges never shift it onto words
        let words_left = out.drawn.iter().map(|(_, r)| r.min.x).fold(ui.min_rect().min.x + lay.column, f32::min);
        let grip = Rect::from_min_max(pos2(words_left - 8.0, first.min.y), pos2(words_left - 2.0, last.max.y));
        let resp = ui.interact(grip.expand2(vec2(3.0, 0.0)), egui::Id::unique("text-transcript-move"), Sense::drag());
        let active = resp.hovered() || resp.dragged() || st.moving.is_some();
        ui.painter().rect_filled(grip, 2.0, if active { t.accent_hover } else { t.accent });
        for k in 0..((grip.height() / 6.0) as usize).clamp(1, 6) {
            let y = grip.min.y + 4.0 + k as f32 * 5.0;
            if y + 1.0 < grip.max.y {
                ui.painter().line_segment([pos2(grip.min.x + 1.5, y), pos2(grip.max.x - 1.5, y)], Stroke::new(1.0, t.app_bg));
            }
        }
        app.auto.add("text.transcript.move", grip, tl!("Drag to move the selected words"));
        let resp = resp.on_hover_cursor(egui::CursorIcon::Grab).on_hover_text(tl!("Drag to move the selected words"));
        if resp.drag_started() {
            st.moving = Some((a, b));
        }
    }
    let Some((a, b)) = st.moving else { return };
    if crate::framework::escape_pressed(ui.ctx()) {
        st.moving = None;
        return;
    }
    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    let gap = lay.pointer.and_then(|p| drop_gap(&out.drawn, p, cx.content.words.len()));
    let at = gap.map(|(at, _, _)| at).filter(|at| !(a..=b + 1).contains(at));
    if let (Some(at), Some((_, x, y))) = (at, gap) {
        // the cut point: a thin blue line between the words
        let line = Rect::from_min_max(pos2(x - 1.0, y.min), pos2(x + 1.0, y.max));
        ui.painter().rect_filled(line, 1.0, t.hot_text);
        app.auto.add(&format!("text.transcript.drop.{at}"), line, tl!("Drop here"));
    }
    if let Some(p) = lay.pointer {
        scroll_near_edge(ui, p);
    }
    let (down, released) = ui.input(|i| (i.pointer.primary_down(), i.pointer.primary_released()));
    if !down || released {
        st.moving = None;
        if let Some(at) = at.filter(|_| released) {
            let n = b - a;
            out.actions.push(("transcript.move".into(), json!({"from": a, "to": b, "at": at})));
            out.post_sel = Some(Some(if at > b { (at - n - 1, at - 1) } else { (at, at + n) }));
        }
    }
}

/// The gap between words nearest `p`: the word it goes before (`n`, the word count: after the
/// last), and where its line is drawn (x, and the line's top and bottom).
fn drop_gap(drawn: &[(usize, Rect)], p: egui::Pos2, n: usize) -> Option<(usize, f32, egui::Rangef)> {
    // the word nearest the pointer, on its line first
    let dist = |r: &Rect| {
        let dy = if p.y < r.min.y { r.min.y - p.y } else { (p.y - r.max.y).max(0.0) };
        let dx = if p.x < r.min.x { r.min.x - p.x } else { (p.x - r.max.x).max(0.0) };
        dy * 4.0 + dx
    };
    let &(i, r) = drawn.iter().min_by(|x, y| dist(&x.1).total_cmp(&dist(&y.1)))?;
    Some(if p.x < r.center().x { (i, r.min.x - 2.0, r.y_range()) } else { ((i + 1).min(n), r.max.x + 2.0, r.y_range()) })
}

/// Draw paragraph `pi`; returns the room it took.
fn paragraph(app: &mut FilmcraftApp, ui: &mut egui::Ui, st: &mut TranscriptUi, cx: &Shown, lay: &Lay, out: &mut Asked, pi: usize) -> egui::Vec2 {
    let pr = cx.content.paragraphs[pi].clone();
    let words = &cx.content.words;
    let times = lay.times(words[pr.start].start, words[pr.end - 1].end);
    ui.horizontal_top(|ui| {
        if lay.wide {
            ui.allocate_ui_with_layout(vec2(lay.column - 8.0, 18.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                ui.set_width(lay.column - 8.0);
                speaker_label(app, ui, st, cx, out, pi);
            });
        } else {
            ui.add_space((lay.column - ui.spacing().item_spacing.x).max(0.0));
        }
        ui.vertical(|ui| {
            ui.set_width((lay.full - lay.column).max(40.0));
            let hr = ui
                .horizontal(|ui| {
                    if !lay.wide {
                        speaker_label(app, ui, st, cx, out, pi);
                    }
                    ui.label(egui::RichText::new(&times).size(11.0).color(lay.quiet))
                })
                .inner;
            app.auto.add(&format!("text.transcript.paragraph.{pi}"), hr.rect, "Paragraph");
            if let Some(e) = st.editing.as_mut().filter(|e| e.from == pr.start) {
                editor(app, ui, e, lay, out);
                return;
            }
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
                for i in pr.clone() {
                    for k in lay.marks_at(i) {
                        marker_mark(app, ui, cx, lay, out, k);
                    }
                    word(app, ui, st, cx, lay, out, i);
                    for k in lay.ends_at(i) {
                        section_end(app, ui, lay, k);
                    }
                    if lay.has_pause_after(cx, i) {
                        pause_mark(app, ui, st, cx, lay, out, i);
                    }
                }
                // markers after the last word spoken
                if pr.end == words.len() {
                    for k in lay.marks_at(words.len()) {
                        marker_mark(app, ui, cx, lay, out, k);
                    }
                }
            });
        });
    })
    .response
    .rect
    .size()
}

/// Deterministic subtle badge colour for each speaker in the current transcript.
fn speaker_color(cx: &Shown, name: &str) -> Color32 {
    use filmcraft_project::Label;
    const PALETTE: [Label; 8] = [Label::Cerulean, Label::Mango, Label::Caribbean, Label::Lavender, Label::Forest, Label::Rose, Label::Tan, Label::Iris];
    let idx = cx.content.speakers.iter().position(|s| s == name).unwrap_or(0);
    let [r, g, b] = PALETTE[idx % PALETTE.len()].rgb();
    Color32::from_rgb(r, g, b)
}

/// A paragraph's speaker: a menu that gives the paragraph to another speaker, adds a name,
/// renames the speaker everywhere or removes it.
fn speaker_label(app: &mut FilmcraftApp, ui: &mut egui::Ui, st: &mut TranscriptUi, cx: &Shown, out: &mut Asked, pi: usize) {
    let t = app.tokens;
    let name = cx.content.words[cx.content.paragraphs[pi].start].speaker.clone();
    let label = name.as_deref().unwrap_or(tl!("Speaker"));
    let resp = ui
        .horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            if let Some(sp) = &name {
                let (dot, _) = ui.allocate_exact_size(vec2(7.0, 14.0), Sense::hover());
                ui.painter().circle_filled(dot.center(), 3.2, speaker_color(cx, sp));
            }
            ui.add(egui::Label::new(egui::RichText::new(label).size(11.5).color(t.text_dim).strong()).truncate().sense(Sense::click()))
        })
        .inner;
    app.auto.add(&format!("text.transcript.speaker.{pi}"), resp.rect, label);
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(170.0);
        speaker_menu(app, ui, st, cx, out, pi);
    });
}

fn speaker_menu(app: &mut FilmcraftApp, ui: &mut egui::Ui, st: &mut TranscriptUi, cx: &Shown, out: &mut Asked, pi: usize) {
    if st.speaker_menu_pi != Some(pi) {
        st.name_draft.clear();
        st.speaker_menu_pi = Some(pi);
    }
    let pr = &cx.content.paragraphs[pi];
    let name = cx.content.words[pr.start].speaker.clone();
    let give = |speaker: &str| ("transcript.setSpeaker".to_string(), cx.with_item(json!({"from": pr.start, "to": pr.end - 1, "speaker": speaker})));
    for s in &cx.menu_speakers {
        let r = ui.selectable_label(name.as_ref() == Some(s), s);
        app.auto.add(&format!("text.transcript.speaker.option.{s}"), r.rect, s);
        if r.clicked() {
            out.actions.push(give(s));
            ui.close();
        }
    }
    ui.separator();
    let name_resp = ui.add(egui::TextEdit::singleline(&mut st.name_draft).hint_text(tl!("Speaker name")).desired_width(150.0));
    app.auto.add("text.transcript.speaker.name", name_resp.rect, "Speaker name");
    let typed = st.name_draft.trim().to_string();
    let enter = name_resp.has_focus() && !typed.is_empty() && ui.input(|i| i.key_pressed(egui::Key::Enter));
    ui.horizontal(|ui| {
        let r = ui.add_enabled(!typed.is_empty() && name.is_some(), egui::Button::new(tl!("Rename")));
        app.auto.add("text.transcript.speaker.rename", r.rect, "Rename");
        if let (true, Some(old)) = (r.clicked() || (enter && name.is_some()), &name) {
            out.actions.push(("transcript.renameSpeaker".into(), cx.with_item(json!({"speaker": old, "name": typed}))));
            st.name_draft.clear();
            ui.close();
        }
        let r = ui.add_enabled(!typed.is_empty(), egui::Button::new(tl!("Add")));
        app.auto.add("text.transcript.speaker.add", r.rect, "Add");
        if r.clicked() || (enter && name.is_none()) {
            out.actions.push(give(&typed));
            st.name_draft.clear();
            ui.close();
        }
    });
    if let Some(old) = &name {
        let u = ui.button(tl!("Unassign speaker"));
        app.auto.add("text.transcript.speaker.unassign", u.rect, "Unassign speaker");
        if u.clicked() {
            out.actions.push(("transcript.setSpeaker".into(), cx.with_item(json!({"from": pr.start, "to": pr.end - 1, "speaker": Value::Null}))));
            ui.close();
        }
        let r = ui.button(tl!("Remove speaker"));
        app.auto.add("text.transcript.speaker.remove", r.rect, "Remove speaker");
        if r.clicked() {
            out.actions.push(("transcript.removeSpeaker".into(), cx.with_item(json!({"speaker": old}))));
            ui.close();
        }
    }
}

/// The paragraph being corrected, as a text field: Enter applies, Shift+Enter is a new line,
/// Escape leaves the text as it was, and clicking away applies.
fn editor(app: &mut FilmcraftApp, ui: &mut egui::Ui, e: &mut Editing, lay: &Lay, out: &mut Asked) {
    let resp = ui.add(
        egui::TextEdit::multiline(&mut e.text)
            .id(egui::Id::unique("text-transcript-editor"))
            .desired_width(lay.full - lay.column - 8.0)
            .desired_rows(1)
            .font(egui::FontId::proportional(lay.size))
            .return_key(Some(egui::KeyboardShortcut::new(egui::Modifiers::SHIFT, egui::Key::Enter))),
    );
    app.auto.add("text.transcript.editor", resp.rect, "Correct text");
    // the words it was opened on are selected once the field has the keyboard (egui collapses a
    // selection to a caret in a field that does not have it yet)
    if resp.has_focus()
        && let Some((a, b)) = e.select.take()
    {
        let mut state = egui::text_edit::TextEditState::load(ui.ctx(), resp.id).unwrap_or_default();
        state.cursor.set_char_range(Some(egui::text::CCursorRange::two(egui::text::CCursor::new(a), egui::text::CCursor::new(b))));
        state.store(ui.ctx(), resp.id);
        ui.ctx().request_repaint();
    }
    if e.focus {
        resp.request_focus();
        e.focus = false;
    } else if crate::framework::escape_pressed(ui.ctx()) {
        out.cancel_edit = true;
    } else if resp.lost_focus() || (resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift)) {
        out.commit_edit = Some(e.clone());
    }
}

/// The colour behind a word the filter lists: the current result, or another one.
fn result_fill(t: &Tokens, filter: Filter, cx: &Shown, i: usize) -> Option<Color32> {
    let listed = match filter {
        Filter::Text => cx.hits.flags.get(i).copied().unwrap_or(false),
        Filter::Fillers => cx.content.filler[i],
        Filter::Pauses | Filter::Speakers => return None,
        // a section has its own tint: only the current one is marked
        Filter::Sections => false,
    };
    if cx.current.is_some_and(|(a, b)| i >= a && i <= b) { Some(hit_fill(t, true)) } else { listed.then(|| hit_fill(t, false)) }
}

fn word(app: &mut FilmcraftApp, ui: &mut egui::Ui, st: &mut TranscriptUi, cx: &Shown, lay: &Lay, out: &mut Asked, i: usize) {
    let t = app.tokens;
    let w = &cx.content.words[i];
    let filler = st.show_fillers && cx.content.filler[i];
    let section = lay.tint.get(i).copied().flatten();
    let tint = section.map(|k| lay.marks[k].fill);
    let fill = if cx.selected(i) { Some(t.row_selected) } else { result_fill(&t, st.filter, cx, i).or(tint) };
    // on the current result's tint every word is in the plain text colour: the dimmer colours
    // of a filler word and of the word at the playhead do not read against it. On a section's
    // tint too: a filler word keeps its italics, and the word at the playhead is underlined.
    let on_tint = tint.is_some() && fill == tint;
    let color = if fill == Some(hit_fill(&t, true)) || on_tint {
        t.text
    } else if Some(i) == lay.current {
        t.hot_text
    } else if filler {
        t.text_dim
    } else {
        t.text
    };
    let mut text = egui::RichText::new(&w.text).size(lay.size).color(color);
    if filler {
        text = text.italics();
    }
    if (st.show_low_confidence && w.confidence < LOW_CONFIDENCE) || (on_tint && Some(i) == lay.current) {
        text = text.underline();
    }
    if let Some(fill) = fill {
        text = text.background_color(fill);
    }
    // the tab draws its own selection; the label does not also select its text. A word is never
    // broken over two lines: one that does not fit starts the next line whole, so its rectangle
    // (what a click, a drag and the element list test) covers that word and no other
    let cursor = ui.cursor().min;
    let resp = ui.add(egui::Label::new(text).selectable(false).wrap_mode(egui::TextWrapMode::Extend).sense(Sense::click_and_drag()));
    let visible = resp.rect.intersects(ui.clip_rect().expand(DRAW_MARGIN));
    if visible {
        app.auto.add(&format!("text.transcript.word.{i}"), resp.rect, &w.text);
    }
    // a section reads as one band: its tint goes on across the space between two of its words
    // on one line (not over a pause mark or a marker drawn between them)
    if let (true, Some(k), Some(fill)) = (on_tint, section, tint)
        && let Some((j, kj, before, after)) = out.band
        && j + 1 == i
        && kj == k
        && after == cursor
    {
        let (top, bottom) = (before.min.y.max(resp.rect.min.y), before.max.y.min(resp.rect.max.y));
        if resp.rect.min.x > before.max.x && bottom > top {
            let gap = Rect::from_min_max(pos2(before.max.x, top), pos2(resp.rect.min.x, bottom));
            ui.painter().rect_filled(gap, 0.0, fill);
            if visible {
                app.auto.add(&format!("text.transcript.sectionGap.{i}"), gap, &lay.marks[k].marker.name);
            }
        }
    }
    out.band = section.filter(|_| on_tint).map(|k| (i, k, resp.rect, ui.cursor().min));
    // assistive technology reads each visible word as an option of the list, with whether it is selected
    if visible {
        let selected = cx.selected(i);
        resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::ListBoxOption, true, selected, &w.text));
        ui.ctx().accesskit_node_builder(resp.id, |node| {
            node.set_role(egui::accesskit::Role::ListBoxOption);
            node.set_selected(selected);
        });
    }
    out.drawn.push((i, resp.rect));
    if Some(i) == lay.scroll_to || (lay.follow && Some(i) == lay.current && lay.scroll_to.is_none()) {
        resp.scroll_to_me(Some(egui::Align::Center));
    }
    if resp.double_clicked() {
        out.start_edit = Some(i);
    } else if resp.clicked()
        && ui.input(|inp| inp.modifiers.alt)
        && let Some(x) = section.and_then(|k| cx.sections.iter().find(|x| x.marker.id == lay.marks[k].marker.id))
    {
        // Option+click on a section's words selects the whole section
        select_section(cx, x, out);
    } else if resp.clicked() {
        let shift = ui.input(|inp| inp.modifiers.shift);
        out.new_sel = Some(match (shift, cx.sel) {
            (true, Some((a, _))) => (a, i),
            _ => (i, i),
        });
        out.commit_sel = true;
    } else if resp.drag_started() {
        st.drag_anchor = Some(i);
        out.new_sel = Some((i, i));
    } else if let (true, Some(a), Some(p)) = (lay.dragging, st.drag_anchor, lay.pointer)
        && resp.rect.expand2(vec2(2.0, 1.5)).contains(p)
    {
        out.new_sel = Some((a, i));
    }
    resp.context_menu(|ui| word_menu(app, ui, cx, lay, out, i));
}

/// One entry of the word's right-click menu; true when it was chosen.
fn menu_entry(app: &mut FilmcraftApp, ui: &mut egui::Ui, id: &str, label: &str) -> bool {
    let r = ui.button(label);
    app.auto.add(&format!("text.transcript.context.{id}"), r.rect, label);
    if r.clicked() {
        ui.close();
    }
    r.clicked()
}

/// The word's right-click menu. It acts on the selection when the word is in it, else on the word.
fn word_menu(app: &mut FilmcraftApp, ui: &mut egui::Ui, cx: &Shown, lay: &Lay, out: &mut Asked, i: usize) {
    let (a, b) = cx.span().filter(|_| cx.selected(i)).unwrap_or((i, i));
    let words = &cx.content.words;
    if menu_entry(app, ui, "edit", tl!("Correct text")) {
        out.start_edit = Some(i);
    }
    if i != cx.content.paragraphs[cx.para_of(i)].start && menu_entry(app, ui, "split", tl!("Split paragraph here")) {
        out.actions.push(("transcript.splitParagraph".into(), cx.with_item(json!({"at": i}))));
    }
    if cx.para_of(a) != cx.para_of(b) && menu_entry(app, ui, "merge", tl!("Join paragraphs")) {
        out.actions.push(("transcript.mergeParagraphs".into(), cx.with_item(json!({"from": a, "to": b}))));
    }
    ui.separator();
    if cx.item.is_some() {
        for (id, label, cmd) in [("insert", tl!("Insert"), "source.insert"), ("overwrite", tl!("Overwrite"), "source.overwrite")] {
            if menu_entry(app, ui, id, label) {
                out.actions.push(select_command(cx.view, a, b));
                out.actions.push((cmd.into(), json!({})));
            }
        }
        if a == b && menu_entry(app, ui, "marker", tl!("Add marker")) {
            out.actions.push(cx.go(words[a].start));
            out.actions.push(("markers.add".into(), json!({"target": "source"})));
        }
        section_entries(app, ui, cx, lay, out, i, (a, b));
        return;
    }
    // Cut and Copy are the Text panel's own, on these words: the clips go on the clipboard for
    // Paste (Cut is Extract by another name) and their text on the system clipboard
    for (id, label) in [("cut", tl!("Cut")), ("copy", tl!("Copy"))] {
        if menu_entry(app, ui, id, label) {
            out.new_sel = Some((a, b));
            app.ui.transcript_sel = Some((a, b));
            out.actions.push((format!("textPanel.{id}"), json!({})));
        }
    }
    // Paste puts the clipboard before this word, or before the selection when the word is in it
    for (id, label, cmd) in [("extract", tl!("Extract"), "transcript.extract"), ("lift", tl!("Lift"), "transcript.lift")] {
        if menu_entry(app, ui, id, label) {
            out.actions.push((cmd.into(), json!({"from": a, "to": b})));
            out.new_sel = None;
            out.post_sel = Some(None);
        }
    }
    if !app.session.state.clipboard.is_empty() && menu_entry(app, ui, "paste", tl!("Paste before")) {
        out.actions.push(("transcript.paste".into(), json!({"at": a})));
        out.new_sel = None;
        out.post_sel = Some(None);
    }
    // after the word (the selection's last word): the only way to the end of a paragraph or of
    // the sequence from the text
    if !app.session.state.clipboard.is_empty() && menu_entry(app, ui, "pasteAfter", tl!("Paste after")) {
        out.actions.push(("transcript.paste".into(), json!({"at": b + 1})));
        out.new_sel = None;
        out.post_sel = Some(None);
    }
    ui.separator();
    if a == b && menu_entry(app, ui, "marker", tl!("Add marker")) {
        out.actions.push(("markers.add".into(), json!({"time": words[a].start.0})));
    }
    section_entries(app, ui, cx, lay, out, i, (a, b));
}

/// The word menu's section entries: with words selected, Mark section marks them as a section
/// (named from them, or with Edit Marker opened to name it); on a section's words, Select section.
fn section_entries(app: &mut FilmcraftApp, ui: &mut egui::Ui, cx: &Shown, lay: &Lay, out: &mut Asked, i: usize, (a, b): (usize, usize)) {
    if a != b {
        if menu_entry(app, ui, "marker", tl!("Mark section")) {
            out.actions.push(("transcript.markSection".into(), cx.with_item(json!({"from": a, "to": b}))));
        }
        if menu_entry(app, ui, "sectionNamed", tl!("Mark section and name it…")) {
            out.later.push(Later::NameSection(cx.with_item(json!({"from": a, "to": b, "name": ""}))));
        }
    }
    if let Some(x) = lay.tint.get(i).copied().flatten().and_then(|k| cx.sections.iter().find(|x| x.marker.id == lay.marks[k].marker.id))
        && menu_entry(app, ui, "selectSection", tl!("Select section"))
    {
        select_section(cx, x, out);
    }
}

/// The `[···]` after word `i`: a pause. A click puts the playhead at its start.
fn pause_mark(app: &mut FilmcraftApp, ui: &mut egui::Ui, st: &mut TranscriptUi, cx: &Shown, lay: &Lay, out: &mut Asked, i: usize) {
    let t = app.tokens;
    let k = cx.pauses.partition_point(|p| p.after < i);
    let listed = st.filter == Filter::Pauses;
    let fill = listed.then(|| hit_fill(&t, cx.current.is_some_and(|(a, _)| a == i)));
    let quiet = fill.map_or(lay.quiet, |f| quiet_text(&t, over(f, t.app_bg)));
    let mut mark = egui::RichText::new("[···]").size(lay.size).color(quiet);
    if let Some(fill) = fill {
        mark = mark.background_color(fill);
    }
    let resp = ui.add(egui::Label::new(mark).selectable(false).sense(Sense::click()));
    app.auto.add(&format!("text.transcript.pause.{i}"), resp.rect, "Pause");
    let length = cx.pauses.get(k).map_or(0.0, |p| (p.end - p.start).0 as f64 / filmcraft_time::TICKS_PER_SECOND as f64);
    if resp
        .on_hover_ui(|ui| {
            ui.label(tlf!("Pause: {seconds} s", seconds = format!("{length:.2}")));
        })
        .clicked()
    {
        if listed {
            st.result = k;
        }
        out.clicked_pause = Some(i);
    }
}

/// A marker in the text, in its colour. Hovering shows its name, time and comment; a click puts
/// the playhead on it, a double-click opens Edit Marker, and the menu edits or deletes it.
fn marker_mark(app: &mut FilmcraftApp, ui: &mut egui::Ui, cx: &Shown, lay: &Lay, out: &mut Asked, k: usize) {
    if lay.marks[k].span.is_some() {
        return section_name(app, ui, cx, lay, out, k);
    }
    let Mark { color, marker: m, .. } = &lay.marks[k];
    let (rect, resp) = ui.allocate_exact_size(vec2((lay.size * 0.62).round(), lay.size), Sense::click());
    crate::widgets::marker_glyph(ui.painter(), rect.shrink2(vec2(0.0, 1.0)), rect.height() * 0.3, crate::widgets::MarkerPart::Whole, *color);
    let name = if m.name.is_empty() { tl!("Marker") } else { m.name.as_str() };
    app.auto.add(&format!("text.transcript.marker.{}", m.id.0), rect, name);
    let time = if m.duration > Tick::ZERO { lay.times(m.start, m.start + m.duration) } else { lay.timecode(m.start) };
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_ui(|ui| {
        ui.label(egui::RichText::new(name).strong());
        ui.label(&time);
        if !m.comment.is_empty() {
            ui.label(&m.comment);
        }
    });
    if resp.double_clicked() {
        if let Some(owner) = lay.owner {
            marker_properties::open_owned(app, m, owner);
        }
    } else if resp.clicked() {
        out.actions.push(cx.go(m.start));
    }
    resp.context_menu(|ui| {
        let Some(owner) = lay.owner else { return };
        if menu_entry(app, ui, "marker.edit", tl!("Edit Marker…")) {
            marker_properties::open_owned(app, m, owner);
        }
        if menu_entry(app, ui, "marker.delete", tl!("Delete marker")) {
            let mut p = owner.params();
            p["marker"] = json!(m.id.0);
            out.actions.push(("markers.delete".into(), p));
        }
    });
}

/// A section's name where its words begin: the marker's glyph and name on the section's tint, in
/// a frame of the marker's colour. Hovering shows its times, words and comment; a click selects
/// its words, a double-click opens Edit Marker, and the menu selects, edits or deletes it.
fn section_name(app: &mut FilmcraftApp, ui: &mut egui::Ui, cx: &Shown, lay: &Lay, out: &mut Asked, k: usize) {
    let t = app.tokens;
    let Mark { color, fill, marker: m, span, .. } = &lay.marks[k];
    let Some(x) = cx.sections.iter().find(|x| x.marker.id == m.id) else { return };
    let name = if m.name.is_empty() { tl!("Section") } else { m.name.as_str() };
    // a long name is cut short here; it is whole in the tooltip and in Edit Marker
    let shown: String = if name.chars().count() > 40 { format!("{}…", name.chars().take(39).collect::<String>()) } else { name.to_string() };
    let galley = ui.painter().layout_no_wrap(shown, Tokens::semibold((lay.size * 0.85).max(9.0)), t.text);
    let glyph = (lay.size * 0.55).round();
    let max_w = (lay.full - lay.column).max(40.0);
    let badge_w = (6.0 + glyph + 5.0 + galley.size().x + 7.0).min(max_w);
    let (rect, resp) = ui.allocate_exact_size(vec2(badge_w, lay.size + 4.0), Sense::click());
    let painter = ui.painter();
    painter.rect_filled(rect, 3.0, *fill);
    painter.rect_stroke(rect, 3.0, Stroke::new(1.0, *color), StrokeKind::Inside);
    let g = Rect::from_min_size(pos2(rect.min.x + 6.0, rect.center().y - lay.size * 0.4), vec2(glyph, lay.size * 0.8));
    crate::widgets::marker_glyph(painter, g, g.height() * 0.3, crate::widgets::MarkerPart::Whole, *color);
    let text_clip = Rect::from_min_max(pos2(g.max.x + 5.0, rect.min.y), pos2((rect.max.x - 5.0).max(g.max.x + 5.0), rect.max.y));
    painter.with_clip_rect(painter.clip_rect().intersect(text_clip)).galley(pos2(g.max.x + 5.0, rect.center().y - galley.size().y / 2.0), galley, t.text);
    app.auto.add(&format!("text.transcript.section.{}", m.id.0), rect, name);
    let (a, b) = span.unwrap_or((x.from, x.to));
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_ui(|ui| {
        ui.label(egui::RichText::new(name).strong());
        ui.label(lay.times(m.start, m.start + m.duration));
        ui.label(tlf!("{n} words", n = b + 1 - a));
        if !m.comment.is_empty() {
            ui.label(&m.comment);
        }
        ui.label(egui::RichText::new(tl!("Click to select the section's words")).color(t.text_dim));
    });
    if resp.double_clicked() {
        if let Some(owner) = lay.owner {
            marker_properties::open_owned(app, m, owner);
        }
    } else if resp.clicked() {
        select_section(cx, x, out);
    }
    resp.context_menu(|ui| {
        if menu_entry(app, ui, "section.select", tl!("Select section")) {
            select_section(cx, x, out);
        }
        let Some(owner) = lay.owner else { return };
        if menu_entry(app, ui, "marker.edit", tl!("Edit Marker…")) {
            marker_properties::open_owned(app, m, owner);
        }
        if menu_entry(app, ui, "marker.delete", tl!("Delete marker")) {
            let mut p = owner.params();
            p["marker"] = json!(m.id.0);
            out.actions.push(("markers.delete".into(), p));
        }
    });
}

/// The mark after a section's last word: a bracket closing it, so where a section ends shows
/// without its colour.
fn section_end(app: &mut FilmcraftApp, ui: &mut egui::Ui, lay: &Lay, k: usize) {
    let t = app.tokens;
    let m = &lay.marks[k].marker;
    let (rect, resp) = ui.allocate_exact_size(vec2(6.0, lay.size + 2.0), Sense::hover());
    let x = rect.max.x - 1.5;
    let stroke = Stroke::new(2.0, t.text_dim);
    ui.painter().line_segment([pos2(x, rect.min.y + 1.0), pos2(x, rect.max.y - 1.0)], stroke);
    ui.painter().line_segment([pos2(rect.min.x, rect.max.y - 1.0), pos2(x, rect.max.y - 1.0)], stroke);
    let name = if m.name.is_empty() { tl!("Section") } else { m.name.as_str() };
    app.auto.add(&format!("text.transcript.sectionEnd.{}", m.id.0), rect, name);
    resp.on_hover_ui(|ui| {
        ui.label(tlf!("End of {name}", name = name));
    });
}
