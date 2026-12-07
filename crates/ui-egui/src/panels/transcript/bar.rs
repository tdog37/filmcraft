//! Toolbar, filter/results bar, replace row, options/export menus, bottom bar, and empty state
//! for the Text panel's Transcript tab.

use egui::{Align2, Color32, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use filmcraft_edit::transcript::word_at;
use filmcraft_project::ItemId;
use serde_json::{Value, json};

use crate::FilmcraftApp;
use crate::icons::{self, Icon};
use crate::theme::Tokens;

use super::super::text::{speech_available, tool_button};
use super::list::select_section;
use super::{Asked, Filter, Later, Shown, TranscriptUi, pause_keep_seconds, select_command, source_media};

/// A text button with a border (the results bar's Replace, Delete…).
fn text_button(app: &mut FilmcraftApp, ui: &mut egui::Ui, r: Rect, id: &str, label: &str, enabled: bool, on: bool) -> bool {
    let t = app.tokens;
    let resp = ui.interact(r, egui::Id::unique(("text-transcript-button", id)), if enabled { Sense::click() } else { Sense::hover() });
    let fill = if on {
        t.row_selected
    } else if enabled && resp.hovered() {
        t.hover
    } else {
        t.field_bg
    };
    ui.painter().rect_filled(r, 4.0, fill);
    ui.painter().rect_stroke(r, 4.0, Stroke::new(1.0, t.field_border), StrokeKind::Inside);
    ui.painter().text(r.center(), Align2::CENTER_CENTER, label, Tokens::ui(11.5), if enabled { t.text } else { t.text_faint });
    app.auto.add(id, r, label);
    if let Some(e) = app.auto.elements.last_mut() {
        e.enabled = Some(enabled);
    }
    enabled && resp.clicked()
}

pub(super) fn bottom_bar(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect, st: &mut TranscriptUi, out: &mut Asked) {
    let t = app.tokens;
    let y = rect.center().y;
    let mut x = rect.min.x + 10.0;
    for (source, icon, id, label) in [
        (true, Icon::Film, "text.transcript.view.source", tl!("Source transcript: the clip in the Source monitor")),
        (false, Icon::Sequence, "text.transcript.view.sequence", tl!("Sequence transcript")),
    ] {
        let r = Rect::from_center_size(pos2(x + 11.0, y), vec2(22.0, 22.0));
        let on = st.source == source;
        if on {
            ui.painter().rect_filled(r, 3.0, t.row_selected);
        }
        let resp = crate::widgets::icon_toggle(ui, r, icon, on, &t, egui::Id::unique(id), None);
        app.auto.add(id, r, label);
        if resp.on_hover_text(label).clicked() {
            if source && !st.source && source_media(app).is_none() {
                out.actions.extend(open_word_in_source(app));
            }
            if st.source != source {
                st.editing = None;
            }
            st.source = source;
            // a choice made by hand stands until the monitor in use changes again
            st.follow_monitor = false;
        }
        x += 26.0;
    }
    let mut child =
        ui.new_child(egui::UiBuilder::new().max_rect(Rect::from_min_max(pos2(x + 6.0, rect.min.y + 3.0), pos2(rect.max.x - 8.0, rect.max.y - 3.0))));
    child.horizontal_centered(|ui| {
        let resp = ui.checkbox(&mut st.follow_monitor, egui::RichText::new(tl!("Follow active monitor")).size(11.5).color(t.text_dim));
        app.auto.add("text.transcript.followMonitor", resp.rect, "Follow active monitor");
        if ui.available_width() > 150.0 {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().slider_width = 90.0;
                let resp = ui.add(egui::Slider::new(&mut st.text_size, 11.0..=22.0).show_value(false)).on_hover_text(tl!("Text size"));
                app.auto.add("text.transcript.textSize", resp.rect, "Text size");
            });
        }
    });
}

/// With no clip in the Source monitor, the source view opens the clip the editor was reading in
/// the sequence transcript: the selected word's, else the one at the playhead, at that word.
fn open_word_in_source(app: &FilmcraftApp) -> Vec<(String, Value)> {
    let words = filmcraft_engine::transcript::sequence_words(&app.session);
    let at = app.ui.transcript_sel.map(|(a, b)| a.min(b)).filter(|&i| i < words.len()).or_else(|| word_at(&words, app.session.playhead()));
    let Some(w) = at.and_then(|i| words.get(i)) else { return Vec::new() };
    let Some(time) = app.session.project.transcripts.get(&w.item).and_then(|t| t.words.get(w.index)).map(|x| x.start) else { return Vec::new() };
    vec![("source.open".into(), json!({"item": w.item.0})), ("source.setPlayhead".into(), json!({"time": time.0}))]
}

/// The Transcribe invitation, for a sequence or a clip without a transcript.
pub(super) fn empty_state(app: &mut FilmcraftApp, ui: &mut egui::Ui, rect: Rect, item: Option<ItemId>, out: &mut Asked) {
    let t = app.tokens;
    let c = rect.center();
    icons::paint(ui.painter(), Rect::from_center_size(c - vec2(0.0, 70.0), vec2(40.0, 40.0)), Icon::Captions, t.text_dim);
    let title = if item.is_some() { tl!("Transcribe clip") } else { tl!("Transcribe sequence") };
    ui.painter().text(c - vec2(0.0, 30.0), Align2::CENTER_CENTER, title, Tokens::semibold(16.0), t.text);
    let available = speech_available(app);
    let note = if available {
        tl!("Speech-to-text turns the dialogue into editable text.")
    } else {
        tl!("This build has no speech-to-text; import a transcript with transcript.set.")
    };
    ui.painter().text(c - vec2(0.0, 8.0), Align2::CENTER_CENTER, note, Tokens::ui(12.0), t.text_dim);
    let r = Rect::from_center_size(c + vec2(0.0, 26.0), vec2(200.0, 26.0));
    // without speech-to-text the button is shown disabled: it looked ready and a click did
    // nothing visible (the refusal only flashed in the status bar, #2402)
    let resp = ui.interact(r, egui::Id::unique("text.transcript.generate"), if available { Sense::click() } else { Sense::hover() });
    let fill = match (available, resp.hovered()) {
        (false, _) => t.separator,
        (true, true) => t.accent_hover,
        (true, false) => t.accent,
    };
    ui.painter().rect_filled(r, 13.0, fill);
    ui.painter().text(r.center(), Align2::CENTER_CENTER, tl!("Transcribe"), Tokens::semibold(12.0), if available { Color32::WHITE } else { t.text_dim });
    app.auto.add("text.transcript.generate", r, "Transcribe");
    if let Some(e) = app.auto.elements.last_mut() {
        e.enabled = Some(available);
    }
    if available && resp.clicked() {
        let p = item.map_or_else(|| json!({"sequence": true}), |i| json!({"items": [i.0]}));
        out.actions.push(("transcript.generate".into(), p));
    } else if !available {
        resp.on_hover_text(note);
    }
    // a transcript made elsewhere can come in for the clip
    if let Some(i) = item {
        let r = Rect::from_center_size(c + vec2(0.0, 60.0), vec2(200.0, 24.0));
        if text_button(app, ui, r, "text.transcript.importFile", tl!("Import transcript…"), true, false) {
            out.later.push(Later::Import(i));
        }
    }
}

/// Search, the filter and the tools; returns where the row under them starts.
pub(super) fn toolbar(app: &mut FilmcraftApp, ui: &mut egui::Ui, bar: Rect, st: &mut TranscriptUi, cx: &Shown, out: &mut Asked) -> f32 {
    let t = app.tokens;
    let sw = 170.0f32.min((bar.width() * 0.34).max(60.0)).min((bar.width() - 64.0).max(40.0));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(Rect::from_min_size(bar.min, vec2(sw, 24.0))));
    let before = app.ui.transcript_search.clone();
    let sresp = crate::widgets::search_field(&mut child, &mut app.ui.transcript_search, tl!("Search"), sw, &t);
    app.auto.add("text.transcript.search", sresp.rect, "Search transcript");
    if app.ui.transcript_search != before {
        // typing searches (text typed over with as much text too): the results bar lists what was found
        st.result = 0;
        st.filter = Filter::Text;
        st.reveal = true;
    } else if sresp.has_focus() && !cx.results.is_empty() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
        let step = if ui.input(|i| i.modifiers.shift) { -1 } else { 1 };
        step_result(st, cx, out, step);
    }
    let max_fw = (bar.width() - sw - 64.0).max(40.0);
    let fr = Rect::from_min_size(pos2(bar.min.x + sw + 8.0, bar.min.y + 1.0), vec2(112.0f32.min(max_fw), 22.0));
    let fresp = crate::widgets::dropdown_text(ui, fr, st.filter.label(), &t, egui::Id::unique("text-transcript-filter"));
    app.auto.add("text.transcript.filter", fr, "Filter");
    egui::Popup::menu(&fresp).show(|ui| {
        for f in Filter::ALL {
            let r = ui.selectable_label(st.filter == f, f.label());
            app.auto.add(&format!("text.transcript.filter.option.{}", f.id()), r.rect, f.label());
            if r.clicked() {
                if st.filter != f {
                    st.editing = None;
                }
                st.filter = f;
                st.result = 0;
                st.reveal = true;
            }
        }
    });
    tools(app, ui, bar, fr.max.x + 8.0, cx, out)
}

/// The tool buttons, from `x` on the toolbar's row, or on a row of their own when the panel is
/// narrow; returns where the row under them starts.
fn tools(app: &mut FilmcraftApp, ui: &mut egui::Ui, bar: Rect, x: f32, cx: &Shown, out: &mut Asked) -> f32 {
    let span = cx.span();
    let any = span.is_some();
    let split_at = span.map(|s| s.0).filter(|a| !cx.content.paragraphs.iter().any(|p| p.start == *a));
    let joinable = span.is_some_and(|(a, b)| cx.para_of(a) != cx.para_of(b));
    let mut tools: Vec<(Icon, &str, &str, bool)> = vec![
        (Icon::Razor, "text.transcript.split", tl!("Split the paragraph at the selected word"), split_at.is_some()),
        (Icon::Link, "text.transcript.merge", tl!("Join the selected paragraphs"), joinable),
        (Icon::Pen, "text.transcript.edit", tl!("Correct text (double-click a paragraph)"), any),
    ];
    if cx.item.is_some() {
        tools.push((Icon::Insert, "text.transcript.insert", tl!("Insert the selected text into the sequence"), any));
        tools.push((Icon::Overwrite, "text.transcript.overwrite", tl!("Overwrite the sequence with the selected text"), any));
    } else {
        tools.push((Icon::Lift, "text.transcript.lift", tl!("Lift selected text"), any));
        tools.push((Icon::Extract, "text.transcript.extract", tl!("Extract selected text"), any));
        tools.push((Icon::Captions, "text.transcript.createCaptions", tl!("Create captions"), true));
    }
    let (mut x, mut y, mut end, mut bottom) = (x, bar.min.y, bar.max.x - 56.0, bar.max.y);
    if x + tools.len() as f32 * 28.0 > end {
        (x, y, end) = (bar.min.x, bar.max.y + 2.0, bar.max.x);
        bottom = y + 24.0;
    }
    for (icon, id, label, enabled) in tools {
        let r = Rect::from_min_size(pos2(x, y), vec2(24.0, 24.0));
        if r.max.x > end {
            break;
        }
        if tool_button(app, ui, r, icon, id, label, enabled) {
            tool(id, cx, split_at, out);
        }
        x += 28.0;
    }
    bottom + 4.0
}

/// A tool button was pressed.
fn tool(id: &str, cx: &Shown, split_at: Option<usize>, out: &mut Asked) {
    let range = cx.span().map(|(a, b)| json!({"from": a, "to": b})).unwrap_or_default();
    match id {
        "text.transcript.split" => out.actions.push(("transcript.splitParagraph".into(), cx.with_item(json!({"at": split_at})))),
        "text.transcript.merge" => out.actions.push(("transcript.mergeParagraphs".into(), cx.with_item(range))),
        "text.transcript.edit" => out.start_edit = cx.span().map(|s| s.0),
        "text.transcript.insert" | "text.transcript.overwrite" => {
            // the keys move the selection, not the Source marks: the selected words are marked
            // first, and the edit runs only when that worked (see `run`)
            if let Some((a, b)) = cx.span() {
                out.actions.push(select_command(cx.view, a, b));
            }
            out.actions.push((id.replacen("text.transcript.", "source.", 1), json!({})));
        }
        "text.transcript.lift" | "text.transcript.extract" => {
            out.post_sel = Some(None);
            out.actions.push((id.replacen("text.", "", 1), range));
        }
        _ => out.actions.push(("transcript.createCaptions".into(), json!({}))),
    }
}

/// Export, at the right of the toolbar.
pub(super) fn export_menu(app: &mut FilmcraftApp, ui: &mut egui::Ui, bar: Rect, cx: &Shown, out: &mut Asked) {
    let t = app.tokens;
    let er = Rect::from_min_size(pos2(bar.max.x - 52.0, bar.min.y), vec2(24.0, 24.0));
    let eresp = ui.interact(er, egui::Id::unique("text-transcript-export"), Sense::click());
    if eresp.hovered() {
        ui.painter().rect_filled(er, 3.0, t.hover);
    }
    icons::paint(ui.painter(), er.shrink(5.0), Icon::Export, t.icon);
    app.auto.add("text.transcript.exportFile", er, "Export transcript");
    egui::Popup::menu(&eresp.on_hover_text(tl!("Export transcript"))).show(|ui| {
        for (ext, label) in [("json", tl!("Export transcript (JSON)…")), ("txt", tl!("Export to text file…")), ("csv", tl!("Export to CSV file…"))] {
            let r = ui.button(label);
            app.auto.add(&format!("text.transcript.exportFile.{ext}"), r.rect, label);
            if r.clicked() {
                out.later.push(Later::Export(ext, cx.item));
                ui.close();
            }
        }
    });
}

/// The "…" menu: transcribe again, files, what to show, search settings, remove all.
pub(super) fn options_menu(app: &mut FilmcraftApp, ui: &mut egui::Ui, bar: Rect, st: &mut TranscriptUi, cx: &Shown, out: &mut Asked) {
    let t = app.tokens;
    let mr = Rect::from_min_size(pos2(bar.max.x - 24.0, bar.min.y), vec2(24.0, 24.0));
    let mresp = ui.interact(mr, egui::Id::unique("text-transcript-menu"), Sense::click());
    if mresp.hovered() {
        ui.painter().rect_filled(mr, 3.0, t.hover);
    }
    icons::paint(ui.painter(), mr.shrink(5.0), Icon::Hamburger, t.icon);
    app.auto.add("text.transcript.menu", mr, "Transcript options");
    egui::Popup::menu(&mresp.on_hover_text(tl!("Transcript options"))).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(230.0);
        menu_transcribe(app, ui, st, cx, out);
        ui.separator();
        menu_files(app, ui, cx, out);
        ui.separator();
        menu_show(app, ui, st);
        if cx.item.is_none() {
            ui.separator();
            menu_remove_all(app, ui, st, cx, out);
        }
    });
}

fn menu_transcribe(app: &mut FilmcraftApp, ui: &mut egui::Ui, st: &mut TranscriptUi, cx: &Shown, out: &mut Asked) {
    let t = app.tokens;
    ui.label(egui::RichText::new(tl!("Re-transcribe")).size(11.0).color(t.text_dim));
    ui.horizontal(|ui| {
        ui.label(tl!("Language"));
        ui.add(egui::TextEdit::singleline(&mut st.language).hint_text(tl!("from Settings")).desired_width(90.0));
    });
    ui.checkbox(&mut st.separate_speakers, tl!("Separate speakers"));
    let label = if cx.item.is_some() { tl!("Re-transcribe clip") } else { tl!("Re-transcribe sequence") };
    let r = ui.add_enabled(speech_available(app), egui::Button::new(label));
    app.auto.add("text.transcript.menu.transcribe", r.rect, label);
    if r.clicked() {
        let mut p = json!({"diarize": st.separate_speakers});
        if let Some(i) = cx.item {
            p["items"] = json!([i.0]);
        } else {
            p["sequence"] = json!(true);
        }
        if !st.language.trim().is_empty() {
            p["language"] = json!(st.language.trim());
        }
        out.actions.push(("transcript.generate".into(), p));
        ui.close();
    }
    let can_align = filmcraft_engine::transcript::aligner_available();
    let align_label = tl!("Re-align word timings");
    let ar = ui
        .add_enabled(can_align, egui::Button::new(align_label))
        .on_disabled_hover_text(tl!("Install an aligner model or set FILMCRAFT_ALIGNER to re-time words"));
    app.auto.add("text.transcript.menu.align", ar.rect, align_label);
    if ar.clicked() {
        let p = match cx.item {
            Some(i) => json!({"items": [i.0]}),
            None => json!({"sequence": true}),
        };
        out.actions.push(("transcript.align".into(), p));
        ui.close();
    }
}

fn menu_files(app: &mut FilmcraftApp, ui: &mut egui::Ui, cx: &Shown, out: &mut Asked) {
    for (id, label, make) in [
        ("text.transcript.menu.import", tl!("Import transcript…"), Later::Import as fn(ItemId) -> Later),
        ("text.transcript.menu.merge", tl!("Merge with corrected transcript (txt)…"), Later::Merge as fn(ItemId) -> Later),
    ] {
        let r = ui
            .add_enabled(cx.one_item.is_some(), egui::Button::new(label))
            .on_disabled_hover_text(tl!("Open the clip in the Source monitor and use the source transcript"));
        app.auto.add(id, r.rect, label);
        if let (true, Some(i)) = (r.clicked(), cx.one_item) {
            out.later.push(make(i));
            ui.close();
        }
    }
}

fn menu_show(app: &mut FilmcraftApp, ui: &mut egui::Ui, st: &mut TranscriptUi) {
    let t = app.tokens;
    ui.label(egui::RichText::new(tl!("Show")).size(11.0).color(t.text_dim));
    for (id, label, value) in [
        ("pauses", tl!("Pauses"), &mut st.show_pauses),
        ("fillers", tl!("Filler words"), &mut st.show_fillers),
        ("lowConfidence", tl!("Low-confidence words"), &mut st.show_low_confidence),
        ("markers", tl!("Markers"), &mut st.show_markers),
        ("autoScroll", tl!("Follow the playhead"), &mut st.auto_scroll),
    ] {
        let r = ui.checkbox(value, label);
        app.auto.add(&format!("text.transcript.menu.{id}"), r.rect, label);
    }
    ui.horizontal(|ui| {
        ui.label(tl!("Minimum pause"));
        ui.add(crate::widgets::number_drag(&mut st.min_pause).range(0.1..=10.0).speed(0.05).suffix(" s"));
    });
    ui.separator();
    ui.label(egui::RichText::new(tl!("Search")).size(11.0).color(t.text_dim));
    ui.checkbox(&mut st.whole_word, tl!("Whole words only"));
    ui.checkbox(&mut st.match_case, tl!("Match capitals"));
}

fn menu_remove_all(app: &mut FilmcraftApp, ui: &mut egui::Ui, st: &TranscriptUi, cx: &Shown, out: &mut Asked) {
    let keep = pause_keep_seconds(st.min_pause);
    for (id, label, cmd, p) in [
        ("removePauses", tl!("Remove all pauses"), "transcript.removePauses", json!({"minSeconds": st.min_pause, "keepSeconds": keep, "mode": cx.mode})),
        ("removeFillers", tl!("Remove all filler words"), "transcript.removeFillers", json!({"mode": cx.mode})),
    ] {
        let r = ui.button(label);
        app.auto.add(&format!("text.transcript.menu.{id}"), r.rect, label);
        if r.clicked() {
            out.actions.push((cmd.into(), p));
            ui.close();
        }
    }
}

/// The buttons of the results bar, laid out from the left; one that would run into the result
/// count is left out.
struct Row {
    rb: Rect,
    x: f32,
}

impl Row {
    fn next(&mut self, w: f32) -> Option<Rect> {
        let r = Rect::from_min_size(pos2(self.x, self.rb.min.y), vec2(w, 22.0));
        self.x += w + 6.0;
        (r.max.x <= self.rb.max.x - 154.0).then_some(r)
    }
}

/// What the filter found and what to do with it; returns where the row under it starts.
pub(super) fn results_bar(app: &mut FilmcraftApp, ui: &mut egui::Ui, rb: Rect, st: &mut TranscriptUi, cx: &Shown, out: &mut Asked) -> f32 {
    let mut row = Row { rb, x: rb.min.x };
    match st.filter {
        Filter::Text => {
            if let Some(r) = row.next(70.0)
                && text_button(app, ui, r, "text.transcript.replaceToggle", tl!("Replace"), true, st.replace_open)
            {
                st.replace_open = !st.replace_open;
            }
        }
        Filter::Speakers => speaker_filter(app, ui, rb, st, cx),
        _ => {}
    }
    if !matches!(st.filter, Filter::Speakers | Filter::Sections) && cx.item.is_none() {
        delete_buttons(app, ui, &mut row, st, cx, out);
    }
    result_steps(app, ui, rb, st, cx, out);
    let mut top = rb.max.y + 4.0;
    if st.filter == Filter::Text && st.replace_open {
        replace_row(app, ui, Rect::from_min_size(pos2(rb.min.x, top), vec2(rb.width(), 24.0)), st, cx, out);
        top += 28.0;
    }
    top
}

/// The Speakers filter's choice of speaker.
fn speaker_filter(app: &mut FilmcraftApp, ui: &mut egui::Ui, rb: Rect, st: &mut TranscriptUi, cx: &Shown) {
    let t = app.tokens;
    let r = Rect::from_min_size(rb.min, vec2(150.0f32.min((rb.width() - 154.0).max(60.0)), 22.0));
    let name = st.speaker.clone().unwrap_or_else(|| tl!("Select a speaker").to_string());
    let resp = crate::widgets::dropdown_text(ui, r, &name, &t, egui::Id::unique("text-transcript-speaker-filter"));
    app.auto.add("text.transcript.speakerFilter", r, "Speaker");
    egui::Popup::menu(&resp).show(|ui| {
        for s in &cx.content.speakers {
            let r = ui.selectable_label(st.speaker.as_ref() == Some(s), s);
            app.auto.add(&format!("text.transcript.speakerFilter.option.{s}"), r.rect, s);
            if r.clicked() {
                st.editing = None;
                st.speaker = Some(s.clone());
                st.result = 0;
                st.reveal = true;
            }
        }
    });
}

/// Delete the current result, delete them all, and whether a delete extracts or lifts.
fn delete_buttons(app: &mut FilmcraftApp, ui: &mut egui::Ui, row: &mut Row, st: &mut TranscriptUi, cx: &Shown, out: &mut Asked) {
    let has = cx.current.is_some();
    let keep = pause_keep_seconds(st.min_pause);
    if let Some(r) = row.next(62.0)
        && text_button(app, ui, r, "text.transcript.delete", tl!("Delete"), has, false)
        && let Some((a, b)) = cx.current
    {
        out.actions.push(match st.filter {
            Filter::Pauses => ("transcript.removePauses".into(), json!({"minSeconds": st.min_pause, "keepSeconds": keep, "after": [a], "mode": cx.mode})),
            Filter::Fillers => ("transcript.removeFillers".into(), json!({"at": [a], "mode": cx.mode})),
            _ => (format!("transcript.{}", cx.mode), json!({"from": a, "to": b})),
        });
        out.post_sel = Some(None);
        st.reveal = true;
    }
    if let Some(r) = row.next(78.0)
        && text_button(app, ui, r, "text.transcript.deleteAll", tl!("Delete all"), has, false)
    {
        out.actions.push(match st.filter {
            Filter::Pauses => ("transcript.removePauses".into(), json!({"minSeconds": st.min_pause, "keepSeconds": keep, "mode": cx.mode})),
            Filter::Text => {
                ("transcript.removeMatches".into(), json!({"query": cx.query, "wholeWord": st.whole_word, "matchCase": st.match_case, "mode": cx.mode}))
            }
            _ => ("transcript.removeFillers".into(), json!({"mode": cx.mode})),
        });
        out.post_sel = Some(None);
        st.reveal = true;
    }
    if let Some(r) = row.next(64.0)
        && text_button(app, ui, r, "text.transcript.deleteMode", if st.lift { tl!("Lift") } else { tl!("Extract") }, true, false)
    {
        st.lift = !st.lift;
    }
}

/// Step to the next or previous result, scroll it into view, and move the playhead there.
fn step_result(st: &mut TranscriptUi, cx: &Shown, out: &mut Asked, step: i64) {
    if cx.results.is_empty() {
        return;
    }
    st.result = (st.result as i64 + step).rem_euclid(cx.results.len() as i64) as usize;
    if let Some(&(i, _)) = cx.results.get(st.result) {
        st.scroll_to = Some(i);
        let at = if st.filter == Filter::Pauses { cx.pauses.get(st.result).map_or(cx.content.words[i].end, |p| p.start) } else { cx.content.words[i].start };
        out.actions.push(cx.go(at));
        if let Some(x) = cx.sections.get(st.result).filter(|_| st.filter == Filter::Sections) {
            select_section(cx, x, out);
        }
    }
}

/// The result count and the arrows, at the right of the results bar.
fn result_steps(app: &mut FilmcraftApp, ui: &mut egui::Ui, rb: Rect, st: &mut TranscriptUi, cx: &Shown, out: &mut Asked) {
    let t = app.tokens;
    let count = match (cx.results.is_empty(), st.filter) {
        (true, Filter::Sections) => tl!("No sections").to_string(),
        (true, _) => tl!("No results").to_string(),
        (false, Filter::Sections) => tlf!("Section {i} of {n}", i = st.result + 1, n = cx.results.len()),
        (false, _) => tlf!("{i}/{n} results", i = st.result + 1, n = cx.results.len()),
    };
    ui.painter().text(pos2(rb.max.x - 56.0, rb.center().y), Align2::RIGHT_CENTER, &count, Tokens::ui(11.5), t.text_dim);
    app.auto.add("text.transcript.results", Rect::from_min_max(pos2(rb.max.x - 150.0, rb.min.y), pos2(rb.max.x - 56.0, rb.max.y)), &count);
    for (dx, icon, id, label, step) in [
        (
            -50.0,
            Icon::StepBack,
            "text.transcript.prevResult",
            if st.filter == Filter::Sections { tl!("Previous section") } else { tl!("Previous result") },
            -1i64,
        ),
        (-24.0, Icon::StepFwd, "text.transcript.nextResult", if st.filter == Filter::Sections { tl!("Next section") } else { tl!("Next result") }, 1i64),
    ] {
        let r = Rect::from_min_size(pos2(rb.max.x + dx, rb.min.y - 1.0), vec2(24.0, 24.0));
        if tool_button(app, ui, r, icon, id, label, !cx.results.is_empty()) {
            step_result(st, cx, out, step);
        }
    }
}

/// "Replace with", Replace all and Replace, under the results bar.
fn replace_row(app: &mut FilmcraftApp, ui: &mut egui::Ui, rr: Rect, st: &mut TranscriptUi, cx: &Shown, out: &mut Asked) {
    let t = app.tokens;
    let has = cx.current.is_some();
    let show_label = rr.width() >= 280.0;
    let field_left = if show_label {
        ui.painter().text(pos2(rr.min.x, rr.center().y), Align2::LEFT_CENTER, tl!("Replace with:"), Tokens::ui(11.5), t.text_dim);
        rr.min.x + 84.0
    } else {
        rr.min.x
    };
    let all_w = 88.0;
    let one_w = 76.0;
    let buttons_left = (rr.max.x - all_w - one_w - 6.0).max(field_left + 40.0);
    let field = Rect::from_min_max(pos2(field_left, rr.min.y + 1.0), pos2((buttons_left - 6.0).max(field_left + 32.0), rr.max.y - 1.0));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(field));
    let resp = child.add(egui::TextEdit::singleline(&mut st.replace_with).desired_width(field.width()).font(Tokens::ui(12.0)));
    app.auto.add("text.transcript.replaceWith", resp.rect, "Replace with");
    let params = |extra: Value| {
        let mut p = cx.with_item(json!({"query": cx.query, "with": st.replace_with, "wholeWord": st.whole_word, "matchCase": st.match_case}));
        if let (Some(p), Some(e)) = (p.as_object_mut(), extra.as_object()) {
            p.extend(e.clone());
        }
        p
    };
    let enter_all = resp.has_focus() && has && ui.input(|i| i.key_pressed(egui::Key::Enter) && i.modifiers.shift);
    let enter_one = resp.has_focus() && has && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift);
    let all = Rect::from_min_size(pos2(buttons_left, rr.min.y + 1.0), vec2(all_w, 22.0));
    if text_button(app, ui, all, "text.transcript.replaceAll", tl!("Replace all"), has, false) || enter_all {
        out.actions.push(("transcript.replace".into(), params(json!({"all": true}))));
    }
    let one = Rect::from_min_size(pos2(all.max.x + 6.0, rr.min.y + 1.0), vec2(one_w, 22.0));
    if text_button(app, ui, one, "text.transcript.replace", tl!("Replace"), has, false) || enter_one {
        out.actions.push(("transcript.replace".into(), params(json!({"index": st.result}))));
        // Advance past a self-matching replacement (e.g. replacing "foo" with "foobar") so
        // repeated clicks progress instead of looping on the same occurrence.
        if !cx.query.is_empty() && st.replace_with.to_lowercase().contains(&cx.query.trim().to_lowercase()) && cx.results.len() > 1 {
            st.result = (st.result + 1) % cx.results.len();
        }
        st.reveal = true;
    }
}
