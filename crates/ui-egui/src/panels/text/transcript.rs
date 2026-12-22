//! Shared transcript helpers for the Text panel (the tab itself is [`crate::panels::transcript`]).

use craft::theme::variant::Tone;
use craft::ui::contract::Politeness;
use craft::ui::contract::{Props as _, Show as _};
use craft::ui::display::Progress;
use craft::ui::notices::{Notice, NoticeAction, NoticeLayout};
use serde_json::json;

use crate::FilmcraftApp;

/// Whether speech generation is available, including a held availability value.
pub(crate) fn filmcraft_speech_available(app: &FilmcraftApp) -> bool {
    app.holds.speech_available.unwrap_or_else(|| app.session.transcriber.is_some() || filmcraft_engine::transcript::speech_available())
}

/// A transcription running in the background: what it is doing, how far it is, and Cancel. Automation ids:
/// `text.transcribing` (the notice; its label says what it is doing), `text.transcribing.progress`,
/// `text.transcribing.cancel`.
pub(crate) fn transcribing(app: &mut FilmcraftApp, ui: &mut egui::Ui, id: u64) {
    use std::sync::atomic::Ordering;
    let Some(job) = app.session.jobs.iter().find(|j| j.id == id) else { return };
    let (done, total) = (job.progress.done.load(Ordering::Relaxed), job.progress.total.load(Ordering::Relaxed));
    let status = match app.session.transcribe_jobs.iter().find(|pending| pending.job == id).and_then(|pending| pending.stage()) {
        None => tl!("Loading the speech model").to_owned(),
        Some((name, step)) if step == "reading the audio" => tlf!("Reading the audio of {name}", name),
        Some((name, step)) => {
            let action = match step.as_str() {
                "Analysing audio" => tl!("Analysing audio"),
                "Labelling speakers" => tl!("Labelling speakers"),
                "Aligning words" => tl!("Aligning words"),
                "Done" => tl!("Done"),
                "Transcribing" => tl!("Transcribing"),
                other => other,
            };
            if let Some(percent) = step.strip_prefix("Transcribing ").and_then(|s| s.strip_suffix('%')) {
                tlf!("{name}: Transcribing {percent}%", name, percent)
            } else {
                tlf!("{name}: {action}", name, action)
            }
        }
    };
    let stopping = job.progress.cancel.load(Ordering::Relaxed);
    let fraction = if total > 0 { (done as f32 / total as f32).clamp(0.0, 1.0) } else { 0.0 };
    let shown = Notice::new(Tone::Neutral, status)
        .layout(NoticeLayout::Inline)
        .title(tl!("Transcribing…"))
        // what it is doing changes away from focus: screen readers hear it
        .announce(Politeness::Polite)
        .content(Progress::new(fraction).automation_key("text.transcribing.progress"), |_| {})
        .action(NoticeAction::new(if stopping { tl!("Stopping…") } else { tl!("Cancel") }).enabled(!stopping).part("cancel"))
        .automation_key("text.transcribing")
        .show(ui);
    if shown.action == Some(0) {
        super::run(app, ui, vec![("jobs.cancel".into(), json!({"job": id}))]);
    }
    // the progress moves without input: keep drawing while it runs
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
}
