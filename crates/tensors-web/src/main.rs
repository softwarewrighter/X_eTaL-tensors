//! X_eTaL-tensors' live site (docs/plan.md T15): pick a demo, edit it,
//! read it drawn as X_eTaL shows it as you type, Check its types (an
//! error marked at its line and column), Run it in the browser on
//! X_eTaL's own engine (tensors-play), and compare an unedited demo's
//! output with the one its test recorded. The route
//! (`#demo-07-tensor-contraction`) is the static site's page name, so a
//! static page links to its live version; an edited program rides in
//! the hash (`#ROUTE&src=...`), so a link shares it; `?run` runs the
//! program as soon as it opens, `?check` checks it.

use gloo_timers::callback::Timeout;
use tensors_play::{
    Output, check, decorated_lines, demo, demos, error_at, from_route, hash, header, offset, parse_hash, route, title,
};
use wasm_bindgen::JsCast;
use wasm_bindgen::closure::Closure;
use web_sys::HtmlTextAreaElement;
use yew::prelude::*;

fn main() {
    console_error_panic_hook::set_once();
    yew::Renderer::<App>::new().render();
}

/// The demo the URL names (or the first) and its text: the edited text
/// the URL carries, or the demo's own.
fn routed() -> (&'static str, String) {
    let h = web_sys::window().and_then(|w| w.location().hash().ok()).unwrap_or_default();
    let (r, edit) = parse_hash(&h);
    let name = from_route(&r).unwrap_or_else(|| demos()[0]);
    let text = edit.unwrap_or_else(|| demo(name).map(|(s, _)| s.to_string()).unwrap_or_default());
    (name, text)
}

/// Put the hash in the URL without a history entry or a hashchange.
fn set_hash(h: &str) {
    if let Some(history) = web_sys::window().and_then(|w| w.history().ok()) {
        let _ = history.replace_state_with_url(&wasm_bindgen::JsValue::NULL, "", Some(h));
    }
}

#[derive(Clone, PartialEq)]
enum Ran {
    Not,
    Running,
    /// The output, and whether the program run was the demo as written.
    Done(Output, bool),
    /// Check's answer: each top-level item's type, or the error.
    Checked(Vec<String>),
}

#[function_component(App)]
fn app() -> Html {
    let state = use_state(routed);
    let ran = use_state(|| Ran::Not);
    let area = use_node_ref();
    {
        // Back and forward, and links: follow the URL's #route.
        let state = state.clone();
        let ran = ran.clone();
        use_effect_with((), move |_| {
            let on_hash = Closure::<dyn Fn()>::new(move || {
                state.set(routed());
                ran.set(Ran::Not);
            });
            if let Some(w) = web_sys::window() {
                let _ = w.add_event_listener_with_callback("hashchange", on_hash.as_ref().unchecked_ref());
            }
            on_hash.forget();
        });
    }
    let (name, text) = (*state).clone();
    let (src, recorded) = demo(name).unwrap_or(("", ""));
    let edited = text != src;
    let start = {
        let ran = ran.clone();
        move |text: String| {
            ran.set(Ran::Running);
            let ran = ran.clone();
            let original = text == src;
            // Let the page show "Running" before the program takes the thread.
            Timeout::new(20, move || ran.set(Ran::Done(tensors_play::run(&text), original))).forget();
        }
    };
    {
        // `?run` (the static pages' "Run it live" links): run on opening;
        // `?check`: check on opening.
        let start = start.clone();
        let ran = ran.clone();
        let text = text.clone();
        use_effect_with(name, move |_| {
            let search = web_sys::window().and_then(|w| w.location().search().ok()).unwrap_or_default();
            if tensors_play::runs_on_open(&search) {
                start(text);
            } else if tensors_play::checks_on_open(&search) {
                ran.set(Ran::Checked(check(&text)));
            }
        });
    }
    let (t, desc) = header(src);
    let run = {
        let text = text.clone();
        Callback::from(move |_| start(text.clone()))
    };
    let check_it = {
        let ran = ran.clone();
        let text = text.clone();
        Callback::from(move |_| ran.set(Ran::Checked(check(&text))))
    };
    let reset = {
        let state = state.clone();
        let ran = ran.clone();
        Callback::from(move |_| {
            set_hash(&hash(&route(name), None));
            state.set((name, src.to_string()));
            ran.set(Ran::Not);
        })
    };
    let input = {
        let state = state.clone();
        let ran = ran.clone();
        Callback::from(move |e: InputEvent| {
            let a: HtmlTextAreaElement = e.target_unchecked_into();
            let v = a.value();
            set_hash(&hash(&route(name), (v != src).then_some(v.as_str())));
            if matches!(*ran, Ran::Checked(_)) {
                ran.set(Ran::Not);
            }
            state.set((name, v));
        })
    };
    let error = match &*ran {
        Ran::Checked(c) => error_at(c),
        _ => None,
    };
    let show_error = {
        let area = area.clone();
        let text = text.clone();
        Callback::from(move |_| {
            if let (Some(a), Some(e)) = (area.cast::<HtmlTextAreaElement>(), error) {
                let from = offset(&text, e.line, e.column);
                let to = offset(&text, e.line, e.column + e.width);
                let _ = a.focus();
                let _ = a.set_selection_range(from as u32, to as u32);
            }
        })
    };
    let list = |numbered: bool| -> Html {
        demos()
            .into_iter()
            .filter(|n| numbered != n.contains('/'))
            .map(|n| {
                let class = if n == name { "current" } else { "" };
                html! { <li><a class={class} href={hash(&route(n), None)}>{ title(n) }</a></li> }
            })
            .collect()
    };
    let output = match &*ran {
        Ran::Not => html! { <p class="hint">{ "Check shows each item's type; Run, what the program prints, here in your browser." }</p> },
        Ran::Running => html! { <p class="hint">{ "Running..." }</p> },
        Ran::Checked(c) => match error {
            Some(e) => html! {
                <>
                <p class="differs">{ format!("An error at line {}, column {}: ", e.line, e.column) }
                    <button class="small" onclick={show_error}>{ "Show it in the program" }</button></p>
                <pre class="out err">{ c.join("\n") }</pre>
                </>
            },
            None => html! {
                <>
                <p class="same-type">{ "It checks. Each top-level item's type:" }</p>
                <pre class="out">{ c.join("\n") }</pre>
                </>
            },
        },
        Ran::Done(o, original) => {
            let same = o.err.is_empty() && o.out == recorded;
            html! {
                <>
                <pre class="out">{ &o.out }<span class="err">{ &o.err }</span></pre>
                if *original {
                    <p class={if same { "same" } else { "differs" }}>{
                        if same { "The same as the output its test recorded." } else { "This differs from the output its test recorded." }
                    }</p>
                } else {
                    <p class="hint">{ "Your edited program's output." }</p>
                }
                </>
            }
        }
    };
    let lines = decorated_lines(&text);
    let rows = (lines.len() + 1).max(4).to_string();
    let drawn: Html = lines
        .into_iter()
        .enumerate()
        .map(|(i, l)| {
            let class = if error.is_some_and(|e| e.line == i + 1) { "line error" } else { "line" };
            html! { <div class={class}>{ Html::from_html_unchecked(AttrValue::from(l)) }{ "\n" }</div> }
        })
        .collect();
    let running = *ran == Ran::Running;
    html! {
        <div class="app">
            <nav>
                <a class="home" href="../index.html">{ "X_eTaL tensors" }</a>
                <h2>{ "From scalars to transformers" }</h2>
                <ol>{ list(true) }</ol>
                <h2>{ "The libraries' demos" }</h2>
                <ul>{ list(false) }</ul>
            </nav>
            <main>
                <h1>{ if t.is_empty() { title(name) } else { t } }</h1>
                <p>{ desc }</p>
                <div class="pair">
                    <section>
                        <h3>{ "Program, as typed" }{ if edited { " (edited)" } else { "" } }</h3>
                        <textarea ref={area} value={text.clone()} oninput={input} rows={rows}
                            spellcheck="false" autocomplete="off" aria-label="the program, as typed"/>
                    </section>
                    <section>
                        <h3>{ "As X_eTaL draws it" }</h3>
                        <pre class="src">{ drawn }</pre>
                    </section>
                </div>
                <p class="buttons">
                    <button onclick={check_it} disabled={running}>{ "Check" }</button>
                    <button onclick={run} disabled={running}>{ "Run" }</button>
                    <button class="plain" onclick={reset} disabled={!edited || running}>{ "Reset" }</button>
                    <span class="hint">{ if edited { "Your edits are in the address: copy it to share them." } else { "Edit the program; the address keeps your edits." } }</span>
                </p>
                <section class="result">{ output }</section>
                <details><summary>{ "The output its test recorded" }</summary><pre>{ recorded }</pre></details>
                <p class="static"><a href={format!("../{}.html", route(name))}>{ "The static page" }</a>
                    { " -- library names in the drawn program link to their definitions." }</p>
            </main>
        </div>
    }
}
