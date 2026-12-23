//! X_eTaL-tensors' live site (docs/plan.md T15): pick a demo, edit it,
//! read it drawn as X_eTaL shows it as you type, Check its types (an
//! error marked at its line and column), Run it in the browser on
//! X_eTaL's own engine (tensors-play), and compare an unedited demo's
//! output with the one its test recorded. The route
//! (`#demo-07-tensor-contraction`) is the static site's page name, so a
//! static page links to its live version; an edited program rides in
//! the hash (`#ROUTE&src=...`), so a link shares it; `?run` runs the
//! program as soon as it opens, `?check` checks it, `?notebook` opens it
//! as a notebook: each statement with its output, each binding's shape,
//! rank, elements and bytes beside them, and Step to go one at a time.
//! The interactive pages: `#playground`, the tensor playground
//! (playground.rs); `#rgb`, RGB images as tensors (rgb.rs);
//! `#operations`, the operations table (operations.rs); `#convolution`,
//! the convolution explorer (convolution.rs); `#network`, a network as
//! tensor shapes (network.rs); `#attention`, the transformer microscope
//! (attention.rs); `#lora`, LoRA's parameters (lora.rs); `#memory`, the
//! memory calculator (memory.rs).

mod attention;
mod controls;
mod convolution;
mod lora;
mod memory;
mod network;
mod operations;
mod playground;
mod rgb;

use gloo_timers::callback::Timeout;
use tensors_play::{
    Notebook, Output, decorated_lines, decorated_lines_with, demo, demos, error_at, from_route, hash, header,
    notebook, offset, parse_hash, route, title, uses,
    hash as hash_of,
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
    let (r, edit) = parse_hash(&current_hash());
    let name = from_route(&r).unwrap_or_else(|| demos()[0]);
    let text = edit.unwrap_or_else(|| demo(name).map(|(s, _)| s.to_string()).unwrap_or_default());
    (name, text)
}

/// The URL's hash, `#...`.
fn current_hash() -> String {
    web_sys::window().and_then(|w| w.location().hash().ok()).unwrap_or_default()
}

/// A program drawn as X_eTaL draws it, a line per line, its library
/// names linked to their source pages: the interactive pages' "the
/// program the controls wrote".
fn program_view(src: &str) -> Html {
    let lines: Html = decorated_lines(src)
        .into_iter()
        .map(|l| html! { <div class="line">{ Html::from_html_unchecked(AttrValue::from(l)) }{ "\n" }</div> })
        .collect();
    html! { <pre class="src">{ lines }</pre> }
}

/// An interactive page: its route, its title, whether a hash names it,
/// and the page itself, keyed by the hash (a new hash opens it afresh).
struct Page {
    route: &'static str,
    title: &'static str,
    is: fn(&str) -> bool,
    view: fn(String) -> Html,
}

/// The interactive pages, in the nav's order.
const PAGES: [Page; 8] = [
    Page { route: playground::ROUTE, title: "Tensor playground", is: playground::is_route, view: |k| html! { <playground::Playground key={k} /> } },
    Page { route: rgb::ROUTE, title: "RGB images", is: rgb::is_route, view: |k| html! { <rgb::Rgb key={k} /> } },
    Page { route: operations::ROUTE, title: "Tensor operations", is: operations::is_route, view: |k| html! { <operations::Operations key={k} /> } },
    Page { route: convolution::ROUTE, title: "Convolution explorer", is: convolution::is_route, view: |k| html! { <convolution::Convolution key={k} /> } },
    Page { route: network::ROUTE, title: "A network as tensor shapes", is: network::is_route, view: |k| html! { <network::Network key={k} /> } },
    Page { route: attention::ROUTE, title: "Transformer microscope", is: attention::is_route, view: |k| html! { <attention::Attention key={k} /> } },
    Page { route: lora::ROUTE, title: "LoRA's parameters", is: lora::is_route, view: |k| html! { <lora::Lora key={k} /> } },
    Page { route: memory::ROUTE, title: "Memory calculator", is: memory::is_route, view: |k| html! { <memory::Memory key={k} /> } },
];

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
    /// The program as a notebook, its first `usize` cells shown.
    Notebook(Book, usize),
}

/// A notebook, and what the shape analyzer knows of each binding before
/// the run (crates/shape-analyzer): shown for the statements not run yet.
#[derive(Clone, PartialEq)]
struct Book {
    run: Notebook,
    before: Vec<shape_analyzer::Row>,
}

impl std::ops::Deref for Book {
    type Target = Notebook;
    fn deref(&self) -> &Notebook {
        &self.run
    }
}

/// `text` as a notebook, with the analyzer's shapes (none when it does
/// not check).
fn book(text: &str) -> Book {
    let before = shape_analyzer::read(text).map(|r| shape_analyzer::inspect(&r, text, false)).unwrap_or_default();
    Book { run: notebook(text), before }
}

/// Check: X_eTaL's, then the shape errors found before the run, each
/// reported at its call as a type error is.
fn check(text: &str) -> Vec<String> {
    shape_analyzer::check(text)
}

/// The page: the list of demos beside the demo or the playground the
/// URL's hash names. A new hash (a link, back or forward) opens it
/// afresh; edits and controls change the hash without a hashchange.
#[function_component(App)]
fn app() -> Html {
    let hash = use_state(current_hash);
    {
        let hash = hash.clone();
        use_effect_with((), move |_| {
            let on_hash = Closure::<dyn Fn()>::new(move || hash.set(current_hash()));
            if let Some(w) = web_sys::window() {
                let _ = w.add_event_listener_with_callback("hashchange", on_hash.as_ref().unchecked_ref());
            }
            on_hash.forget();
        });
    }
    let page = PAGES.iter().position(|p| (p.is)(&hash));
    let name = page.is_none().then(|| from_route(&parse_hash(&hash).0).unwrap_or_else(|| demos()[0]));
    let list = |numbered: bool| -> Html {
        demos()
            .into_iter()
            .filter(|n| numbered != n.contains('/'))
            .map(|n| {
                let class = if Some(n) == name { "current" } else { "" };
                html! { <li><a class={class} href={hash_of(&route(n), None)}>{ title(n) }</a></li> }
            })
            .collect()
    };
    let key = (*hash).clone();
    html! {
        <div class="app">
            <nav>
                <a class="home" href="../index.html">{ "X_eTaL tensors" }</a>
                <h2>{ "Interactive" }</h2>
                <ul>{ for PAGES.iter().enumerate().map(|(i, p)| html! {
                    <li><a class={if page == Some(i) { "current" } else { "" }} href={format!("#{}", p.route)}>{ p.title }</a></li>
                }) }</ul>
                <h2>{ "From scalars to transformers" }</h2>
                <ol>{ list(true) }</ol>
                <h2>{ "The libraries' demos" }</h2>
                <ul>{ list(false) }</ul>
            </nav>
            { match page {
                Some(i) => (PAGES[i].view)(key),
                None => html! { <DemoPage key={key} /> },
            } }
        </div>
    }
}

/// A demo: its program to edit beside its drawing, Check, Run, the
/// notebook and Step.
#[function_component(DemoPage)]
fn demo_page() -> Html {
    let state = use_state(routed);
    let ran = use_state(|| Ran::Not);
    let area = use_node_ref();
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
            } else if tensors_play::notebook_on_open(&search) {
                ran.set(Ran::Running);
                let ran = ran.clone();
                Timeout::new(20, move || {
                    let nb = book(&text);
                    // `?notebook=K`: the first K statements run, the rest as
                    // the analyzer knows them before the run.
                    let n = tensors_play::notebook_cells(&search).unwrap_or(nb.cells.len()).clamp(1, nb.cells.len().max(1));
                    ran.set(Ran::Notebook(nb, n));
                })
                .forget();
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
    let as_notebook = {
        let ran = ran.clone();
        let text = text.clone();
        Callback::from(move |_| {
            ran.set(Ran::Running);
            let ran = ran.clone();
            let text = text.clone();
            Timeout::new(20, move || {
                let nb = book(&text);
                let n = nb.cells.len();
                ran.set(Ran::Notebook(nb, n));
            })
            .forget();
        })
    };
    let step = {
        let ran = ran.clone();
        let text = text.clone();
        Callback::from(move |_| match &*ran {
            Ran::Notebook(nb, k) if *k < nb.cells.len() => ran.set(Ran::Notebook(nb.clone(), k + 1)),
            Ran::Notebook(nb, _) => ran.set(Ran::Notebook(nb.clone(), 1)),
            _ => {
                ran.set(Ran::Running);
                let ran = ran.clone();
                let text = text.clone();
                Timeout::new(20, move || ran.set(Ran::Notebook(book(&text), 1))).forget();
            }
        })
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
        Ran::Notebook(nb, k) => notebook_view(nb, *k, &uses(&text)),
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
                    <button onclick={as_notebook} disabled={running}>{ "Notebook" }</button>
                    <button class="plain" onclick={step} disabled={running}>{ step_label(&ran) }</button>
                    <button class="plain" onclick={reset} disabled={!edited || running}>{ "Reset" }</button>
                    <span class="hint">{ if edited { "Your edits are in the address: copy it to share them." } else { "Edit the program; the address keeps your edits." } }</span>
                </p>
                <section class="result">{ output }</section>
                <details><summary>{ "The output its test recorded" }</summary><pre>{ recorded }</pre></details>
                <p class="static"><a href={format!("../{}.html", route(name))}>{ "The static page" }</a>
                    { " -- library names in the drawn program link to their definitions." }</p>
            </main>
    }
}

/// The Step button's label: where the next press takes the notebook.
fn step_label(ran: &Ran) -> String {
    match ran {
        Ran::Notebook(nb, k) if *k < nb.cells.len() => format!("Step ({} of {})", k + 1, nb.cells.len()),
        Ran::Notebook(..) => "Step from the start".to_string(),
        _ => "Step".to_string(),
    }
}

/// The notebook: its first `shown` statements, each drawn as X_eTaL
/// draws it with its output under it, the newest marked; beside them
/// each binding made so far: type, shape, rank, elements and bytes.
fn notebook_view(nb: &Book, shown: usize, uses: &[(String, String)]) -> Html {
    let cells: Html = nb
        .cells
        .iter()
        .take(shown)
        .enumerate()
        .map(|(i, c)| {
            let drawn = decorated_lines_with(&c.src, uses).join("\n");
            let class = if i + 1 == shown && shown < nb.cells.len() { "cell current" } else { "cell" };
            html! {
                <div class={class} id={format!("cell-{}", i + 1)}>
                    <span class="n">{ i + 1 }</span>
                    <pre class="src">{ Html::from_html_unchecked(AttrValue::from(drawn)) }</pre>
                    if !c.out.is_empty() { <pre class="out">{ &c.out }</pre> }
                </div>
            }
        })
        .collect();
    let dash = || "-".to_string();
    // Run so far: the run's; not yet: what the analyzer knows before it.
    let rows: Html = nb
        .bindings
        .iter()
        .map(|b| {
            let row = |cells: [String; 4], known: &str| html! {
                <tr class={if b.cell <= shown { "ran" } else { "before" }}>
                    <td><code>{ &b.name }</code></td>
                    <td><code>{ &b.ty }</code></td>
                    { for cells.into_iter().map(|c| html! { <td>{ c }</td> }) }
                    <td><a href={format!("#cell-{}", b.cell)} onclick={jump(b.cell)}>{ b.cell }</a></td>
                    <td>{ known.to_string() }</td>
                </tr>
            };
            if b.cell <= shown {
                let cells = [
                    b.shown_shape().unwrap_or_else(dash),
                    b.rank().map(|r| r.to_string()).unwrap_or_else(dash),
                    b.elements().map(|n| n.to_string()).unwrap_or_else(dash),
                    b.bytes.map(|n| n.to_string()).unwrap_or_else(dash),
                ];
                return row(cells, "run");
            }
            let a = nb.before.iter().rev().find(|r| r.name == b.name);
            let q = || "?".to_string();
            let array = a.is_some_and(|a| matches!(a.held, shape_analyzer::Held::Array(_)));
            let or = |v: Option<String>| if array { v.unwrap_or_else(q) } else { dash() };
            let shape = a.and_then(|a| match &a.held {
                shape_analyzer::Held::Array(Some(s)) if s.is_empty() => Some("(scalar)".to_string()),
                shape_analyzer::Held::Array(Some(s)) => Some(s.iter().map(|n| n.map_or("_".to_string(), |n| n.to_string())).collect::<Vec<_>>().join(" ")),
                _ => None,
            });
            let known = match a.map(|a| a.source) {
                Some(shape_analyzer::Source::Before) => "before the run",
                Some(_) if array && shape.is_some() => "in part",
                Some(_) if array => "not yet",
                _ => "-",
            };
            let cells = [
                or(shape),
                or(a.and_then(|a| a.rank()).map(|r| r.to_string())),
                or(a.and_then(|a| a.elements()).map(|n| n.to_string())),
                or(a.and_then(|a| a.bytes()).map(|n| n.to_string())),
            ];
            row(cells, known)
        })
        .collect();
    let finished = shown >= nb.cells.len();
    html! {
        <div class="notebook">
            <div class="cells">
                { cells }
                if finished && !nb.err.is_empty() { <pre class="out err">{ &nb.err }</pre> }
                if !finished { <p class="hint">{ format!("{} of {} statements; Step for the next.", shown, nb.cells.len()) }</p> }
            </div>
            <aside>
                <h3>{ "Bindings" }</h3>
                <table>
                    <tr><th>{ "Name" }</th><th>{ "Type" }</th><th>{ "Shape" }</th><th>{ "Rank" }</th><th>{ "Elements" }</th><th>{ "Bytes" }</th><th>{ "Cell" }</th><th>{ "Known" }</th></tr>
                    { rows }
                </table>
                <p class="hint">{ "Bytes: the elements at their type's width (Int and Float 64 bits, Char 32, Byte 8), as Layout's b_ytes counts them. Known: from the run for the statements run so far; for the rest, what the shape analyzer knows before the run (? where it does not)." }</p>
            </aside>
        </div>
    }
}

/// Scroll to a cell without touching the URL's hash (which holds the
/// route and the edits).
fn jump(cell: usize) -> Callback<MouseEvent> {
    Callback::from(move |e: MouseEvent| {
        e.prevent_default();
        if let Some(el) = web_sys::window().and_then(|w| w.document()).and_then(|d| d.get_element_by_id(&format!("cell-{cell}"))) {
            el.scroll_into_view();
        }
    })
}
