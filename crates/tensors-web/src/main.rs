//! X_eTaL-tensors' live site (docs/plan.md T15): pick a demo, read it
//! drawn as X_eTaL shows it, run it in the browser on X_eTaL's own engine
//! (tensors-play), and compare with the output its test recorded. The
//! route (`#demo-07-tensor-contraction`) is the static site's page name,
//! so a static page links to its live version; `?run` runs the demo
//! as soon as it opens.

use gloo_timers::callback::Timeout;
use tensors_play::{Output, decorated_html, demo, demos, from_route, header, route, title};
use wasm_bindgen::JsCast;
use wasm_bindgen::closure::Closure;
use yew::prelude::*;

fn main() {
    console_error_panic_hook::set_once();
    yew::Renderer::<App>::new().render();
}

/// The demo the URL names, or the first.
fn routed() -> &'static str {
    let hash = web_sys::window().and_then(|w| w.location().hash().ok()).unwrap_or_default();
    from_route(&hash).unwrap_or_else(|| demos()[0])
}

#[derive(Clone, PartialEq)]
enum Ran {
    Not,
    Running,
    Done(Output),
}

#[function_component(App)]
fn app() -> Html {
    let current = use_state(routed);
    let ran = use_state(|| Ran::Not);
    {
        // Back and forward, and links: follow the URL's #route.
        let current = current.clone();
        let ran = ran.clone();
        use_effect_with((), move |_| {
            let on_hash = Closure::<dyn Fn()>::new(move || {
                current.set(routed());
                ran.set(Ran::Not);
            });
            if let Some(w) = web_sys::window() {
                let _ = w.add_event_listener_with_callback("hashchange", on_hash.as_ref().unchecked_ref());
            }
            on_hash.forget();
        });
    }
    let name = *current;
    let (src, recorded) = demo(name).unwrap_or(("", ""));
    {
        // `?run` (the static pages' "Run it live" links): run on opening.
        let ran = ran.clone();
        use_effect_with(name, move |_| {
            let search = web_sys::window().and_then(|w| w.location().search().ok()).unwrap_or_default();
            if tensors_play::runs_on_open(&search) {
                ran.set(Ran::Running);
                let ran = ran.clone();
                Timeout::new(20, move || ran.set(Ran::Done(tensors_play::run(src)))).forget();
            }
        });
    }
    let (t, desc) = header(src);
    let run = {
        let ran = ran.clone();
        Callback::from(move |_| {
            ran.set(Ran::Running);
            let ran = ran.clone();
            // Let the page show "Running" before the program takes the thread.
            Timeout::new(20, move || ran.set(Ran::Done(tensors_play::run(src)))).forget();
        })
    };
    let list = |numbered: bool| -> Html {
        demos()
            .into_iter()
            .filter(|n| numbered != n.contains('/'))
            .map(|n| {
                let class = if n == name { "current" } else { "" };
                html! { <li><a class={class} href={format!("#{}", route(n))}>{ title(n) }</a></li> }
            })
            .collect()
    };
    let output = match &*ran {
        Ran::Not => html! { <p class="hint">{ "Run it to see what it prints, here in your browser." }</p> },
        Ran::Running => html! { <p class="hint">{ "Running..." }</p> },
        Ran::Done(o) => {
            let same = o.err.is_empty() && o.out == recorded;
            html! {
                <>
                <pre class="out">{ &o.out }{ &o.err }</pre>
                <p class={if same { "same" } else { "differs" }}>{
                    if same { "The same as the output its test recorded." } else { "This differs from the output its test recorded." }
                }</p>
                </>
            }
        }
    };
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
                        <h3>{ "Program" }</h3>
                        <pre class="src">{ Html::from_html_unchecked(AttrValue::from(decorated_html(src))) }</pre>
                    </section>
                    <section>
                        <h3>{ "Output" } <button onclick={run} disabled={*ran == Ran::Running}>{ "Run" }</button></h3>
                        { output }
                        <details><summary>{ "The output its test recorded" }</summary><pre>{ recorded }</pre></details>
                    </section>
                </div>
                <p class="static"><a href={format!("../{}.html", route(name))}>{ "The static page" }</a></p>
            </main>
        </div>
    }
}
