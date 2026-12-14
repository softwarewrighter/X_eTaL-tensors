//! Controls the networks pages share: a number input and a select that
//! send what was chosen, and the program and its output side by side.

use wasm_bindgen::JsCast;
use web_sys::{HtmlInputElement, HtmlSelectElement};
use yew::prelude::*;

/// The text of the input or select an event came from.
pub fn event_text(e: &Event) -> String {
    let Some(t) = e.target() else { return String::new() };
    match t.clone().dyn_into::<HtmlInputElement>() {
        Ok(i) => i.value(),
        Err(_) => t.dyn_into::<HtmlSelectElement>().map(|s| s.value()).unwrap_or_default(),
    }
}

/// A labeled number input from `min` to `max`; `change` gets the number
/// typed (nothing when it does not read).
pub fn number(label: &str, value: u64, min: u64, max: u64, change: Callback<u64>) -> Html {
    let on = Callback::from(move |e: Event| {
        if let Ok(n) = event_text(&e).trim().parse() {
            change.emit(n);
        }
    });
    html! {
        <label class="pick">{ format!("{label} ") }
            <input type="number" min={min.to_string()} max={max.to_string()} value={value.to_string()} aria-label={label.to_string()} onchange={on}/>
        </label>
    }
}

/// A labeled select of (value, text) options; `change` gets the value
/// chosen.
pub fn select(label: &str, options: &[(u64, String)], at: u64, change: Callback<u64>) -> Html {
    let on = Callback::from(move |e: Event| {
        if let Ok(n) = event_text(&e).parse() {
            change.emit(n);
        }
    });
    let items: Html = options.iter().map(|(v, t)| html! { <option value={v.to_string()} selected={*v == at}>{ t }</option> }).collect();
    html! { <label class="pick">{ format!("{label} ") }<select aria-label={label.to_string()} onchange={on}>{ items }</select></label> }
}

/// The options 1..=n (or from..=to) as their own numbers.
pub fn counting(from: u64, to: u64) -> Vec<(u64, String)> {
    (from..=to).map(|k| (k, k.to_string())).collect()
}

/// The program the controls wrote and what it printed.
pub fn program_and_output(src: &str, out: &str, err: &str) -> Html {
    html! {
        <section>
            <h3>{ "The program the controls wrote" }</h3>
            { crate::program_view(src) }
            <h3>{ "What it printed" }</h3>
            <pre class="out">{ out }<span class="err">{ err }</span></pre>
        </section>
    }
}
