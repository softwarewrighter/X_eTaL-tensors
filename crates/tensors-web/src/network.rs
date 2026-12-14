//! A neural network as a succession of tensor shapes (the research's
//! Demo 5): the batch, input, hidden layers and classes write a Neural
//! program, run here; the page draws the tensors from the input to the
//! loss, each layer's weights, bias and parameters between them. The
//! state rides in the URL's hash (`#network&b=32&in=784&h=128&c=10`).

use crate::controls::{event_text, number, program_and_output};
use tensors_play::network::{MAX_WORK, Shown, State, parse, play, program, widths_of};
pub use tensors_play::network::{ROUTE, is_route};
use tensors_play::{bracketed, grouped};
use yew::prelude::*;

/// Networks to start from.
const PRESETS: [(&str, u32, u32, &[u32], u32); 4] = [
    ("the research's network: 32 784 to 128 to 10", 32, 784, &[128], 10),
    ("no hidden layer: a linear classifier", 32, 784, &[], 10),
    ("two hidden layers, 256 and 64", 16, 784, &[256, 64], 10),
    ("a small one to read: 4 6 to 5 to 3", 4, 6, &[5], 3),
];

/// The page, opened in the state the URL's hash carries.
#[function_component(Network)]
pub fn network() -> Html {
    let st = use_state(|| parse(&crate::current_hash()));
    let shown = use_memo((*st).clone(), play);
    let set = {
        let st = st.clone();
        Callback::from(move |s: State| {
            let s = s.normalized();
            crate::set_hash(&s.hash());
            st.set(s);
        })
    };
    let s = (*st).clone();
    html! {
        <main class="playground network">
            <h1>{ "A network as tensor shapes" }</h1>
            <p>{ "A batch of examples goes through dense layers, each a matrix product plus a bias (ReLU between them), to one row of class scores per example, the logits, and then to a single number, the loss. Choose the sizes: the program on the right is written from them and run here, and the shapes below are read from its run." }</p>
            <div class="pair">
                <section class="controls">{ controls(&s, &set) }{ parameters(&s, &shown) }</section>
                { program_and_output(&program(&s), &shown.out, &shown.err) }
            </div>
            if shown.err.is_empty() { { flow(&s, &shown) } }
            <p class="hint">{ "The state is in the address: copy it to share this network." }</p>
        </main>
    }
}

fn controls(s: &State, set: &Callback<State>) -> Html {
    let field = |f: fn(&mut State, u64)| {
        let (s, set) = (s.clone(), set.clone());
        Callback::from(move |n: u64| {
            let mut t = s.clone();
            f(&mut t, n);
            set.emit(t);
        })
    };
    let hidden = {
        let (s, set) = (s.clone(), set.clone());
        Callback::from(move |e: Event| {
            if let Some(h) = widths_of(&event_text(&e)) {
                set.emit(State { hidden: h, ..s.clone() });
            }
        })
    };
    let preset = {
        let set = set.clone();
        Callback::from(move |e: Event| {
            if let Some((_, b, i, h, c)) = event_text(&e).parse::<usize>().ok().and_then(|k| PRESETS.get(k)) {
                set.emit(State { batch: *b, input: *i, hidden: h.to_vec(), classes: *c });
            }
        })
    };
    let presets: Html = std::iter::once(html! { <option value="" selected=true>{ "a network..." }</option> })
        .chain(PRESETS.iter().enumerate().map(|(k, p)| html! { <option value={k.to_string()}>{ p.0 }</option> }))
        .collect();
    let text = s.hidden.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
    html! {
        <>
        <h3>{ "The network" }</h3>
        <p><select aria-label="network presets" onchange={preset}>{ presets }</select></p>
        <p>
            { number("batch", s.batch as u64, 1, 64, field(|t, n| t.batch = n as u32)) }
            { number("inputs", s.input as u64, 1, 1024, field(|t, n| t.input = n as u32)) }
            { number("classes", s.classes as u64, 2, 20, field(|t, n| t.classes = n as u32)) }
        </p>
        <p><label class="pick">{ "hidden layers " }
            <input type="text" class="widths" value={text} aria-label="hidden layers" placeholder="(none)" onchange={hidden}/></label></p>
        <p class="hint">{ format!("The hidden layers' widths, first first, like 128 64 (at most 3, each 1 to 512; empty for none). A batch of 1 to 64, 1 to 1024 inputs, 2 to 20 classes; the batch is made smaller when a pass would take more than {} multiply-adds, to stay quick here.", grouped(MAX_WORK)) }</p>
        </>
    }
}

fn parameters(s: &State, shown: &Shown) -> Html {
    let w = s.widths();
    let rows: Html = shown
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| {
            html! { <tr><td>{ i + 1 }</td><td><code>{ bracketed(&[w[i], w[i + 1]]) }</code></td><td><code>{ bracketed(&[w[i + 1]]) }</code></td><td class="num">{ grouped(*p) }</td></tr> }
        })
        .collect();
    html! {
        <>
        <h3>{ "Parameters" }</h3>
        <table class="strides">
            <tr><th>{ "Layer" }</th><th>{ "Weights" }</th><th>{ "Bias" }</th><th>{ "Parameters" }</th></tr>
            { rows }
            <tr class="total"><td colspan="3">{ "In all (nn:p_arameters)" }</td><td class="num">{ grouped(shown.total) }</td></tr>
        </table>
        <p class="hint">{ format!("A pass takes {} multiply-adds: the batch times each layer's inputs times its outputs.", grouped(s.work())) }</p>
        </>
    }
}

fn flow(s: &State, shown: &Shown) -> Html {
    let w = s.widths();
    let n = w.len() - 1;
    let mut items: Vec<Html> = Vec::new();
    for (i, (name, z)) in shown.shapes.iter().enumerate() {
        let what = match name.as_str() {
            "x" => "the input".to_string(),
            "z" => "the logits".to_string(),
            "loss" => format!("the loss, {}", shown.loss.map(|l| format!("{l:.4}")).unwrap_or_default()),
            h => format!("hidden layer {}", &h[1..]),
        };
        items.push(html! { <div class="tensor"><code class="name">{ name }</code><code>{ bracketed(z) }</code><span>{ what }</span></div> });
        if i < n {
            let act = if i + 1 < n { ", then ReLU" } else { "" };
            items.push(html! {
                <div class="arrow"><span>{ format!("dense: {} weights, {} bias{act}", bracketed(&[w[i], w[i + 1]]), bracketed(&[w[i + 1]])) }</span>
                    <span>{ format!("{} parameters", grouped(shown.params.get(i).copied().unwrap_or_default())) }</span></div>
            });
        } else if name == "z" {
            items.push(html! { <div class="arrow"><span>{ format!("cross-entropy against {} labels {}", s.batch, bracketed(&[s.batch as u64])) }</span></div> });
        }
    }
    let shown_predictions: Vec<String> = shown.predictions.iter().take(16).map(u32::to_string).collect();
    html! {
        <section>
            <h3>{ "From the input to the loss" }</h3>
            <div class="flow">{ for items }</div>
            <p class="hint">{ format!(
                "An untrained network's loss is near log {} = {:.4}, a guess among {} classes. Each example's predicted class (nn:a_rgmax z){}: {}.",
                s.classes, (s.classes as f64).ln(), s.classes, if shown.predictions.len() > 16 { ", the first 16" } else { "" }, shown_predictions.join(" ")
            ) }</p>
        </section>
    }
}
