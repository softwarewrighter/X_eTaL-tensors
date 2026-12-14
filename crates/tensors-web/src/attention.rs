//! The transformer microscope (the research's Demo 6): batch size,
//! heads, sequence length and head dimension write a self-attention
//! program, run here; the page shows every tensor's shape and, for one
//! batch item and head, its queries, keys and values, the scores, the
//! attention weights (each row a softmax, summing to 1) and the output.
//! The state rides in the URL's hash (`#attention&b=2&h=2&t=4&d=3&at=1.1`).

use crate::controls::{counting, number, program_and_output, select};
use tensors_play::attention::{Shown, State, TENSORS, parse, play, program};
pub use tensors_play::attention::{ROUTE, is_route};
use tensors_play::{bracketed, grouped};
use yew::prelude::*;

/// The page, opened in the state the URL's hash carries.
#[function_component(Attention)]
pub fn attention() -> Html {
    let st = use_state(|| parse(&crate::current_hash()));
    let shown = use_memo(*st, play);
    let set = {
        let st = st.clone();
        Callback::from(move |s: State| {
            let s = s.normalized();
            crate::set_hash(&s.hash());
            st.set(s);
        })
    };
    let s = *st;
    html! {
        <main class="playground attention">
            <h1>{ "The transformer microscope" }</h1>
            <p>{ "Self-attention on a batch of token sequences. Each head turns every token into a query, a key and a value; a token's query against every key gives its row of scores, softmax turns the row into weights that sum to 1, and the weights mix the values. Choose the sizes: the program is written from them and run here." }</p>
            <div class="pair">
                <section class="controls">{ controls(&s, &set) }{ shapes(&shown) }</section>
                { program_and_output(&program(&s), &shown.out, &shown.err) }
            </div>
            if shown.err.is_empty() { { head(&s, &shown) } }
            <p class="hint">{ "The state is in the address: copy it to share this attention." }</p>
        </main>
    }
}

fn controls(s: &State, set: &Callback<State>) -> Html {
    let field = |f: fn(&mut State, u64)| {
        let (s, set) = (*s, set.clone());
        Callback::from(move |n: u64| {
            let mut t = s;
            f(&mut t, n);
            set.emit(t);
        })
    };
    html! {
        <>
        <h3>{ "Sizes" }</h3>
        <p>
            { select("batch B", &counting(1, 4), s.batch as u64, field(|t, n| t.batch = n as u32)) }
            { select("heads H", &counting(1, 4), s.heads as u64, field(|t, n| t.heads = n as u32)) }
        </p>
        <p>
            { select("tokens T", &counting(2, 8), s.seq as u64, field(|t, n| t.seq = n as u32)) }
            { select("head dimension D", &counting(1, 8), s.dim as u64, field(|t, n| t.dim = n as u32)) }
        </p>
        <h3>{ "Look at" }</h3>
        <p>
            { number("batch item", s.at.0 as u64, 1, s.batch as u64, field(|t, n| t.at.0 = n as u32)) }
            { number("head", s.at.1 as u64, 1, s.heads as u64, field(|t, n| t.at.1 = n as u32)) }
        </p>
        </>
    }
}

fn shapes(shown: &Shown) -> Html {
    let rows: Html = TENSORS
        .iter()
        .zip(&shown.shapes)
        .map(|((name, what), (_, z))| {
            let n: u64 = z.iter().product();
            html! { <tr><td><code>{ *name }</code></td><td>{ *what }</td><td><code>{ bracketed(z) }</code></td><td class="num">{ grouped(n) }</td></tr> }
        })
        .collect();
    html! {
        <>
        <h3>{ "Shapes" }</h3>
        <table class="strides">
            <tr><th>{ "Name" }</th><th>{ "Tensor" }</th><th>{ "Shape" }</th><th>{ "Elements" }</th></tr>
            { rows }
        </table>
        <p class="hint">{ "The scores and weights grow with the square of the tokens: T by T for every batch item and head." }</p>
        </>
    }
}

/// A `rows` by `cols` matrix to 2 decimals; `shade` gives each cell's
/// background strength (0 to 1), when there is one.
fn matrix(caption: &str, cols: usize, values: &[f64], shade: bool, sums: bool) -> Html {
    let rows = values.len() / cols.max(1);
    let body: Html = (0..rows)
        .map(|r| {
            let row = &values[r * cols..(r + 1) * cols];
            let cells: Html = row
                .iter()
                .map(|v| match shade {
                    true => html! { <td class="cell" style={format!("background: rgba(109, 40, 217, {:.2})", v.clamp(0.0, 1.0) * 0.6)}>{ format!("{v:.2}") }</td> },
                    false => html! { <td class="cell">{ format!("{v:.2}") }</td> },
                })
                .collect();
            let sum = sums.then(|| html! { <td class="cell sum">{ format!("{:.2}", row.iter().sum::<f64>()) }</td> });
            html! { <tr>{ cells }{ for sum }</tr> }
        })
        .collect();
    html! { <figure><figcaption>{ caption }</figcaption><table class="grid">{ body }</table></figure> }
}

fn head(s: &State, shown: &Shown) -> Html {
    let (t, d) = (s.seq as usize, s.dim as usize);
    html! {
        <section>
            <h3>{ format!("Batch item {}, head {}", s.at.0, s.at.1) }</h3>
            <div class="images">
                { matrix("Q, a row per token [T,D]", d, &shown.q, false, false) }
                { matrix("K [T,D]", d, &shown.k, false, false) }
                { matrix("V [T,D]", d, &shown.v, false, false) }
            </div>
            <div class="images">
                { matrix(&format!("Scores Q K^T / sqrt({d}) [T,T]"), t, &shown.scores, false, false) }
                { matrix("Weights: softmax of each row, and its sum", t, &shown.weights, true, true) }
                { matrix("Output: weights times V [T,D]", d, &shown.out_rows, false, false) }
            </div>
            <p class="hint">{ format!(
                "Row i of the scores is token i's query against every key; the darker a weight, the more of that token's value goes into token i's output. Every row of the weights, in every batch item and head, sums to 1: {}.",
                if shown.all_rows_sum_to_1 { "yes" } else { "no" }
            ) }</p>
        </section>
    }
}
