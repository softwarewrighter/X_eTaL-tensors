//! LoRA's parameter counts (the research's Demo 7): the matrix size,
//! rank and precision write a Quantize and Layout program, run here; the
//! page compares the full matrix with B and A, and lists every rank. The
//! state rides in the URL's hash (`#lora&size=4096.4096&r=16&bits=16`).

use crate::controls::{number, program_and_output, select};
use tensors_play::lora::{BITS, Shown, State, parse, play, program};
pub use tensors_play::lora::{ROUTE, is_route};
use tensors_play::{bracketed, grouped, in_units, percent};
use yew::prelude::*;

/// The page, opened in the state the URL's hash carries.
#[function_component(Lora)]
pub fn lora() -> Html {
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
        <main class="playground lora">
            <h1>{ "LoRA's parameters" }</h1>
            <p>{ "LoRA freezes a weight matrix W, d_out by d_in, and trains a low-rank update beside it: B (d_out by r) times A (r by d_in), r (d_in + d_out) parameters instead of d_out d_in. Choose the matrix, the rank and the precision: the program is written from them and run here." }</p>
            <div class="pair">
                <section class="controls">{ controls(&s, &set) }{ summary(&s, &shown) }</section>
                { program_and_output(&program(&s), &shown.out, &shown.err) }
            </div>
            if shown.err.is_empty() { { ranks(&s, &shown, &set) } }
            <p class="hint">{ "The state is in the address: copy it to share these numbers." }</p>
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
    let bits: Vec<(u64, String)> = BITS.iter().map(|b| (*b as u64, format!("{b} bits"))).collect();
    html! {
        <>
        <h3>{ "The matrix and the update" }</h3>
        <p>
            { number("d_out", s.d_out, 1, 65536, field(|t, n| t.d_out = n)) }
            { number("d_in", s.d_in, 1, 65536, field(|t, n| t.d_in = n)) }
        </p>
        <p>
            { number("rank r", s.rank, 1, s.d_out.min(s.d_in), field(|t, n| t.rank = n)) }
            { select("precision", &bits, s.bits as u64, field(|t, n| t.bits = n as u32)) }
        </p>
        <p class="hint">{ "Each side 1 to 65536; the rank at most the smaller side, since B A can have no higher rank. B and A are rank-2 tensors whatever the LoRA rank: a tensor's rank (its axes) and a matrix's rank are different ideas." }</p>
        </>
    }
}

fn summary(s: &State, shown: &Shown) -> Html {
    let wide = |part: u64| format!("width: {:.1}%", (part as f64 / shown.full.max(shown.trained).max(1) as f64 * 100.0).max(0.5));
    html! {
        <>
        <h3>{ "Full matrix against B and A" }</h3>
        <table class="strides">
            <tr><th></th><th>{ "Shape" }</th><th>{ "Parameters" }</th><th>{ format!("Bytes at {} bits", s.bits) }</th></tr>
            <tr><td>{ "W, frozen" }</td><td><code>{ bracketed(&[s.d_out, s.d_in]) }</code></td><td class="num">{ grouped(shown.full) }</td><td class="num">{ in_units(shown.full_bytes) }</td></tr>
            <tr><td>{ "B and A, trained" }</td><td><code>{ format!("{} {}", bracketed(&[s.d_out, s.rank]), bracketed(&[s.rank, s.d_in])) }</code></td><td class="num">{ grouped(shown.trained) }</td><td class="num">{ in_units(shown.trained_bytes) }</td></tr>
        </table>
        <div class="bars">
            <div class="bar full" style={wide(shown.full)}>{ "W" }</div>
            <div class="bar part" style={wide(shown.trained)}>{ "B A" }</div>
        </div>
        <p class="ratio">{ format!("B and A are {} of W's parameters.", percent(shown.ratio)) }</p>
        </>
    }
}

fn ranks(s: &State, shown: &Shown, set: &Callback<State>) -> Html {
    let full = shown.full.max(1) as f64;
    let rows: Html = shown
        .ranks
        .iter()
        .map(|(r, p)| {
            let pick = {
                let (s, set, r) = (*s, set.clone(), *r);
                Callback::from(move |_| set.emit(State { rank: r, ..s }))
            };
            html! {
                <tr class={if *r == s.rank { "current" } else { "" }} onclick={pick}>
                    <td class="num">{ r }</td><td class="num">{ grouped(*p) }</td><td class="num">{ percent(*p as f64 / full) }</td>
                    <td class="num">{ in_units((p * s.bits as u64).div_ceil(8)) }</td>
                </tr>
            }
        })
        .collect();
    html! {
        <section>
            <h3>{ "Every rank (qz:l_oraParameters at each)" }</h3>
            <table class="ops">
                <tr><th>{ "Rank" }</th><th>{ "Parameters" }</th><th>{ "Share of W" }</th><th>{ format!("Bytes at {} bits", s.bits) }</th></tr>
                { rows }
            </table>
            <p class="hint">{ "Pick a row to use its rank." }</p>
        </section>
    }
}
