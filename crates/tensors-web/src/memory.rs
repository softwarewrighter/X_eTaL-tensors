//! The memory calculator: a tensor's shape, its precision and a device's
//! memory write a Layout program, run here; the page shows the elements,
//! the bytes at each precision and the share of the device. The state
//! rides in the URL's hash (`#memory&shape=4.32.2048.128&bits=16&gib=24`).

use crate::controls::{event_text, program_and_output, select};
use tensors_play::memory::{BITS, DEVICES, PRESETS, Shown, State, parse, play, program, shape_of};
pub use tensors_play::memory::{ROUTE, is_route};
use tensors_play::{grouped, in_units, percent};
use yew::prelude::*;

const GIB: f64 = 1_073_741_824.0;

/// The page, opened in the state the URL's hash carries.
#[function_component(Memory)]
pub fn memory() -> Html {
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
        <main class="playground memcalc">
            <h1>{ "The memory calculator" }</h1>
            <p>{ "How much memory a tensor's data takes: its elements (the product of its shape) times the bits an element, in bytes, and its share of a device's memory. Choose a shape, a precision and a device: the program is written from them and run here." }</p>
            <div class="pair">
                <section class="controls">{ controls(&s, &set) }{ summary(&s, &shown) }</section>
                { program_and_output(&program(&s), &shown.out, &shown.err) }
            </div>
            <p class="hint">{ "The state is in the address: copy it to share this tensor." }</p>
        </main>
    }
}

fn controls(s: &State, set: &Callback<State>) -> Html {
    let shape = {
        let (s, set) = (s.clone(), set.clone());
        Callback::from(move |e: Event| {
            if let Some(z) = shape_of(&event_text(&e)) {
                set.emit(State { shape: z, ..s.clone() });
            }
        })
    };
    let preset = {
        let (s, set) = (s.clone(), set.clone());
        Callback::from(move |e: Event| {
            if let Some((_, z)) = event_text(&e).parse::<usize>().ok().and_then(|k| PRESETS.get(k)) {
                set.emit(State { shape: z.to_vec(), ..s.clone() });
            }
        })
    };
    let field = |f: fn(&mut State, u64)| {
        let (s, set) = (s.clone(), set.clone());
        Callback::from(move |n: u64| {
            let mut t = s.clone();
            f(&mut t, n);
            set.emit(t);
        })
    };
    let presets: Html = std::iter::once(html! { <option value="" selected=true>{ "a tensor..." }</option> })
        .chain(PRESETS.iter().enumerate().map(|(k, p)| html! { <option value={k.to_string()}>{ p.0 }</option> }))
        .collect();
    let bits: Vec<(u64, String)> = BITS.iter().map(|(b, n)| (*b as u64, format!("{n} ({b} bits)"))).collect();
    let devices: Vec<(u64, String)> = DEVICES.iter().map(|g| (*g as u64, format!("{g} GiB"))).collect();
    let text = s.shape.iter().map(u64::to_string).collect::<Vec<_>>().join(" ");
    html! {
        <>
        <h3>{ "The tensor" }</h3>
        <p><select aria-label="tensor presets" onchange={preset}>{ presets }</select></p>
        <p><label class="pick">{ "shape " }<input type="text" class="widths" value={text} aria-label="shape" onchange={shape}/></label></p>
        <p class="hint">{ "1 to 6 lengths, like 4 32 2048 128, none of them 0, at most a million billion elements." }</p>
        <p>
            { select("precision", &bits, s.bits as u64, field(|t, n| t.bits = n as u32)) }
            { select("device", &devices, s.gib as u64, field(|t, n| t.gib = n as u32)) }
        </p>
        </>
    }
}

fn summary(s: &State, shown: &Shown) -> Html {
    let device = s.gib as f64 * GIB;
    let rows: Html = BITS
        .iter()
        .zip(&shown.each)
        .map(|((b, n), bytes)| {
            html! {
                <tr class={if *b == s.bits { "current" } else { "" }}>
                    <td>{ *n }</td><td class="num">{ grouped(*bytes) }</td><td class="num">{ in_units(*bytes) }</td><td class="num">{ percent(*bytes as f64 / device) }</td>
                </tr>
            }
        })
        .collect();
    let fill = (shown.share * 100.0).clamp(0.0, 100.0);
    html! {
        <>
        <h3>{ "The memory" }</h3>
        <p class="ratio">{ format!("{} elements, {} bytes ({}) at {} bits: {} of a {} GiB device.", grouped(shown.elements), grouped(shown.bytes), in_units(shown.bytes), s.bits, percent(shown.share), s.gib) }</p>
        <div class="meter" title={percent(shown.share)}><div class={if shown.share > 1.0 { "fill over" } else { "fill" }} style={format!("width: {fill:.1}%")}></div></div>
        if shown.share > 1.0 { <p class="differs">{ format!("It does not fit: {:.1} times the device's memory.", shown.share) }</p> }
        <table class="strides">
            <tr><th>{ "Precision" }</th><th>{ "Bytes" }</th><th></th><th>{ format!("Share of {} GiB", s.gib) }</th></tr>
            { rows }
        </table>
        <p class="hint">{ "The data alone: no metadata, alignment or quantization scales." }</p>
        </>
    }
}
