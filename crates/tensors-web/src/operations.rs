//! The operations table (the research's Demo 3), live: every operation
//! with its operands' shapes and the shape of its result, each computed
//! by running its program; pick a row to change its shapes (and a
//! contraction's axes, a sum's axis, an einsum's spec), and see its
//! program, its result, or the error the library gives when the shapes
//! do not fit. The state rides in the URL's hash
//! (`#operations&op=matmul&a=2.3&b=3.4`).

use tensors_play::ops::{OPS, Shown, State, clean_spec, error_line, parse, play, program, shape_of};
pub use tensors_play::ops::{ROUTE, is_route};
use wasm_bindgen::JsCast;
use web_sys::{HtmlInputElement, HtmlSelectElement};
use yew::prelude::*;

/// The einsum specs offered (any other can be typed).
const SPECS: [&str; 10] = ["ij,jk->ik", "i,i->", "i,j->ij", "i,i->i", "bij,bjk->bik", "ijk,kl->ijl", "ii->", "ii->i", "ij->ji", "ij->j"];

fn shown_shape(z: &[u32]) -> String {
    format!("[{}]", z.iter().map(u32::to_string).collect::<Vec<_>>().join(","))
}

/// The page, opened in the state the URL's hash carries.
#[function_component(Operations)]
pub fn operations() -> Html {
    let st = use_state(|| parse(&crate::current_hash()));
    let shown = use_memo((*st).clone(), play);
    let defaults = use_memo((), |_| OPS.iter().map(|o| play(&State::of(o.slug))).collect::<Vec<Shown>>());
    let set = {
        let st = st.clone();
        Callback::from(move |s: State| {
            crate::set_hash(&s.hash());
            st.set(s);
        })
    };
    let s = (*st).clone();
    let rows: Html = OPS
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let (state, result) = match i == s.op {
                true => (s.clone(), (*shown).clone()),
                false => (State::of(o.slug), defaults[i].clone()),
            };
            let inputs = match state.binary() {
                true => format!("{} , {}", shown_shape(&state.a), shown_shape(&state.b)),
                false => shown_shape(&state.a),
            };
            let output = match &result.shape {
                Some(z) => html! { { shown_shape(z) } },
                None => html! { <span class="err">{ error_line(&result.err).split(':').next().unwrap_or_default().to_string() }</span> },
            };
            let pick = {
                let set = set.clone();
                let slug = o.slug;
                Callback::from(move |_| set.emit(State::of(slug)))
            };
            let name = if o.slug == "einsum" { format!("{} ({})", o.name, state.spec) } else { o.name.to_string() };
            html! {
                <tr class={if i == s.op { "current" } else { "" }} onclick={pick}>
                    <td><a href={State::of(o.slug).hash()} onclick={Callback::from(|e: MouseEvent| e.prevent_default())}>{ name }</a></td>
                    <td><code>{ inputs }</code></td>
                    <td><code>{ output }</code></td>
                </tr>
            }
        })
        .collect();
    html! {
        <main class="playground operations">
            <h1>{ "Tensor operations" }</h1>
            <p>{ "Products, contractions and sums, each with the shapes it takes and gives. Every row is a program run in your browser; pick one to change its shapes and see its program, its result, or the error a mismatch gives." }</p>
            <table class="ops">
                <tr><th>{ "Operation" }</th><th>{ "Input shapes" }</th><th>{ "Output shape" }</th></tr>
                { rows }
            </table>
            <div class="pair">
                <section class="controls">{ controls(&s, &set) }</section>
                <section>
                    <h3>{ "The program the controls wrote" }</h3>
                    { crate::program_view(&program(&s)) }
                    <h3>{ "What it printed" }</h3>
                    if !shown.err.is_empty() { <p class="differs">{ error_line(&shown.err) }</p> }
                    <pre class="out">{ &shown.out }<span class="err">{ &shown.err }</span></pre>
                </section>
            </div>
            <p class="hint">{ "The state is in the address: copy it to share this operation." }</p>
        </main>
    }
}

/// The text of an input or a select an event came from.
fn value(e: &Event) -> String {
    let Some(t) = e.target() else { return String::new() };
    match t.clone().dyn_into::<HtmlInputElement>() {
        Ok(i) => i.value(),
        Err(_) => t.dyn_into::<HtmlSelectElement>().map(|s| s.value()).unwrap_or_default(),
    }
}

/// A control that changes the state from the event's text.
fn on(s: &State, set: &Callback<State>, f: fn(&mut State, &str)) -> Callback<Event> {
    let (s, set) = (s.clone(), set.clone());
    Callback::from(move |e: Event| {
        let mut t = s.clone();
        f(&mut t, &value(&e));
        set.emit(t);
    })
}

fn shape_input(label: &str, z: &[u32], change: Callback<Event>) -> Html {
    let text = z.iter().map(u32::to_string).collect::<Vec<_>>().join(" ");
    html! {
        <label class="shape">{ format!("{label} ") }
            <input type="text" value={text} onchange={change} aria-label={format!("shape of {label}")} placeholder="(scalar)"/>
        </label>
    }
}

fn controls(s: &State, set: &Callback<State>) -> Html {
    let o = &OPS[s.op];
    let numbers = |n: usize, at: u32| -> Html {
        (1..=n.max(1)).map(|k| html! { <option value={k.to_string()} selected={k as u32 == at}>{ k }</option> }).collect()
    };
    let extra = match o.slug {
        "contract" => html! {
            <p>{ "contract axis " }
                <select aria-label="axis of a" onchange={on(s, set, |t, v| t.axes.0 = v.parse().unwrap_or(1))}>{ numbers(s.a.len(), s.axes.0) }</select>
                { " of a with axis " }
                <select aria-label="axis of b" onchange={on(s, set, |t, v| t.axes.1 = v.parse().unwrap_or(1))}>{ numbers(s.b.len(), s.axes.1) }</select>
                { " of b" }</p>
        },
        "sumaxis" => html! {
            <p>{ "sum over axis " }
                <select aria-label="axis summed" onchange={on(s, set, |t, v| t.axis = v.parse().unwrap_or(1))}>{ numbers(s.a.len(), s.axis) }</select></p>
        },
        "einsum" => {
            let presets: Html = std::iter::once(html! { <option value="" selected=true>{ "a spec..." }</option> })
                .chain(SPECS.iter().map(|p| html! { <option value={*p}>{ *p }</option> }))
                .collect();
            html! {
                <p>{ "spec " }
                    <input type="text" class="spec" value={s.spec.clone()} aria-label="einsum spec"
                        onchange={on(s, set, |t, v| t.spec = clean_spec(v))}/>
                    { " " }
                    <select aria-label="einsum presets" onchange={on(s, set, |t, v| if !v.is_empty() { t.spec = v.to_string() })}>{ presets }</select></p>
            }
        }
        _ => html! {},
    };
    html! {
        <>
        <h3>{ o.name }</h3>
        <p class="hint">{ o.what }</p>
        <p>
            { shape_input("a", &s.a, on(s, set, |t, v| if let Some(z) = shape_of(v) { t.a = z })) }
            if s.binary() { { shape_input("b", &s.b, on(s, set, |t, v| if let Some(z) = shape_of(v) { t.b = z })) } }
        </p>
        { extra }
        <p class="hint">{ "Shapes are lengths 1 to 9 (at most 4 axes, 200 elements), like 2 3 or [2,3]; empty for a scalar. The elements are 1, 2, 3, ... in order." }</p>
        <p><button class="small plain" onclick={{ let set = set.clone(); let slug = o.slug; Callback::from(move |_| set.emit(State::of(slug))) }}>{ "Reset the shapes" }</button></p>
        </>
    }
}
