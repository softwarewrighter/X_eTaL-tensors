//! The tensor playground (the research's Demo 1): controls for the
//! shape, the element type, an index, a slice and a view; the program
//! they write, drawn as X_eTaL draws it, and its output; and what that
//! run printed, painted: the tensor's values a matrix at a time, its
//! flat memory, its strides, and the view, with the element at the
//! index and the slice's elements marked in all three. The state rides
//! in the URL's hash (`#playground&shape=2.3.4&at=2.1.3&...`).

use tensors_play::decorated_lines;
use tensors_play::playground::{Block, Shown, Slice, State, View, blocks, offset_formula, parse, play, reshape_options};
pub use tensors_play::playground::{ROUTE, is_route};
use wasm_bindgen::JsCast;
use web_sys::{HtmlInputElement, HtmlSelectElement};
use yew::prelude::*;

/// The playground, opened in the state the URL's hash carries.
#[function_component(Playground)]
pub fn playground() -> Html {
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
    let lines = decorated_lines(&tensors_play::playground::program(&s));
    let drawn: Html = lines.into_iter().map(|l| html! { <div class="line">{ Html::from_html_unchecked(AttrValue::from(l)) }{ "\n" }</div> }).collect();
    let ty = shown.types.first().map(|(_, t)| t.clone()).unwrap_or_default();
    html! {
        <main class="playground">
            <h1>{ "The tensor playground" }</h1>
            <p>{ "Add or remove axes and change their lengths; pick an element, a slice and a view. Each change writes the X_eTaL program on the right and runs it here in your browser: what you see below is what it printed." }</p>
            <p class="summary">
                { format!("shape {}, rank {}, {} element{}", shown_shape(&s.shape), s.rank(), s.elements(), if s.elements() == 1 { "" } else { "s" }) }
                if !ty.is_empty() { <>{ ", t : " }<code>{ ty }</code></> }
            </p>
            <div class="pair">
                <section class="controls">
                    { shape_controls(&s, &set) }
                    { index_controls(&s, &set) }
                    { slice_controls(&s, &set) }
                    { view_controls(&s, &set) }
                </section>
                <section>
                    <h3>{ "The program the controls wrote" }</h3>
                    <pre class="src">{ drawn }</pre>
                    <h3>{ "What it printed" }</h3>
                    <pre class="out">{ &shown.out }<span class="err">{ &shown.err }</span></pre>
                </section>
            </div>
            if shown.err.is_empty() { { pictures(&s, &shown) } }
            <p class="hint">{ "The state is in the address: copy it to share this tensor." }</p>
        </main>
    }
}

fn shown_shape(z: &[u32]) -> String {
    if z.is_empty() { "(scalar)".to_string() } else { z.iter().map(u32::to_string).collect::<Vec<_>>().join(" ") }
}

/// A number from an input or a select.
fn number(e: &Event) -> Option<u32> {
    let t = e.target()?;
    let v = match t.clone().dyn_into::<HtmlInputElement>() {
        Ok(i) => i.value(),
        Err(_) => t.dyn_into::<HtmlSelectElement>().ok()?.value(),
    };
    v.trim().parse().ok()
}


/// A control that sets the state from the event's number.
fn on_number(s: &State, set: &Callback<State>, f: impl Fn(&mut State, u32) + 'static) -> Callback<Event> {
    let (s, set) = (s.clone(), set.clone());
    Callback::from(move |e: Event| {
        if let Some(n) = number(&e) {
            let mut t = s.clone();
            f(&mut t, n);
            set.emit(t);
        }
    })
}

/// A button that sets the state to `to`.
fn press(set: &Callback<State>, to: State) -> Callback<MouseEvent> {
    let set = set.clone();
    Callback::from(move |_| set.emit(to.clone()))
}

fn shape_controls(s: &State, set: &Callback<State>) -> Html {
    let axes: Html = (1..=s.rank())
        .map(|k| {
            html! {
                <li>
                    { format!("axis {k}: ") }
                    <button class="small plain" aria-label={format!("axis {k} shorter")} disabled={s.shape[k - 1] <= 1} onclick={press(set, s.shrink(k))}>{ "-" }</button>
                    <b class="len">{ s.shape[k - 1] }</b>
                    <button class="small plain" aria-label={format!("axis {k} longer")} disabled={!s.can_grow(k)} onclick={press(set, s.grow(k))}>{ "+" }</button>
                    <button class="small plain" onclick={press(set, s.remove_axis(k))}>{ "remove" }</button>
                </li>
            }
        })
        .collect();
    let float = on_number(s, set, |t, n| t.float = n == 1);
    html! {
        <>
        <h3>{ "Shape" }</h3>
        if s.rank() == 0 { <p class="hint">{ "No axes: a scalar, a rank-0 tensor." }</p> }
        <ul class="axes">{ axes }</ul>
        <p>
            <button class="small" disabled={!s.add_axis_ok()} onclick={press(set, s.add_axis())}>{ "Add an axis" }</button>
            { " Elements: " }
            <select onchange={float} aria-label="element type">
                <option value="0" selected={!s.float}>{ "Int" }</option>
                <option value="1" selected={s.float}>{ "Float" }</option>
            </select>
        </p>
        </>
    }
}

fn index_controls(s: &State, set: &Callback<State>) -> Html {
    if s.rank() == 0 {
        return html! {};
    }
    let inputs: Html = (1..=s.rank())
        .map(|k| {
            let change = on_number(s, set, move |t, n| t.index[k - 1] = n);
            html! { <input type="number" min="1" max={s.shape[k - 1].to_string()} value={s.index[k - 1].to_string()}
                onchange={change} aria-label={format!("index along axis {k}")}/> }
        })
        .collect();
    html! {
        <>
        <h3>{ "Index" }<span class="key at">{ "the element" }</span></h3>
        <p class="index">{ inputs }</p>
        </>
    }
}

fn slice_controls(s: &State, set: &Callback<State>) -> Html {
    if s.rank() == 0 {
        return html! {};
    }
    let toggle = {
        let (s, set) = (s.clone(), set.clone());
        Callback::from(move |_: Event| {
            let mut t = s.clone();
            t.slice = match t.slice {
                Some(_) => None,
                None => Some(Slice { axis: 1, start: 1, count: 1 }),
            };
            set.emit(t);
        })
    };
    let body = match &s.slice {
        None => html! {},
        Some(sl) => {
            let axes: Html = (1..=s.rank()).map(|k| html! { <option value={k.to_string()} selected={k == sl.axis}>{ format!("axis {k}") }</option> }).collect();
            let len = s.shape[sl.axis - 1];
            html! {
                <p>
                    <select onchange={on_number(s, set, |t, n| if let Some(x) = &mut t.slice { x.axis = n as usize })} aria-label="slice axis">{ axes }</select>
                    { " from item " }
                    <input type="number" min="1" max={len.to_string()} value={sl.start.to_string()} aria-label="slice start"
                        onchange={on_number(s, set, |t, n| if let Some(x) = &mut t.slice { x.start = n })}/>
                    { ", " }
                    <input type="number" min="1" max={(len - sl.start + 1).to_string()} value={sl.count.to_string()} aria-label="slice count"
                        onchange={on_number(s, set, |t, n| if let Some(x) = &mut t.slice { x.count = n })}/>
                    { " items" }
                </p>
            }
        }
    };
    html! {
        <>
        <h3>
            <label><input type="checkbox" checked={s.slice.is_some()} onchange={toggle}/>{ " Slice" }</label>
            <span class="key in">{ "its elements" }</span>
        </h3>
        { body }
        </>
    }
}

fn view_controls(s: &State, set: &Callback<State>) -> Html {
    if s.rank() == 0 {
        return html! {};
    }
    let options = reshape_options(&s.shape);
    let current = match &s.view {
        View::None => 0,
        View::Transpose => 1,
        View::Reshape(z) => options.iter().position(|o| o == z).map_or(0, |i| i + 2),
    };
    let choices: Html = std::iter::once("none".to_string())
        .chain(std::iter::once("the transpose".to_string()))
        .chain(options.iter().map(|z| format!("reshaped to {}", shown_shape(z))))
        .enumerate()
        .map(|(i, label)| html! { <option value={i.to_string()} selected={i == current}>{ label }</option> })
        .collect();
    let change = on_number(s, set, move |t, n| {
        t.view = match n {
            0 => View::None,
            1 => View::Transpose,
            k => options.get(k as usize - 2).cloned().map_or(View::None, View::Reshape),
        }
    });
    html! {
        <>
        <h3>{ "View" }</h3>
        <p><select onchange={change} aria-label="view">{ choices }</select></p>
        </>
    }
}

/// The class of a cell at this memory address: the element at the index,
/// one of the slice's, or neither.
fn mark(addr: u64, shown: &Shown) -> &'static str {
    match (shown.at == Some(addr), shown.slice.contains(&addr)) {
        (true, true) => "cell at in",
        (true, false) => "cell at",
        (false, true) => "cell in",
        _ => "cell",
    }
}

/// A tensor of this shape drawn a matrix at a time: each cell's value
/// and memory address from `cell(position)`.
fn grid(shape: &[u32], shown: &Shown, cell: impl Fn(usize) -> Option<(String, u64)>) -> Html {
    let draw = |b: &Block| -> Html {
        let rows: Html = (0..b.rows)
            .map(|r| {
                let cols: Html = (0..b.cols)
                    .map(|c| match cell(b.first + (r * b.cols + c) as usize) {
                        Some((v, a)) => html! { <td class={mark(a, shown)} title={format!("address {a}")}>{ v }<sub>{ a }</sub></td> },
                        None => html! { <td class="cell">{ "?" }</td> },
                    })
                    .collect();
                html! { <tr>{ cols }</tr> }
            })
            .collect();
        html! { <figure>if !b.label.is_empty() { <figcaption>{ format!("index {}", b.label) }</figcaption> }<table class="grid">{ rows }</table></figure> }
    };
    html! { <div class="blocks">{ for blocks(shape).iter().map(draw) }</div> }
}

fn pictures(s: &State, shown: &Shown) -> Html {
    let values = |p: usize| shown.values.get(p).map(|v| (v.clone(), p as u64));
    let memory: Html = shown.values.iter().enumerate().map(|(p, v)| html! { <span class={mark(p as u64, shown)}><sub>{ p }</sub>{ v }</span> }).collect();
    let strides: Html = s
        .shape
        .iter()
        .zip(&shown.strides)
        .enumerate()
        .map(|(k, (l, st))| html! { <tr><td>{ k + 1 }</td><td>{ l }</td><td>{ st }</td></tr> })
        .collect();
    let formula = shown.at.map(|at| {
        let (text, sum) = offset_formula(&s.index, &shown.strides);
        let agree = if sum == at { "" } else { " (differs!)" };
        format!("index {}: address {text} = {at}{agree}", shown_shape(&s.index))
    });
    let view = s.view_shape().map(|z| {
        let cell = |p: usize| Some((shown.view_values.get(p)?.clone(), *shown.view.get(p)?));
        let what = match &s.view {
            View::Transpose => "The transpose".to_string(),
            _ => format!("Reshaped to {}", shown_shape(&z)),
        };
        html! {
            <section>
                <h3>{ format!("{what}: shape {}, strides {}", shown_shape(&z), shown_shape(&shown.view_strides.iter().map(|&x| x as u32).collect::<Vec<_>>())) }</h3>
                <p class="hint">{ "The same memory read in another order: each cell's small number is the address it reads." }</p>
                { grid(&z, shown, cell) }
            </section>
        }
    });
    html! {
        <>
        <div class="pair">
            <section>
                <h3>{ "The tensor t, a matrix at a time" }</h3>
                { grid(&s.shape, shown, values) }
            </section>
            <section>
                <h3>{ "Row-major strides" }</h3>
                if s.rank() == 0 { <p class="hint">{ "A scalar has no axes, so no strides." }</p> } else {
                    <table class="strides"><tr><th>{ "Axis" }</th><th>{ "Length" }</th><th>{ "Stride" }</th></tr>{ strides }</table>
                }
                if let Some(f) = formula { <p><code>{ f }</code></p> }
            </section>
        </div>
        <section>
            <h3>{ "Flat memory: one row of elements, each with its address (from 0)" }</h3>
            <p class="memory">{ memory }</p>
        </section>
        { view.unwrap_or_default() }
        </>
    }
}
