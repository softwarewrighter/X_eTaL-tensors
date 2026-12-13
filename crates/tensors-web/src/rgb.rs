//! RGB images as tensors (the research's Demo 2): an 8 by 8 picture of
//! shape 8 8 3; sliders for each channel's gain, brightness and
//! contrast, a crop, gray and the stored layout write the X_eTaL
//! program beside them, which runs here; the page paints what it
//! printed: the image as colored cells, its red, green and blue
//! matrices, gray, and the first elements in memory as stored. The
//! state rides in the URL's hash (`#rgb&gain=100.100.100&...`).

use tensors_play::decorated_lines;
use tensors_play::rgb::{Shown, State, parse, play, program};
pub use tensors_play::rgb::{ROUTE, is_route};
use wasm_bindgen::JsCast;
use web_sys::HtmlInputElement;
use yew::prelude::*;

/// The page, opened in the state the URL's hash carries.
#[function_component(Rgb)]
pub fn rgb() -> Html {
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
    let drawn: Html = decorated_lines(&program(&s))
        .into_iter()
        .map(|l| html! { <div class="line">{ Html::from_html_unchecked(AttrValue::from(l)) }{ "\n" }</div> })
        .collect();
    let z = &shown.shape;
    html! {
        <main class="playground rgb">
            <h1>{ "RGB images as tensors" }</h1>
            <p>{ "A color image is a rank-3 tensor: height, width and a channel axis of red, green and blue. Move a slider and the program on the right changes and runs here in your browser; the pictures are what it printed." }</p>
            <p class="summary">{ format!("Shape [{}], Rank {}, Elements {}", z.iter().map(u32::to_string).collect::<Vec<_>>().join(","), z.len(), z.iter().product::<u32>()) }
                <span class="hint">{ if s.chw { " (stored CHW)" } else { " (stored HWC)" } }</span></p>
            <div class="pair">
                <section class="controls">{ controls(&s, &set) }</section>
                <section>
                    <h3>{ "The program the controls wrote" }</h3>
                    <pre class="src">{ drawn }</pre>
                    <h3>{ "What it printed" }</h3>
                    <pre class="out">{ &shown.out }<span class="err">{ &shown.err }</span></pre>
                </section>
            </div>
            if shown.err.is_empty() { { pictures(&s, &shown) } }
            <p class="hint">{ "The state is in the address: copy it to share this image." }</p>
        </main>
    }
}

/// A slider (or number input) whose value goes into the state by `f`.
fn input(s: &State, set: &Callback<State>, kind: &'static str, (min, max, step): (i32, i32, i32), value: i32, label: String, f: fn(&mut State, i32)) -> Html {
    let (st, set) = (*s, set.clone());
    let change = Callback::from(move |e: InputEvent| {
        if let Some(n) = e.target().and_then(|t| t.dyn_into::<HtmlInputElement>().ok()).and_then(|i| i.value().parse().ok()) {
            let mut t = st;
            f(&mut t, n);
            set.emit(t);
        }
    });
    html! { <input type={kind} min={min.to_string()} max={max.to_string()} step={step.to_string()} value={value.to_string()} oninput={change} aria-label={label}/> }
}

fn controls(s: &State, set: &Callback<State>) -> Html {
    let pct = (0, 200, 10);
    let names = ["red", "green", "blue"];
    let gains: Html = (0..3)
        .map(|k| {
            let f: fn(&mut State, i32) = match k {
                0 => |t, n| t.gain[0] = n.max(0) as u32,
                1 => |t, n| t.gain[1] = n.max(0) as u32,
                _ => |t, n| t.gain[2] = n.max(0) as u32,
            };
            html! {
                <p class={format!("slider {}", names[k])}>
                    <span class="name">{ names[k] }</span>
                    { input(s, set, "range", pct, s.gain[k] as i32, format!("{} gain", names[k]), f) }
                    <span class="val">{ format!("{}%", s.gain[k]) }</span>
                </p>
            }
        })
        .collect();
    let c = s.crop;
    let crop = |label: &str, v: u32, f: fn(&mut State, i32)| -> Html {
        html! { <label>{ label }{ input(s, set, "number", (1, 8, 1), v as i32, format!("crop {}", label.trim()), f) }</label> }
    };
    let toggle = |f: fn(&mut State)| {
        let (st, set) = (*s, set.clone());
        Callback::from(move |_: Event| {
            let mut t = st;
            f(&mut t);
            set.emit(t);
        })
    };
    html! {
        <>
        <h3>{ "Channel gains" }<span class="hint small">{ "a vector of 3, broadcast along the channel axis" }</span></h3>
        { gains }
        <h3>{ "Brightness and contrast" }</h3>
        <p class="slider"><span class="name">{ "brightness" }</span>{ input(s, set, "range", (-100, 100, 10), s.brightness, "brightness".into(), |t, n| t.brightness = n) }<span class="val">{ format!("{:+}", s.brightness) }</span></p>
        <p class="slider"><span class="name">{ "contrast" }</span>{ input(s, set, "range", pct, s.contrast as i32, "contrast".into(), |t, n| t.contrast = n.max(0) as u32) }<span class="val">{ format!("{}%", s.contrast) }</span></p>
        <h3>{ "Crop" }<span class="hint small">{ "a slice along height and width" }</span></h3>
        <p class="crop">
            { crop("top ", c.top, |t, n| t.crop.top = n.max(1) as u32) }
            { crop("left ", c.left, |t, n| t.crop.left = n.max(1) as u32) }
            { crop("rows ", c.height, |t, n| t.crop.height = n.max(1) as u32) }
            { crop("columns ", c.width, |t, n| t.crop.width = n.max(1) as u32) }
        </p>
        <h3>{ "Gray and layout" }</h3>
        <p><label><input type="checkbox" checked={s.gray} onchange={toggle(|t| t.gray = !t.gray)}/>{ " gray, a contraction over the channels" }</label></p>
        <p><label><input type="checkbox" checked={s.chw} onchange={toggle(|t| t.chw = !t.chw)}/>{ " stored channels first (CHW), a permute" }</label></p>
        <p><button class="small plain" onclick={{ let set = set.clone(); Callback::from(move |_| set.emit(State::default())) }}>{ "Reset" }</button></p>
        </>
    }
}

/// Cells of `h` by `w` values, each colored by `color(value)`.
fn cells(h: usize, w: usize, values: &[u32], numbers: bool, color: impl Fn(&[u32]) -> String, per: usize) -> Html {
    let rows: Html = (0..h)
        .map(|r| {
            let cols: Html = (0..w)
                .map(|c| {
                    let i = (r * w + c) * per;
                    let v = values.get(i..i + per).unwrap_or(&[]);
                    html! { <td style={format!("background:{}", color(v))} class="px">
                        if numbers { { v.first().copied().unwrap_or_default() } }</td> }
                })
                .collect();
            html! { <tr>{ cols }</tr> }
        })
        .collect();
    html! { <table class="pixels">{ rows }</table> }
}

fn pictures(s: &State, shown: &Shown) -> Html {
    let (h, w) = (shown.height, shown.width);
    let plane = |k: usize| shown.channels.get(k * h * w..(k + 1) * h * w).unwrap_or(&[]).to_vec();
    let rgb = |v: &[u32]| match v {
        [r, g, b] => format!("rgb({r},{g},{b})"),
        _ => "white".to_string(),
    };
    let tint = |k: usize| {
        move |v: &[u32]| {
            let x = v.first().copied().unwrap_or(0);
            let mut c = [0; 3];
            c[k] = x;
            format!("rgb({},{},{})", c[0], c[1], c[2])
        }
    };
    let grayish = |v: &[u32]| {
        let x = v.first().copied().unwrap_or(0);
        format!("rgb({x},{x},{x})")
    };
    let (memory, per_plane) = match s.chw {
        false => (&shown.image, None),
        true => (&shown.channels, Some(h * w)),
    };
    let strip: Html = memory
        .iter()
        .take(24)
        .enumerate()
        .map(|(i, v)| {
            let k = per_plane.map_or(i % 3, |n| i / n);
            html! { <span class={format!("cell ch{k}")}><sub>{ i }</sub>{ v }</span> }
        })
        .collect();
    let names = ["Red", "Green", "Blue"];
    html! {
        <>
        <div class="images">
            <figure><figcaption>{ format!("The image, {h} by {w}") }</figcaption>{ cells(h, w, &shown.image, false, rgb, 3) }</figure>
            { for (0..3).map(|k| html! {
                <figure><figcaption>{ format!("{} channel, {} s_elect chw", names[k], k + 1) }</figcaption>{ cells(h, w, &plane(k), true, tint(k), 1) }</figure>
            }) }
            if s.gray { <figure><figcaption>{ "Gray, the contraction" }</figcaption>{ cells(h, w, &shown.gray, true, grayish, 1) }</figure> }
        </div>
        <section>
            <h3>{ if s.chw { "In memory, CHW: the whole red plane, then green, then blue (the first 24)" } else { "In memory, HWC: red, green, blue for each pixel in turn (the first 24)" } }</h3>
            <p class="memory">{ strip }</p>
        </section>
        </>
    }
}
