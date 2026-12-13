//! The convolution explorer (the research's Demo 4): the kernel, stride,
//! padding, channels, output channels and batch write a Conv program,
//! run here; the page moves the kernel across the (padded) image window
//! by window, each window's products written out beside the feature
//! map, with the output size formula and the tensors' shapes. The
//! state rides in the URL's hash (`#convolution&size=5&kernel=0&...`).

use gloo_timers::callback::Timeout;
use tensors_play::conv::{KERNELS, Shown, State, breakdown, out_len, parse, play, program, window_cells, window_values};
pub use tensors_play::conv::{ROUTE, is_route};
use wasm_bindgen::JsCast;
use web_sys::{HtmlInputElement, HtmlSelectElement};
use yew::prelude::*;

fn shown_shape(z: &[u32]) -> String {
    format!("[{}]", z.iter().map(u32::to_string).collect::<Vec<_>>().join(","))
}

/// The page, opened in the state the URL's hash carries.
#[function_component(Convolution)]
pub fn convolution() -> Html {
    let st = use_state(|| parse(&crate::current_hash()));
    let playing = use_state(|| false);
    // The program runs again only when something but the window changes.
    let key = State { window: 0, ..*st };
    let shown = use_memo(key, play);
    let set = {
        let st = st.clone();
        Callback::from(move |s: State| {
            let s = s.normalized();
            crate::set_hash(&s.hash());
            st.set(s);
        })
    };
    {
        // Playing: the next window every 700 ms, around again at the end.
        let set = set.clone();
        use_effect_with((*st, *playing), move |(s, on)| {
            let t = on.then(|| {
                let s = *s;
                Timeout::new(700, move || {
                    let n = (out_len(&s) * out_len(&s)) as usize;
                    set.emit(State { window: (s.window + 1) % n, ..s });
                })
            });
            move || drop(t)
        });
    }
    let s = *st;
    html! {
        <main class="playground convolution">
            <h1>{ "The convolution explorer" }</h1>
            <p>{ "A kernel slides across an image; at each window its weights times the pixels under it, summed, give one number of the feature map. Change the kernel, stride, padding, channels and batch: each change writes the program on the right and runs it here." }</p>
            <div class="pair">
                <section class="controls">{ controls(&s, &set) }{ shapes(&s, &shown) }</section>
                <section>
                    <h3>{ "The program the controls wrote" }</h3>
                    { crate::program_view(&program(&s)) }
                    <h3>{ "What it printed" }</h3>
                    <pre class="out">{ &shown.out }<span class="err">{ &shown.err }</span></pre>
                </section>
            </div>
            if shown.err.is_empty() { { windows(&s, &shown, &set, &playing) } }
            <p class="hint">{ "The state is in the address: copy it to share this convolution." }</p>
        </main>
    }
}

fn number(e: &Event) -> Option<u32> {
    let t = e.target()?;
    let v = match t.clone().dyn_into::<HtmlInputElement>() {
        Ok(i) => i.value(),
        Err(_) => t.dyn_into::<HtmlSelectElement>().ok()?.value(),
    };
    v.parse().ok()
}

fn on(s: &State, set: &Callback<State>, f: fn(&mut State, u32)) -> Callback<Event> {
    let (s, set) = (*s, set.clone());
    Callback::from(move |e: Event| {
        if let Some(n) = number(&e) {
            let mut t = s;
            f(&mut t, n);
            set.emit(t);
        }
    })
}

fn pick(label: &str, from: u32, to: u32, at: u32, change: Callback<Event>) -> Html {
    let options: Html = (from..=to).map(|k| html! { <option value={k.to_string()} selected={k == at}>{ k }</option> }).collect();
    html! { <label class="pick">{ format!("{label} ") }<select aria-label={label.to_string()} onchange={change}>{ options }</select></label> }
}

fn controls(s: &State, set: &Callback<State>) -> Html {
    let kernels: Html = KERNELS
        .iter()
        .enumerate()
        .map(|(i, k)| html! { <option value={i.to_string()} selected={i == s.kernel}>{ format!("{} ({} by {})", k.name, k.size, k.size) }</option> })
        .collect();
    html! {
        <>
        <h3>{ "Kernel" }</h3>
        <p><select aria-label="kernel" onchange={on(s, set, |t, n| t.kernel = n as usize)}>{ kernels }</select></p>
        <h3>{ "Image, stride and padding" }</h3>
        <p>
            { pick("image side", 3, 8, s.size, on(s, set, |t, n| t.size = n)) }
            { pick("stride", 1, 3, s.stride, on(s, set, |t, n| t.stride = n)) }
            { pick("padding", 0, 2, s.padding, on(s, set, |t, n| t.padding = n)) }
        </p>
        <h3>{ "Channels and batch" }</h3>
        <p>
            { pick("input channels", 1, 3, s.channels, on(s, set, |t, n| t.channels = n)) }
            { pick("output channels", 1, 2, s.outs, on(s, set, |t, n| t.outs = n)) }
            { pick("batch", 1, 3, s.batch, on(s, set, |t, n| t.batch = n)) }
        </p>
        </>
    }
}

fn shapes(s: &State, shown: &Shown) -> Html {
    let k = KERNELS[s.kernel].size;
    let (image, weights, out) = match s.plain() {
        true => ("Grayscale image [H,W]", "Kernel [KH,KW]", "Feature map [Hout,Wout]"),
        false => ("Image batch [B,C,H,W]", "Weights [O,C,KH,KW]", "Feature maps [B,O,Hout,Wout]"),
    };
    html! {
        <>
        <h3>{ "Shapes" }</h3>
        <table class="strides">
            <tr><th>{ "Tensor" }</th><th>{ "Shape" }</th></tr>
            <tr><td>{ image }</td><td><code>{ shown_shape(&shown.x_shape) }</code></td></tr>
            <tr><td>{ weights }</td><td><code>{ shown_shape(&shown.w_shape) }</code></td></tr>
            <tr><td>{ out }</td><td><code>{ shown_shape(&shown.y_shape) }</code></td></tr>
        </table>
        <p><code>{ format!("Hout = 1 + ({} + 2*{} - {k}) / {}, rounded down = {}", s.size, s.padding, s.stride, shown.out_len) }</code></p>
        </>
    }
}

/// A grid of `n` by `n` numbers; `class(position)` marks cells.
fn grid(n: usize, values: &[i64], class: impl Fn(usize) -> &'static str) -> Html {
    let rows: Html = (0..n)
        .map(|r| {
            let cols: Html = (0..n).map(|c| html! { <td class={class(r * n + c)}>{ values.get(r * n + c).copied().unwrap_or_default() }</td> }).collect();
            html! { <tr>{ cols }</tr> }
        })
        .collect();
    html! { <table class="grid">{ rows }</table> }
}

fn windows(s: &State, shown: &Shown, set: &Callback<State>, playing: &UseStateHandle<bool>) -> Html {
    let n = out_len(s) as usize;
    let side = (s.size + 2 * s.padding) as usize;
    let w = s.window.min(n * n - 1);
    let cells = window_cells(s, w);
    let p = s.padding as usize;
    let image_class = move |i: usize| {
        let (r, c) = ((i / side) as u32, (i % side) as u32);
        let under = cells.contains(&(r, c));
        let pad = (r as usize) < p || (c as usize) < p || r as usize >= side - p || c as usize >= side - p;
        match (under, pad) {
            (true, true) => "cell in pad",
            (true, false) => "cell in",
            (false, true) => "cell pad",
            _ => "cell",
        }
    };
    let k = &KERNELS[s.kernel];
    let (text, sum) = breakdown(&window_values(s, shown, w), k.weights);
    let maps: Html = (0..s.outs as usize)
        .map(|o| {
            let plane = shown.y.get(o * n * n..(o + 1) * n * n).unwrap_or(&[]).to_vec();
            let caption = if s.plain() { "The feature map".to_string() } else { format!("Image 1, output channel {}", o + 1) };
            html! { <figure><figcaption>{ caption }</figcaption>{ grid(n, &plane, move |i| if i == w { "cell at" } else { "cell" }) }</figure> }
        })
        .collect();
    let step = |d: isize| {
        let (s, set) = (*s, set.clone());
        Callback::from(move |_| set.emit(State { window: ((s.window as isize + d).rem_euclid((n * n) as isize)) as usize, ..s }))
    };
    let toggle = {
        let playing = playing.clone();
        Callback::from(move |_| playing.set(!*playing))
    };
    let y0 = shown.y.get(w).copied().unwrap_or_default();
    html! {
        <section>
            <h3>{ format!("Window {} of {}: row {}, column {} of the output", w + 1, n * n, w / n + 1, w % n + 1) }</h3>
            <p class="buttons">
                <button class="small plain" onclick={step(-1)}>{ "Previous" }</button>
                <button class="small" onclick={toggle}>{ if **playing { "Pause" } else { "Play" } }</button>
                <button class="small plain" onclick={step(1)}>{ "Next" }</button>
            </p>
            <div class="images">
                <figure><figcaption>{ if s.padding > 0 { format!("The image, padded by {}", s.padding) } else { "The image".to_string() } }
                    { if s.plain() { "" } else { " (image 1, channel 1)" } }</figcaption>{ grid(side, &shown.padded, image_class) }</figure>
                <figure><figcaption>{ "The kernel" }</figcaption>{ grid(k.size as usize, k.weights, |_| "cell") }</figure>
                { maps }
            </div>
            if s.channels == 1 {
                <p><code>{ format!("{text} = {sum}") }</code>{ if sum == y0 { "" } else { " (differs!)" } }</p>
            } else {
                <p class="hint">{ format!("With {} input channels each output value sums this window over every channel: here {} times channel 1's {sum}, {y0}.", s.channels, s.channels) }</p>
            }
        </section>
    }
}
