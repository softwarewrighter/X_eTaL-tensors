//! The convolution explorer (the research's Demo 4): an image with a
//! bright square, a kernel, a stride, a padding, and channel, output
//! channel and batch counts. A state writes an X_eTaL program
//! ([`program`]) with Conv: the output size, the feature map, and the
//! shapes from [H,W] to [B,C,H,W], [O,C,KH,KW] and [B,O,Hout,Wout]. Lines
//! appended to it (not shown) print the padded image, each window's
//! elements (`i_m2col`, one column per window) and the feature map,
//! which [`play`] reads back so the page can move the kernel across
//! the image window by window.

/// A kernel: its name, its size (square) and its weights, row by row.
pub struct Kernel {
    pub name: &'static str,
    pub size: u32,
    pub weights: &'static [i64],
}

pub const KERNELS: [Kernel; 5] = [
    Kernel { name: "edges (the Laplacian)", size: 3, weights: &[0, -1, 0, -1, 4, -1, 0, -1, 0] },
    Kernel { name: "vertical edges (Sobel)", size: 3, weights: &[-1, 0, 1, -2, 0, 2, -1, 0, 1] },
    Kernel { name: "blur (a 3 by 3 box)", size: 3, weights: &[1, 1, 1, 1, 1, 1, 1, 1, 1] },
    Kernel { name: "sharpen", size: 3, weights: &[0, -1, 0, -1, 5, -1, 0, -1, 0] },
    Kernel { name: "a 2 by 2 box", size: 2, weights: &[1, 1, 1, 1] },
];

/// What the controls say: the image's side (3 to 8), the kernel (an
/// index of [`KERNELS`]), stride (1 to 3), padding (0 to 2), input
/// channels (1 to 3), output channels (1 or 2), batch (1 to 3), and
/// the window shown (from 0, row by row over the output).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct State {
    pub size: u32,
    pub kernel: usize,
    pub stride: u32,
    pub padding: u32,
    pub channels: u32,
    pub outs: u32,
    pub batch: u32,
    pub window: usize,
}

impl Default for State {
    fn default() -> Self {
        State { size: 5, kernel: 0, stride: 1, padding: 0, channels: 1, outs: 1, batch: 1, window: 0 }
    }
}

/// The output's side: 1 + (size + 2 padding - kernel) / stride.
pub fn out_len(s: &State) -> u32 {
    1 + (s.size + 2 * s.padding - KERNELS[s.kernel].size) / s.stride
}

impl State {
    /// The state in range; the image at least as large as the kernel;
    /// the window inside the output.
    pub fn normalized(mut self) -> Self {
        self.kernel = self.kernel.min(KERNELS.len() - 1);
        self.size = self.size.clamp(KERNELS[self.kernel].size.max(3), 8);
        self.stride = self.stride.clamp(1, 3);
        self.padding = self.padding.min(2);
        self.channels = self.channels.clamp(1, 3);
        self.outs = self.outs.clamp(1, 2);
        self.batch = self.batch.clamp(1, 3);
        let n = out_len(&self) as usize;
        self.window = self.window.min(n * n - 1);
        self
    }

    /// Whether the tensors are the simple [H,W] and [KH,KW] (one image,
    /// one channel, one output channel) rather than rank 4.
    pub fn plain(&self) -> bool {
        self.channels == 1 && self.outs == 1 && self.batch == 1
    }

    /// The URL's hash: `#convolution&size=5&kernel=0&stride=1&pad=0&c=1&o=1&b=1&at=0`.
    pub fn hash(&self) -> String {
        format!(
            "#{ROUTE}&size={}&kernel={}&stride={}&pad={}&c={}&o={}&b={}&at={}",
            self.size, self.kernel, self.stride, self.padding, self.channels, self.outs, self.batch, self.window
        )
    }
}

/// The page's route, the URL's `#convolution`.
pub const ROUTE: &str = "convolution";

/// Whether a hash names this page.
pub fn is_route(hash: &str) -> bool {
    let h = hash.trim_start_matches('#');
    h == ROUTE || h.starts_with(&format!("{ROUTE}&"))
}

/// The state a hash carries ([`State::hash`] inverted), in range.
pub fn parse(hash: &str) -> State {
    let h = hash.trim_start_matches('#');
    let mut s = State::default();
    let Some(rest) = h.strip_prefix(ROUTE).and_then(|r| r.strip_prefix('&')) else {
        return s;
    };
    for part in rest.split('&') {
        let Some((k, v)) = part.split_once('=') else { continue };
        let Ok(n) = v.parse::<u32>() else { continue };
        match k {
            "size" => s.size = n,
            "kernel" => s.kernel = n as usize,
            "stride" => s.stride = n,
            "pad" => s.padding = n,
            "c" => s.channels = n,
            "o" => s.outs = n,
            "b" => s.batch = n,
            "at" => s.window = n as usize,
            _ => {}
        }
    }
    s.normalized()
}

/// The picture: 9 in a centered square, 0 around it, row by row, rows
/// two spaces apart.
fn picture(size: u32) -> String {
    let (lo, hi) = (size / 4, size - size / 4);
    (0..size)
        .map(|r| (0..size).map(|c| if (lo..hi).contains(&r) && (lo..hi).contains(&c) { "9" } else { "0" }).collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join("  ")
}

fn weights(k: &Kernel) -> String {
    k.weights.chunks(k.size as usize).map(|r| r.iter().map(i64::to_string).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("  ")
}

/// The program a state writes: the image, the kernel (and the weights
/// for several channels), the output size, the feature map and its shape.
pub fn program(st: &State) -> String {
    let st = st.normalized();
    let k = &KERNELS[st.kernel];
    let (h, ks, sd, pd) = (st.size, k.size, st.stride, st.padding);
    let mut p = String::from("# The convolution explorer: its controls wrote this program.\n\"cv:\" u_se< \"Conv\"\n");
    if st.plain() {
        p += &format!("### A {h} by {h} grayscale image, [H,W]: a bright square on a dark ground\nx := {h} {h} r_eshape {}\n", picture(h));
    } else {
        p += &format!(
            "### A batch of {} image{} of {} channel{}, {h} by {h}, [B,C,H,W]: every channel the same picture, a bright square on a dark ground\nx := {} {} {h} {h} r_eshape {}\n",
            st.batch,
            if st.batch == 1 { "" } else { "s" },
            st.channels,
            if st.channels == 1 { "" } else { "s" },
            st.batch,
            st.channels,
            picture(h)
        );
    }
    p += &format!("### The kernel, [{ks},{ks}]: {}\nk := {ks} {ks} r_eshape {}\n", k.name, weights(k));
    if !st.plain() {
        let n = st.channels * ks * ks;
        match st.outs {
            1 => p += &format!(
                "### The weights, [O,C,KH,KW]: one output channel, the kernel on each input channel\nw := 1 {} {ks} {ks} r_eshape r_avel k\n",
                st.channels
            ),
            _ => p += &format!(
                "### The weights, [O,C,KH,KW]: output channel 1 the kernel on each input channel, channel 2 its transpose\nw := 2 {} {ks} {ks} r_eshape ({n} r_eshape r_avel k) c_at {n} r_eshape r_avel o_\\ k\n",
                st.channels
            ),
        }
    }
    p += &format!(
        "### Stride {sd} and padding {pd}: each side of the output is 1 + ({h} + 2*{pd} - {ks}) / {sd}, rounded down\n{ks} {sd} {pd} cv:o_utSize {h}\n"
    );
    match st.plain() {
        true => p += &format!(
            "### The feature map, [Hout,Wout]: the kernel laid on each window in turn, its products summed\ny := {sd} {pd} cv:c_onv (x, k)\n"
        ),
        false => p += &format!(
            "### The feature maps, [B,O,Hout,Wout]: each output channel's weights laid on each window, summed over the input channels\ny := {sd} {pd} cv:c_onv (x, w)\n"
        ),
    }
    p += "y\ns_hape y\n";
    p
}

const MARK: &str = "@@cv ";

fn probes(st: &State) -> String {
    let line = |name: &str, expr: &str| format!("\"{MARK}{name} \" c_at f_ormat {expr}\n");
    let k = KERNELS[st.kernel].size;
    let x1 = if st.plain() { "x" } else { "(1 s_elect 1 s_elect x)" };
    let mut p = line("padded", &format!("r_avel {} cv:p_ad {x1}", st.padding));
    p += &line("columns", &format!("r_avel ({} {}, {k} {k}) cv:i_m2col {x1}", st.stride, st.padding));
    p += &line("y", "r_avel y");
    p += &line("xshape", "s_hape x");
    p += &line("wshape", if st.plain() { "s_hape k" } else { "s_hape w" });
    p += &line("yshape", "s_hape y");
    p += &line("outlen", &format!("{k} {} {} cv:o_utSize {}", st.stride, st.padding, st.size));
    p
}

/// What the page shows of a state's run: the output and error; the
/// first image's first channel, padded, row by row; i_m2col's matrix
/// (a row per kernel position, a column per window); the feature maps;
/// the image's, weights' and output's shapes; the output's side.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Shown {
    pub out: String,
    pub err: String,
    pub padded: Vec<i64>,
    pub columns: Vec<i64>,
    pub y: Vec<i64>,
    pub x_shape: Vec<u32>,
    pub w_shape: Vec<u32>,
    pub y_shape: Vec<u32>,
    pub out_len: u32,
}

/// Run a state's program, its probes appended, and read what they print.
pub fn play(st: &State) -> Shown {
    let st = st.normalized();
    let ran = crate::run(&format!("{}{}", program(&st), probes(&st)));
    let (out, found) = crate::probed(&ran.out, MARK);
    let mut shown = Shown { out, err: ran.err, ..Shown::default() };
    let ints = |v: &str| v.split_whitespace().filter_map(|n| n.parse().ok()).collect::<Vec<i64>>();
    let lens = |v: &str| v.split_whitespace().filter_map(|n| n.parse().ok()).collect::<Vec<u32>>();
    for (name, v) in found {
        match name.as_str() {
            "padded" => shown.padded = ints(&v),
            "columns" => shown.columns = ints(&v),
            "y" => shown.y = ints(&v),
            "xshape" => shown.x_shape = lens(&v),
            "wshape" => shown.w_shape = lens(&v),
            "yshape" => shown.y_shape = lens(&v),
            "outlen" => shown.out_len = lens(&v).first().copied().unwrap_or(0),
            _ => {}
        }
    }
    shown
}

/// The padded image's cells (row, column, from 0) under window `w`.
pub fn window_cells(st: &State, w: usize) -> Vec<(u32, u32)> {
    let n = out_len(st) as usize;
    let (top, left) = ((w / n) as u32 * st.stride, (w % n) as u32 * st.stride);
    let k = KERNELS[st.kernel].size;
    (0..k).flat_map(|r| (0..k).map(move |c| (top + r, left + c))).collect()
}

/// Window `w`'s elements, row by row: column `w` of i_m2col's matrix.
pub fn window_values(st: &State, shown: &Shown, w: usize) -> Vec<i64> {
    let n = out_len(st) as usize;
    let k = KERNELS[st.kernel].size as usize;
    (0..k * k).filter_map(|r| shown.columns.get(r * n * n + w).copied()).collect()
}

/// A window's products written out (`0*0 + 9*4 + ...`) and their sum.
pub fn breakdown(values: &[i64], weights: &[i64]) -> (String, i64) {
    let text = values.iter().zip(weights).map(|(v, w)| format!("{v}*{w}")).collect::<Vec<_>>().join(" + ");
    (text, values.iter().zip(weights).map(|(v, w)| v * w).sum())
}
