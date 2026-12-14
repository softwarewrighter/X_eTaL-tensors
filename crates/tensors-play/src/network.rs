//! A neural network as a succession of tensor shapes (the research's
//! Demo 5): a batch of inputs through dense layers (ReLU between them)
//! to the logits and a rank-0 loss, the layer sizes chosen. Each state
//! writes an X_eTaL program with the Neural library, [`program`], run on
//! the engine; lines appended to it (not shown) print every tensor's
//! shape, each layer's parameters and the loss, which [`play`] reads back.

/// The most multiply-adds a forward pass may take here (the research's
/// network takes 32 (784 128 + 128 10), 3.25 million).
pub const MAX_WORK: u64 = 4_000_000;

/// The most hidden layers.
pub const MAX_HIDDEN: usize = 3;

/// The examples in a batch, the values in each, the hidden layers'
/// widths (first first) and the classes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct State {
    pub batch: u32,
    pub input: u32,
    pub hidden: Vec<u32>,
    pub classes: u32,
}

impl Default for State {
    /// The research's network: 32 784 to 128 to 10.
    fn default() -> Self {
        State { batch: 32, input: 784, hidden: vec![128], classes: 10 }
    }
}

impl State {
    /// Each layer's input and output widths, input first.
    pub fn widths(&self) -> Vec<u64> {
        std::iter::once(self.input).chain(self.hidden.iter().copied()).chain([self.classes]).map(u64::from).collect()
    }

    /// The multiply-adds of a forward pass: the batch times each layer's
    /// inputs times its outputs.
    pub fn work(&self) -> u64 {
        self.batch as u64 * self.widths().windows(2).map(|w| w[0] * w[1]).sum::<u64>()
    }

    /// The state in range: a batch of 1 to 64, inputs 1 to 1024, at most
    /// 3 hidden layers of 1 to 512, 2 to 20 classes; then the batch made
    /// smaller until the forward pass is at most [`MAX_WORK`].
    pub fn normalized(mut self) -> Self {
        self.batch = self.batch.clamp(1, 64);
        self.input = self.input.clamp(1, 1024);
        self.hidden.truncate(MAX_HIDDEN);
        for h in &mut self.hidden {
            *h = (*h).clamp(1, 512);
        }
        self.classes = self.classes.clamp(2, 20);
        while self.batch > 1 && self.work() > MAX_WORK {
            self.batch -= 1;
        }
        self
    }

    /// The URL's hash: `#network&b=32&in=784&h=128.64&c=10`.
    pub fn hash(&self) -> String {
        let h = self.hidden.iter().map(u32::to_string).collect::<Vec<_>>().join(".");
        format!("#{ROUTE}&b={}&in={}&h={h}&c={}", self.batch, self.input, self.classes)
    }

    /// The names of the tensors the program binds, in order: `x`, the
    /// hidden layers' `h1`..., the logits `z`, and `loss`.
    pub fn names(&self) -> Vec<String> {
        let hidden = (1..=self.hidden.len()).map(|i| format!("h{i}"));
        std::iter::once("x".to_string()).chain(hidden).chain(["z".to_string(), "loss".to_string()]).collect()
    }
}

/// The page's route, the URL's `#network`.
pub const ROUTE: &str = "network";

/// Whether a hash names this page.
pub fn is_route(hash: &str) -> bool {
    crate::names(hash, ROUTE)
}

/// The state a hash carries ([`State::hash`] inverted), in range.
pub fn parse(hash: &str) -> State {
    let mut s = State::default();
    for (k, n) in crate::fields(hash, ROUTE) {
        match (k.as_str(), &n[..]) {
            ("b", [b]) => s.batch = *b as u32,
            ("in", [i]) => s.input = *i as u32,
            ("h", h) => s.hidden = h.iter().map(|x| *x as u32).collect(),
            ("c", [c]) => s.classes = *c as u32,
            _ => {}
        }
    }
    s.normalized()
}

/// The hidden widths typed (`128 64`, `128, 64` or `[128,64]`; empty
/// for none), or None when a word is not a whole number.
pub fn widths_of(text: &str) -> Option<Vec<u32>> {
    text.split(|c: char| c.is_whitespace() || c == ',' || c == '[' || c == ']').filter(|w| !w.is_empty()).map(|w| w.parse().ok()).collect()
}

/// The scale of a layer's random weights: sqrt(6 / inputs), He's
/// uniform initialization for a layer followed by ReLU.
fn scale(inputs: u64) -> String {
    format!("{:.3}", (6.0 / inputs as f64).sqrt())
}

/// The program a state writes.
pub fn program(st: &State) -> String {
    let w = st.widths();
    let n = w.len() - 1;
    let names = st.names();
    let b = st.batch as u64;
    let mut p = String::from("# A neural network as a succession of tensor shapes: its controls wrote this program.\n\"nn:\" u_se< \"Neural\"\n");
    p += &format!("### The input: a batch of {b} examples of {} values each, {} (random, from -1 to 1)\n", w[0], crate::bracketed(&[b, w[0]]));
    p += &format!("x := {}\n", crate::uniform(&[b, w[0]], ""));
    for i in 1..=n {
        let (from, to) = (w[i - 1], w[i]);
        let last = i == n;
        let what = if last { format!("the output: dense, {from} to {to}, the logits {}", crate::bracketed(&[b, to])) } else { format!("dense, {from} to {to}, then ReLU, {}", crate::bracketed(&[b, to])) };
        p += &format!("### Layer {i}, {what}; weights {} and bias {}\n", crate::bracketed(&[from, to]), crate::bracketed(&[to]));
        p += &format!("w{i} := {}\nb{i} := {to} r_eshape 0.0\n", crate::uniform(&[from, to], &scale(from)));
        let dense = format!("nn:d_ense ({}, w{i}, b{i})", names[i - 1]);
        p += &match last {
            true => format!("z := {dense}\n"),
            false => format!("{} := nn:r_elu {dense}\n", names[i]),
        };
    }
    p += &format!("### The loss: cross-entropy against a label per example (1 to {}), rank 0\n", st.classes);
    p += &format!("y := {b} r_eshape r_ange {}\nloss := z nn:c_rossEntropy y\nloss\n", st.classes);
    p += "### The parameters: every weight and bias\n";
    let layers: Vec<String> = (1..=n).map(|i| format!("e_nclose (w{i}, b{i})")).collect();
    let (last, rest) = layers.split_last().unwrap_or((&layers[0], &[]));
    let mut all: String = rest.iter().map(|l| format!("({l}) c_at ")).collect();
    all += last;
    p += &format!("nn:p_arameters {all}\n");
    p
}

const MARK: &str = "@@nn ";

/// What the page shows of a state's run: its output and error, each
/// tensor's shape by name, each layer's parameters and their total, the
/// loss and each example's predicted class.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Shown {
    pub out: String,
    pub err: String,
    pub shapes: Vec<(String, Vec<u64>)>,
    pub params: Vec<u64>,
    pub total: u64,
    pub loss: Option<f64>,
    pub predictions: Vec<u32>,
}

/// Run a state's program with its probes and read them back.
pub fn play(st: &State) -> Shown {
    let mut probes = program(st);
    for name in st.names() {
        probes += &format!("\"{MARK}shape:{name} \" c_at f_ormat s_hape {name}\n");
    }
    for i in 1..st.widths().len() {
        probes += &format!("\"{MARK}p{i} \" c_at f_ormat nn:p_arameters e_nclose (w{i}, b{i})\n");
    }
    probes += &format!("\"{MARK}loss \" c_at f_ormat loss\n\"{MARK}pred \" c_at f_ormat nn:a_rgmax z\n");
    let ran = crate::run(&probes);
    let (out, found) = crate::probed(&ran.out, MARK);
    let shapes: Vec<(String, Vec<u64>)> = found
        .iter()
        .filter_map(|(k, v)| k.strip_prefix("shape:").map(|n| (n.to_string(), crate::numbers(v))))
        .collect();
    let params: Vec<u64> = (1..st.widths().len()).map(|i| crate::found(&found, &format!("p{i}")).parse().unwrap_or_default()).collect();
    Shown {
        out,
        err: ran.err,
        total: params.iter().sum(),
        shapes,
        params,
        loss: crate::found(&found, "loss").parse().ok(),
        predictions: crate::numbers(crate::found(&found, "pred")),
    }
}
