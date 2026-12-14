//! The memory calculator: the bytes a tensor's data takes for its shape
//! and precision, and its share of a device's memory. Each state writes
//! an X_eTaL program with the Layout library, [`program`], run on the
//! engine; lines appended to it (not shown) print the numbers, which
//! [`play`] reads back.

/// The precisions offered, in bits an element, with their names.
pub const BITS: [(u32, &str); 4] = [(32, "FP32"), (16, "FP16 or BF16"), (8, "INT8"), (4, "INT4")];

/// The device memories offered, in GiB.
pub const DEVICES: [u32; 8] = [6, 8, 12, 16, 24, 40, 48, 80];

/// The most axes, and the most elements (so that the bits fit in an Int).
pub const MAX_RANK: usize = 6;
pub const MAX_ELEMENTS: u64 = 1_000_000_000_000_000;

/// Shapes to start from, with what each is.
pub const PRESETS: [(&str, &[u64]); 5] = [
    ("an attention tensor: batch 4, heads 32, sequence 2048, head dimension 128", &[4, 32, 2048, 128]),
    ("a batch of 32 RGB images of 224 by 224, channels first", &[32, 3, 224, 224]),
    ("a 4096 by 4096 weight matrix", &[4096, 4096]),
    ("a KV cache: K and V, 32 layers, batch 1, 32 heads, 4096 tokens, dimension 128", &[2, 32, 1, 32, 4096, 128]),
    ("7 billion parameters", &[7_000_000_000]),
];

/// The tensor's shape, the bits an element and the device's GiB.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct State {
    pub shape: Vec<u64>,
    pub bits: u32,
    pub gib: u32,
}

impl Default for State {
    /// The research's attention tensor in FP16, on a 24 GiB device.
    fn default() -> Self {
        State { shape: vec![4, 32, 2048, 128], bits: 16, gib: 24 }
    }
}

impl State {
    /// The state in range: a shape [`shape_of`] accepts (the default's
    /// otherwise), bits and GiB among those offered (16 and 24 otherwise).
    pub fn normalized(mut self) -> Self {
        if shape_of(&self.shape.iter().map(u64::to_string).collect::<Vec<_>>().join(" ")).is_none() {
            self.shape = State::default().shape;
        }
        if !BITS.iter().any(|(b, _)| *b == self.bits) {
            self.bits = 16;
        }
        if !DEVICES.contains(&self.gib) {
            self.gib = 24;
        }
        self
    }

    /// The URL's hash: `#memory&shape=4.32.2048.128&bits=16&gib=24`.
    pub fn hash(&self) -> String {
        let z = self.shape.iter().map(u64::to_string).collect::<Vec<_>>().join(".");
        format!("#{ROUTE}&shape={z}&bits={}&gib={}", self.bits, self.gib)
    }
}

/// A shape typed (`4 32 2048 128`, with commas or brackets or not): 1
/// to 6 lengths, none 0, at most [`MAX_ELEMENTS`] elements; None
/// otherwise.
pub fn shape_of(text: &str) -> Option<Vec<u64>> {
    let z: Vec<u64> = text
        .split(|c: char| c.is_whitespace() || c == ',' || c == '[' || c == ']')
        .filter(|w| !w.is_empty())
        .map(|w| w.parse().ok())
        .collect::<Option<_>>()?;
    let mut n: u64 = 1;
    for &x in &z {
        n = n.checked_mul(x).filter(|n| *n <= MAX_ELEMENTS)?;
    }
    (!z.is_empty() && z.len() <= MAX_RANK && !z.contains(&0)).then_some(z)
}

/// The page's route, the URL's `#memory`.
pub const ROUTE: &str = "memory";

/// Whether a hash names this page.
pub fn is_route(hash: &str) -> bool {
    crate::names(hash, ROUTE)
}

/// The state a hash carries ([`State::hash`] inverted), in range.
pub fn parse(hash: &str) -> State {
    let mut s = State::default();
    for (k, n) in crate::fields(hash, ROUTE) {
        match (k.as_str(), &n[..]) {
            ("shape", z) => s.shape = z.to_vec(),
            ("bits", [b]) => s.bits = *b as u32,
            ("gib", [g]) => s.gib = *g as u32,
            _ => {}
        }
    }
    s.normalized()
}

/// The program a state writes.
pub fn program(st: &State) -> String {
    let z = st.shape.iter().map(u64::to_string).collect::<Vec<_>>().join(" ");
    let (b, g) = (st.bits, st.gib);
    let mut p = String::from("# The memory calculator: its controls wrote this program.\n\"ly:\" u_se< \"Layout\"\n");
    p += &format!("### A tensor of shape {z}: its elements\ns := {z}\n'* r_/ s\n");
    p += &format!("### Its bytes at {b} bits an element (the data alone)\nb := {b} ly:b_ytes s\nb\n");
    p += "### In MiB, then GiB\n(f_loat b) / 1048576.0\n(f_loat b) / 1073741824.0\n";
    p += &format!("### Its share of a {g} GiB device\n(f_loat b) / {g}.0 * 1073741824.0\n");
    p += "### Its bytes at 32, 16, 8 and 4 bits an element\n'{ k -> k ly:b_ytes s } e_ach 32 16 8 4\n";
    p
}

const MARK: &str = "@@mem ";

/// What the page shows of a state's run: its output and error, the
/// elements, the bytes, the device's share, and the bytes at each of
/// [`BITS`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Shown {
    pub out: String,
    pub err: String,
    pub elements: u64,
    pub bytes: u64,
    pub share: f64,
    pub each: Vec<u64>,
}

/// Run a state's program with its probes and read them back.
pub fn play(st: &State) -> Shown {
    let probes = format!(
        "{}\"{MARK}elements \" c_at f_ormat '* r_/ s\n\"{MARK}bytes \" c_at f_ormat b\n\"{MARK}share \" c_at f_ormat (f_loat b) / {}.0 * 1073741824.0\n\"{MARK}each \" c_at f_ormat '{{ k -> k ly:b_ytes s }} e_ach 32 16 8 4\n",
        program(st),
        st.gib
    );
    let ran = crate::run(&probes);
    let (out, found) = crate::probed(&ran.out, MARK);
    let one = |n: &str| crate::found(&found, n).parse().unwrap_or_default();
    Shown {
        out,
        err: ran.err,
        elements: one("elements"),
        bytes: one("bytes"),
        share: crate::found(&found, "share").parse().unwrap_or_default(),
        each: crate::numbers(crate::found(&found, "each")),
    }
}
