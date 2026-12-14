//! The transformer microscope (the research's Demo 6): self-attention
//! on a batch of sequences, its queries, keys and values [B,H,T,D], the
//! scores Q K^T / sqrt(D) and the attention weights [B,H,T,T] (softmax
//! along each row), and the output [B,H,T,D], for the batch size, heads,
//! sequence length and head dimension chosen. Each state writes an
//! X_eTaL program, [`program`], run on the engine; lines appended to it
//! (not shown) print each tensor's shape and one head's matrices, which
//! [`play`] reads back.

/// The batch size, heads, sequence length (tokens) and head dimension,
/// and the batch item and head looked at (from 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct State {
    pub batch: u32,
    pub heads: u32,
    pub seq: u32,
    pub dim: u32,
    pub at: (u32, u32),
}

impl Default for State {
    /// 2 sequences of 4 tokens, 2 heads of dimension 3 (as demo 10).
    fn default() -> Self {
        State { batch: 2, heads: 2, seq: 4, dim: 3, at: (1, 1) }
    }
}

impl State {
    /// The state in range: batch and heads 1 to 4, 2 to 8 tokens, a head
    /// dimension of 1 to 8, the item and head looked at among them.
    pub fn normalized(mut self) -> Self {
        self.batch = self.batch.clamp(1, 4);
        self.heads = self.heads.clamp(1, 4);
        self.seq = self.seq.clamp(2, 8);
        self.dim = self.dim.clamp(1, 8);
        self.at = (self.at.0.clamp(1, self.batch), self.at.1.clamp(1, self.heads));
        self
    }

    /// The URL's hash: `#attention&b=2&h=2&t=4&d=3&at=1.1`.
    pub fn hash(&self) -> String {
        format!("#{ROUTE}&b={}&h={}&t={}&d={}&at={}.{}", self.batch, self.heads, self.seq, self.dim, self.at.0, self.at.1)
    }

    fn shape(&self) -> [u64; 4] {
        [self.batch, self.heads, self.seq, self.dim].map(u64::from)
    }
}

/// The page's route, the URL's `#attention`.
pub const ROUTE: &str = "attention";

/// Whether a hash names this page.
pub fn is_route(hash: &str) -> bool {
    crate::names(hash, ROUTE)
}

/// The state a hash carries ([`State::hash`] inverted), in range.
pub fn parse(hash: &str) -> State {
    let mut s = State::default();
    for (k, n) in crate::fields(hash, ROUTE) {
        match (k.as_str(), &n[..]) {
            ("b", [x]) => s.batch = *x as u32,
            ("h", [x]) => s.heads = *x as u32,
            ("t", [x]) => s.seq = *x as u32,
            ("d", [x]) => s.dim = *x as u32,
            ("at", [b, h]) => s.at = (*b as u32, *h as u32),
            _ => {}
        }
    }
    s.normalized()
}

/// The tensors the program binds, in order, with what each is.
pub const TENSORS: [(&str, &str); 7] = [
    ("q", "Queries Q [B,H,T,D]"),
    ("k", "Keys K [B,H,T,D]"),
    ("v", "Values V [B,H,T,D]"),
    ("kt", "K^T [B,H,D,T]"),
    ("s", "Scores Q K^T / sqrt(D) [B,H,T,T]"),
    ("a", "Attention weights [B,H,T,T]"),
    ("o", "Output [B,H,T,D]"),
];

/// The program a state writes.
pub fn program(st: &State) -> String {
    let z = st.shape();
    let mut p = String::from("# The transformer microscope: its controls wrote this program.\n\"tn:\" u_se< \"Tensor\"\n\"ct:\" u_se< \"Contract\"\n\"nn:\" u_se< \"Neural\"\n");
    p += &format!(
        "### Queries, keys and values: {} sequences of {} tokens, {} heads of dimension {}, [B,H,T,D] {} (random)\n",
        st.batch,
        st.seq,
        st.heads,
        st.dim,
        crate::bracketed(&z)
    );
    p += &format!("q := {}\nk := {}\nv := {}\n", crate::uniform(&z, "2.0"), crate::uniform(&z, "2.0"), crate::uniform(&z, ""));
    p += "### K^T: the last two axes swapped, [B,H,D,T]\nkt := 1 2 4 3 tn:p_ermute k\n";
    p += &format!("### The scores: one T by T matrix per batch item and head, [B,H,T,T]\ns := (q ct:b_atchMatmul kt) / s_qrt {}.0\n", st.dim);
    p += "### The attention weights: softmax along each row, so each row sums to 1\na := nn:s_oftmax s\n";
    p += "### The output: each token's values weighted by its row, [B,H,T,D]\no := a ct:b_atchMatmul v\ns_hape o\n";
    p
}

const MARK: &str = "@@at ";

/// What the page shows of a state's run: its output and error, each
/// tensor's shape by name, whether every row of the weights sums to 1,
/// and the chosen head's queries, keys, values (T by D), scores and
/// weights (T by T) and output (T by D), row after row.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Shown {
    pub out: String,
    pub err: String,
    pub shapes: Vec<(String, Vec<u64>)>,
    pub all_rows_sum_to_1: bool,
    pub q: Vec<f64>,
    pub k: Vec<f64>,
    pub v: Vec<f64>,
    pub scores: Vec<f64>,
    pub weights: Vec<f64>,
    pub out_rows: Vec<f64>,
}

/// Run a state's program with its probes and read them back.
pub fn play(st: &State) -> Shown {
    let mut probes = program(st);
    for (name, _) in TENSORS {
        probes += &format!("\"{MARK}shape:{name} \" c_at f_ormat s_hape {name}\n");
    }
    probes += &format!("\"{MARK}rows \" c_at f_ormat '& r_/ r_avel 1.0 e_q~ '+ r_/_4 a\n");
    let (b, h) = st.at;
    for name in ["q", "k", "v", "s", "a", "o"] {
        probes += &format!("\"{MARK}{name} \" c_at f_ormat r_avel {h} s_elect {b} s_elect {name}\n");
    }
    let ran = crate::run(&probes);
    let (out, found) = crate::probed(&ran.out, MARK);
    let shapes = found.iter().filter_map(|(k, v)| k.strip_prefix("shape:").map(|n| (n.to_string(), crate::numbers(v)))).collect();
    let get = |n: &str| crate::numbers(crate::found(&found, n));
    Shown {
        out,
        err: ran.err,
        shapes,
        all_rows_sum_to_1: crate::found(&found, "rows") == "1",
        q: get("q"),
        k: get("k"),
        v: get("v"),
        scores: get("s"),
        weights: get("a"),
        out_rows: get("o"),
    }
}
