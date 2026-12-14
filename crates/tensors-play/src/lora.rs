//! LoRA's parameter counts (the research's Demo 7): a frozen d_out by
//! d_in weight matrix W is updated by B A, B d_out by r and A r by d_in,
//! and only B and A are trained. The matrix size, rank and precision
//! write an X_eTaL program with the Quantize and Layout libraries,
//! [`program`], run on the engine; lines appended to it (not shown)
//! print the counts, the bytes and the count at every rank, which
//! [`play`] reads back.

/// The precisions offered, in bits a parameter.
pub const BITS: [u32; 4] = [32, 16, 8, 4];

/// The matrix's d_out and d_in, the LoRA rank and the bits a parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct State {
    pub d_out: u64,
    pub d_in: u64,
    pub rank: u64,
    pub bits: u32,
}

impl Default for State {
    /// The research's 4096 by 4096 matrix at rank 16, in FP16.
    fn default() -> Self {
        State { d_out: 4096, d_in: 4096, rank: 16, bits: 16 }
    }
}

impl State {
    /// The state in range: each side 1 to 65536, the rank 1 to the
    /// smaller side (B A can have no higher rank), bits one of [`BITS`]
    /// (16 otherwise).
    pub fn normalized(mut self) -> Self {
        self.d_out = self.d_out.clamp(1, 65536);
        self.d_in = self.d_in.clamp(1, 65536);
        self.rank = self.rank.clamp(1, self.d_out.min(self.d_in));
        if !BITS.contains(&self.bits) {
            self.bits = 16;
        }
        self
    }

    /// The URL's hash: `#lora&size=4096.4096&r=16&bits=16`.
    pub fn hash(&self) -> String {
        format!("#{ROUTE}&size={}.{}&r={}&bits={}", self.d_out, self.d_in, self.rank, self.bits)
    }

    /// The ranks in the table: the powers of 2 up to the smaller side,
    /// and the rank chosen.
    pub fn ranks(&self) -> Vec<u64> {
        let top = self.d_out.min(self.d_in);
        let mut r: Vec<u64> = (0..).map(|i| 1u64 << i).take_while(|p| *p <= top).collect();
        if !r.contains(&self.rank) {
            r.push(self.rank);
            r.sort_unstable();
        }
        r
    }
}

/// The page's route, the URL's `#lora`.
pub const ROUTE: &str = "lora";

/// Whether a hash names this page.
pub fn is_route(hash: &str) -> bool {
    crate::names(hash, ROUTE)
}

/// The state a hash carries ([`State::hash`] inverted), in range.
pub fn parse(hash: &str) -> State {
    let mut s = State::default();
    for (k, n) in crate::fields(hash, ROUTE) {
        match (k.as_str(), &n[..]) {
            ("size", [o, i]) => (s.d_out, s.d_in) = (*o, *i),
            ("r", [r]) => s.rank = *r,
            ("bits", [b]) => s.bits = *b as u32,
            _ => {}
        }
    }
    s.normalized()
}

/// The program a state writes.
pub fn program(st: &State) -> String {
    let State { d_out: o, d_in: i, rank: r, bits: b } = *st;
    let mut p = String::from("# LoRA: its controls wrote this program.\n\"qz:\" u_se< \"Quantize\"\n\"ly:\" u_se< \"Layout\"\n");
    p += &format!("### A frozen weight matrix W, d_out by d_in: its parameters\ns := {o} {i}\n'* r_/ s\n");
    p += &format!(
        "### The update B A at rank {r}, B {} and A {}, trained: r (d_in + d_out) parameters\n{r} qz:l_oraParameters s\n",
        crate::bracketed(&[o, r]),
        crate::bracketed(&[r, i])
    );
    p += &format!("### Their share of the full matrix's\n{r} qz:l_oraRatio s\n");
    p += &format!("### Bytes at {b} bits a parameter: the full matrix, then B and A\n{b} ly:b_ytes s\n{b} ly:b_ytes {r} qz:l_oraParameters s\n");
    p
}

const MARK: &str = "@@lr ";

/// What the page shows of a state's run: its output and error, the full
/// matrix's parameters, those trained, their ratio, both in bytes, and
/// (rank, parameters) at each of the table's ranks.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Shown {
    pub out: String,
    pub err: String,
    pub full: u64,
    pub trained: u64,
    pub ratio: f64,
    pub full_bytes: u64,
    pub trained_bytes: u64,
    pub ranks: Vec<(u64, u64)>,
}

/// Run a state's program with its probes and read them back.
pub fn play(st: &State) -> Shown {
    let (r, b) = (st.rank, st.bits);
    let ranks = st.ranks();
    let listed = ranks.iter().map(u64::to_string).collect::<Vec<_>>().join(" ");
    let probes = format!(
        "{}\"{MARK}full \" c_at f_ormat '* r_/ s\n\"{MARK}trained \" c_at f_ormat {r} qz:l_oraParameters s\n\"{MARK}ratio \" c_at f_ormat {r} qz:l_oraRatio s\n\"{MARK}bytes \" c_at f_ormat ({b} ly:b_ytes s) c_at {b} ly:b_ytes {r} qz:l_oraParameters s\n\"{MARK}ranks \" c_at f_ormat '{{ k -> k qz:l_oraParameters s }} e_ach {listed}\n",
        program(st)
    );
    let ran = crate::run(&probes);
    let (out, found) = crate::probed(&ran.out, MARK);
    let one = |n: &str| crate::found(&found, n).parse().unwrap_or_default();
    let bytes: Vec<u64> = crate::numbers(crate::found(&found, "bytes"));
    let counts: Vec<u64> = crate::numbers(crate::found(&found, "ranks"));
    Shown {
        out,
        err: ran.err,
        full: one("full"),
        trained: one("trained"),
        ratio: crate::found(&found, "ratio").parse().unwrap_or_default(),
        full_bytes: bytes.first().copied().unwrap_or_default(),
        trained_bytes: bytes.get(1).copied().unwrap_or_default(),
        ranks: ranks.into_iter().zip(counts).collect(),
    }
}
