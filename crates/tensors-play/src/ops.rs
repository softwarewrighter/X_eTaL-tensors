//! The operations table (the research's Demo 3): the element-wise
//! (Hadamard) product, dot, outer, matrix and batched matrix products,
//! a contraction, sums over axes and einsum, each with the shapes the
//! user chooses. A state writes its operation's X_eTaL program
//! ([`program`]), run on the engine: the result and its shape, or the
//! error the library gives for shapes that do not fit, naming them.

/// An operation of the table: its route name, its name, its operands'
/// default shapes (the research's), and what it does.
pub struct Op {
    pub slug: &'static str,
    pub name: &'static str,
    pub a: &'static [u32],
    pub b: Option<&'static [u32]>,
    pub what: &'static str,
}

pub const OPS: [Op; 9] = [
    Op { slug: "hadamard", name: "Element-wise multiplication", a: &[3], b: Some(&[3]), what: "each pair of elements multiplied, the shapes equal" },
    Op { slug: "dot", name: "Dot product", a: &[3], b: Some(&[3]), what: "the products of two vectors summed, a scalar" },
    Op { slug: "outer", name: "Outer product", a: &[3], b: Some(&[4]), what: "every element of a times every element of b" },
    Op { slug: "matmul", name: "Matrix multiplication", a: &[2, 3], b: Some(&[3, 4]), what: "rows of a with columns of b, the shared length summed" },
    Op { slug: "batch", name: "Batched matrix multiplication", a: &[8, 2, 3], b: Some(&[8, 3, 4]), what: "a matrix product for each item along the batch axis" },
    Op { slug: "contract", name: "Tensor contraction", a: &[2, 3, 4], b: Some(&[4, 5]), what: "the sum over a pair of axes, one of a's and one of b's" },
    Op { slug: "sumaxis", name: "Sum over an axis", a: &[2, 3, 4], b: None, what: "one axis summed away" },
    Op { slug: "sumall", name: "Sum over all axes", a: &[2, 3, 4], b: None, what: "every axis summed, a scalar" },
    Op { slug: "einsum", name: "Einstein summation", a: &[2, 3], b: Some(&[3, 4]), what: "the spec names each axis; a letter left out of the output is summed" },
];

/// The most axes, the longest axis and the most elements an operand has.
pub const MAX_RANK: usize = 4;
pub const MAX_LEN: u32 = 9;
pub const MAX_ELEMENTS: u32 = 200;

/// What the controls say: the operation (an index of [`OPS`]), the
/// operands' shapes, a contraction's pair of axes, the axis a sum takes
/// away, and an einsum spec.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct State {
    pub op: usize,
    pub a: Vec<u32>,
    pub b: Vec<u32>,
    pub axes: (u32, u32),
    pub axis: u32,
    pub spec: String,
}

impl Default for State {
    fn default() -> Self {
        State::of("matmul")
    }
}

fn dots(v: &[u32]) -> String {
    v.iter().map(u32::to_string).collect::<Vec<_>>().join(".")
}

fn words(v: &[u32]) -> String {
    v.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
}

impl State {
    /// The operation named by its slug, with the research's shapes (an
    /// unknown slug gives matrix multiplication).
    pub fn of(slug: &str) -> State {
        let op = OPS.iter().position(|o| o.slug == slug).unwrap_or(3);
        let o = &OPS[op];
        State { op, a: o.a.to_vec(), b: o.b.unwrap_or(&[]).to_vec(), axes: (3, 1), axis: 2, spec: "ij,jk->ik".into() }
    }

    pub fn slug(&self) -> &'static str {
        OPS[self.op].slug
    }

    /// Whether the operation takes a second tensor (an einsum only when
    /// its spec has two terms).
    pub fn binary(&self) -> bool {
        match self.slug() {
            "einsum" => self.spec.contains(','),
            _ => OPS[self.op].b.is_some(),
        }
    }

    /// The URL's hash: `#operations&op=SLUG&a=2.3&b=3.4`, then the
    /// operation's own control (`axes=3.1`, `axis=2`, `spec=...`).
    pub fn hash(&self) -> String {
        let mut h = format!("#{ROUTE}&op={}&a={}", self.slug(), dots(&self.a));
        if self.binary() {
            h += &format!("&b={}", dots(&self.b));
        }
        match self.slug() {
            "contract" => h += &format!("&axes={}.{}", self.axes.0, self.axes.1),
            "sumaxis" => h += &format!("&axis={}", self.axis),
            "einsum" => h += &format!("&spec={}", crate::encode(&self.spec)),
            _ => {}
        }
        h
    }
}

/// The page's route, the URL's `#operations`.
pub const ROUTE: &str = "operations";

/// Whether a hash names this page.
pub fn is_route(hash: &str) -> bool {
    let h = hash.trim_start_matches('#');
    h == ROUTE || h.starts_with(&format!("{ROUTE}&"))
}

/// A shape typed by the user (`2 3`, `[2, 3]`, empty for a scalar), if
/// it is lengths 1 to 9, at most 4 axes and 200 elements.
pub fn shape_of(text: &str) -> Option<Vec<u32>> {
    let z = text
        .split(|c: char| c.is_whitespace() || ",[]()".contains(c))
        .filter(|w| !w.is_empty())
        .map(|w| w.parse::<u32>().ok())
        .collect::<Option<Vec<u32>>>()?;
    let ok = z.len() <= MAX_RANK && z.iter().all(|l| (1..=MAX_LEN).contains(l)) && z.iter().product::<u32>() <= MAX_ELEMENTS;
    ok.then_some(z)
}

/// An einsum spec with every character but lowercase letters, `,`, `-`
/// and `>` removed, so it is always safe inside the program's string.
pub fn clean_spec(text: &str) -> String {
    text.chars().filter(|c| c.is_ascii_lowercase() || ",->".contains(*c)).take(24).collect()
}

/// The state a hash carries ([`State::hash`] inverted); the default for
/// a bare `#operations`.
pub fn parse(hash: &str) -> State {
    let h = hash.trim_start_matches('#');
    let Some(rest) = h.strip_prefix(ROUTE).and_then(|r| r.strip_prefix('&')) else {
        return State::default();
    };
    let mut kv = Vec::new();
    for part in rest.split('&') {
        kv.push(part.split_once('=').unwrap_or((part, "")));
    }
    let op = kv.iter().find(|(k, _)| *k == "op").map_or("matmul", |(_, v)| v);
    let mut s = State::of(op);
    let n = |v: &str| v.split('.').filter_map(|x| x.parse().ok()).collect::<Vec<u32>>();
    for (k, v) in kv {
        match k {
            "a" => s.a = shape_of(&v.replace('.', " ")).unwrap_or(s.a),
            "b" => s.b = shape_of(&v.replace('.', " ")).unwrap_or(s.b),
            "axes" => {
                if let [x, y] = n(v)[..] {
                    s.axes = (x.clamp(1, 4), y.clamp(1, 4));
                }
            }
            "axis" => s.axis = n(v).first().copied().unwrap_or(2).clamp(1, 4),
            "spec" => s.spec = clean_spec(&crate::decode(v).unwrap_or_default()),
            _ => {}
        }
    }
    s
}

fn operand(name: &str, z: &[u32]) -> String {
    let n: u32 = z.iter().product();
    match z.is_empty() {
        true => format!("{name} := (0 t_ake 1) r_eshape r_ange 1\n"),
        false => format!("{name} := {} r_eshape r_ange {n}\n", words(z)),
    }
}

/// The program a state writes: the operands (their elements 1, 2, ...
/// in order), the operation, its result and the result's shape.
pub fn program(st: &State) -> String {
    let o = &OPS[st.op];
    let mut p = format!("# The operations table: its controls wrote this program.\n\"ct:\" u_se< \"Contract\"\n### {}: {}\n", o.name, o.what);
    p += &operand("a", &st.a);
    if st.binary() {
        p += &operand("b", &st.b);
    }
    let call = match o.slug {
        "hadamard" => "a ct:h_adamard b".to_string(),
        "dot" => "a ct:d_ot b".to_string(),
        "outer" => "a ct:o_uter b".to_string(),
        "matmul" => "a ct:m_atmul b".to_string(),
        "batch" => "a ct:b_atchMatmul b".to_string(),
        "contract" => format!("({}, {}) ct:c_ontract (a, b)", st.axes.0, st.axes.1),
        "sumaxis" => format!("{} ct:s_umAxes a", st.axis),
        "sumall" => "(r_ange r_ankOf a) ct:s_umAxes a".to_string(),
        _ => {
            let spec = clean_spec(&st.spec);
            let args = if st.binary() { "(a, b)" } else { "a" };
            format!("\"{spec}\" ct:e_insum< c\"{args}\"")
        }
    };
    p += &format!("c := {call}\nc\ns_hape c\n");
    p
}

const MARK: &str = "@@op ";

/// What the page shows of a state's run: its output and error, and the
/// result's shape (None when it stopped with an error).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Shown {
    pub out: String,
    pub err: String,
    pub shape: Option<Vec<u32>>,
}

/// Run a state's program, a probe for the result's shape appended.
pub fn play(st: &State) -> Shown {
    let ran = crate::run(&format!("{}\"{MARK}shape \" c_at f_ormat s_hape c\n", program(st)));
    let (out, found) = crate::probed(&ran.out, MARK);
    let shape = found.into_iter().find(|(k, _)| k == "shape").map(|(_, v)| v.split_whitespace().filter_map(|n| n.parse().ok()).collect());
    Shown { out, err: ran.err, shape }
}

/// The first line of an error (`error[code]: message`).
pub fn error_line(err: &str) -> String {
    err.lines().find(|l| l.starts_with("error")).unwrap_or_default().to_string()
}
