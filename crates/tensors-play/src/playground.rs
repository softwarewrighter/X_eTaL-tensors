//! The tensor playground (the research's Demo 1): controls choose a
//! tensor's shape and element type, an index, a slice and a view
//! (a transpose or a reshape); each state writes an X_eTaL program,
//! [`program`], shown beside the controls and run on the engine. What
//! the page paints comes from that run: lines appended to the program
//! (not shown) print the values, Layout's strides, the index's offset
//! and the slice's and the view's addresses, which [`play`] reads back.

/// The most axes, the longest axis, and the most elements a control
/// makes (so every element fits on the page).
pub const MAX_RANK: usize = 4;
pub const MAX_LEN: u32 = 6;
pub const MAX_ELEMENTS: u32 = 120;

/// A view of the tensor: none, the transpose, or a reshape to a shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum View {
    None,
    Transpose,
    Reshape(Vec<u32>),
}

/// A slice: `count` items from item `start` along `axis` (all from 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slice {
    pub axis: usize,
    pub start: u32,
    pub count: u32,
}

/// What the controls say: the shape, whether the elements are Float,
/// the index (one position per axis, from 1), a slice and a view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct State {
    pub shape: Vec<u32>,
    pub float: bool,
    pub index: Vec<u32>,
    pub slice: Option<Slice>,
    pub view: View,
}

impl Default for State {
    fn default() -> Self {
        State {
            shape: vec![2, 3, 4],
            float: false,
            index: vec![2, 1, 3],
            slice: Some(Slice { axis: 2, start: 2, count: 2 }),
            view: View::Transpose,
        }
    }
}

fn words(v: &[u32]) -> String {
    v.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
}

fn dots(v: &[u32]) -> String {
    v.iter().map(u32::to_string).collect::<Vec<_>>().join(".")
}

impl State {
    pub fn elements(&self) -> u32 {
        self.shape.iter().product()
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// The state made valid: lengths 1 to MAX_LEN, at most MAX_RANK axes
    /// and MAX_ELEMENTS elements (the last axes shortened), the index and
    /// the slice inside the shape, no index, slice or view for a scalar,
    /// and a reshape only to a shape of the same size.
    pub fn normalized(mut self) -> Self {
        self.shape.truncate(MAX_RANK);
        for l in &mut self.shape {
            *l = (*l).clamp(1, MAX_LEN);
        }
        for k in (0..self.shape.len()).rev() {
            while self.elements() > MAX_ELEMENTS && self.shape[k] > 1 {
                self.shape[k] -= 1;
            }
        }
        self.index.resize(self.rank(), 1);
        for (i, l) in self.index.iter_mut().zip(&self.shape) {
            *i = (*i).clamp(1, *l);
        }
        self.slice = match (self.slice.take(), self.rank()) {
            (_, 0) | (None, _) => None,
            (Some(s), r) => {
                let axis = s.axis.clamp(1, r);
                let len = self.shape[axis - 1];
                let start = s.start.clamp(1, len);
                Some(Slice { axis, start, count: s.count.clamp(1, len - start + 1) })
            }
        };
        let n = self.elements();
        self.view = match std::mem::replace(&mut self.view, View::None) {
            _ if self.shape.is_empty() => View::None,
            View::Reshape(z) if z.iter().product::<u32>() != n || z.is_empty() => View::None,
            v => v,
        };
        self
    }

    /// Whether axis `k` (from 1) can grow by one within the limits.
    pub fn can_grow(&self, k: usize) -> bool {
        let l = self.shape[k - 1];
        l < MAX_LEN && self.elements() / l * (l + 1) <= MAX_ELEMENTS
    }

    /// Whether another axis (of length 2) fits within the limits.
    pub fn add_axis_ok(&self) -> bool {
        self.rank() < MAX_RANK && self.elements() * 2 <= MAX_ELEMENTS
    }

    /// Axis `k` (from 1) one longer, when it fits.
    pub fn grow(&self, k: usize) -> State {
        let mut s = self.clone();
        if self.can_grow(k) {
            s.shape[k - 1] += 1;
        }
        s.normalized()
    }

    /// Axis `k` (from 1) one shorter, down to 1.
    pub fn shrink(&self, k: usize) -> State {
        let mut s = self.clone();
        s.shape[k - 1] = s.shape[k - 1].saturating_sub(1).max(1);
        s.normalized()
    }

    /// A new last axis of length 2, when it fits.
    pub fn add_axis(&self) -> State {
        let mut s = self.clone();
        if self.add_axis_ok() {
            s.shape.push(2);
            s.index.push(1);
        }
        s.normalized()
    }

    /// Axis `k` (from 1) gone, with its place in the index; a slice
    /// along a later axis follows it.
    pub fn remove_axis(&self, k: usize) -> State {
        let mut s = self.clone();
        s.shape.remove(k - 1);
        s.index.remove(k - 1);
        if let Some(sl) = &mut s.slice
            && sl.axis > k
        {
            sl.axis -= 1;
        }
        s.normalized()
    }

    /// The slice's shape, when there is a slice.
    pub fn slice_shape(&self) -> Option<Vec<u32>> {
        let s = self.slice.as_ref()?;
        let mut z = self.shape.clone();
        z[s.axis - 1] = s.count;
        Some(z)
    }

    /// The view's shape, when there is a view.
    pub fn view_shape(&self) -> Option<Vec<u32>> {
        match &self.view {
            View::None => None,
            View::Transpose => Some(self.shape.iter().rev().copied().collect()),
            View::Reshape(z) => Some(z.clone()),
        }
    }

    /// The URL's hash for this state: `#playground&shape=2.3.4&at=2.1.3`,
    /// then `&slice=AXIS.START.COUNT`, `&view=t` or `&view=4.6`, `&float`.
    pub fn hash(&self) -> String {
        let mut h = format!("#{ROUTE}&shape={}", dots(&self.shape));
        if !self.index.is_empty() {
            h += &format!("&at={}", dots(&self.index));
        }
        if let Some(s) = &self.slice {
            h += &format!("&slice={}.{}.{}", s.axis, s.start, s.count);
        }
        match &self.view {
            View::None => {}
            View::Transpose => h += "&view=t",
            View::Reshape(z) => h += &format!("&view={}", dots(z)),
        }
        if self.float {
            h += "&float";
        }
        h
    }
}

/// The playground's route, the URL's `#playground`.
pub const ROUTE: &str = "playground";

/// Whether a hash names the playground.
pub fn is_route(hash: &str) -> bool {
    let h = hash.trim_start_matches('#');
    h == ROUTE || h.starts_with(&format!("{ROUTE}&"))
}

fn numbers(text: &str) -> Vec<u32> {
    text.split('.').filter_map(|n| n.parse().ok()).collect()
}

/// The state a hash carries ([`State::hash`] inverted), made valid; the
/// default state for a bare `#playground`.
pub fn parse(hash: &str) -> State {
    let h = hash.trim_start_matches('#');
    let Some(rest) = h.strip_prefix(ROUTE).and_then(|r| r.strip_prefix('&')) else {
        return State::default();
    };
    let mut s = State { shape: vec![], float: false, index: vec![], slice: None, view: View::None };
    for part in rest.split('&') {
        let (key, value) = part.split_once('=').unwrap_or((part, ""));
        match key {
            "shape" => s.shape = numbers(value),
            "at" => s.index = numbers(value),
            "slice" => {
                if let [a, b, c] = numbers(value)[..] {
                    s.slice = Some(Slice { axis: a as usize, start: b, count: c });
                }
            }
            "view" if value == "t" => s.view = View::Transpose,
            "view" => s.view = View::Reshape(numbers(value)),
            "float" => s.float = true,
            _ => {}
        }
    }
    s.normalized()
}

/// The shapes a reshape can go to: the same number of elements in one
/// axis, or in two or three axes each longer than 1; not the shape
/// itself. Rank by rank, smaller first lengths first.
pub fn reshape_options(shape: &[u32]) -> Vec<Vec<u32>> {
    let n: u32 = shape.iter().product();
    let divisors: Vec<u32> = (2..=n).filter(|d| n.is_multiple_of(*d)).collect();
    let mut out = vec![vec![n]];
    for &a in &divisors {
        if n / a >= 2 {
            out.push(vec![a, n / a]);
        }
    }
    for &a in &divisors {
        for &b in &divisors {
            if (n / a).is_multiple_of(b) && n / a / b >= 2 {
                out.push(vec![a, b, n / a / b]);
            }
        }
    }
    out.retain(|z| z != shape);
    out
}

/// The offset of an index as the strides make it, written out:
/// `(2-1)*12 + (1-1)*4 + (3-1)*1`, and its value.
pub fn offset_formula(index: &[u32], strides: &[u64]) -> (String, u64) {
    let terms: Vec<String> = index.iter().zip(strides).map(|(i, s)| format!("({i}-1)*{s}")).collect();
    let sum = index.iter().zip(strides).map(|(i, s)| (*i as u64 - 1) * s).sum();
    (terms.join(" + "), sum)
}

/// A matrix of the grid that draws a tensor: its leading index (`2 . .`,
/// empty below rank 3), its rows and columns, and its first element's
/// position in row-major order (from 0).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub label: String,
    pub rows: u32,
    pub cols: u32,
    pub first: usize,
}

/// A tensor of this shape as matrices: one per index of the axes before
/// the last two; a vector is one row, a scalar one cell.
pub fn blocks(shape: &[u32]) -> Vec<Block> {
    let r = shape.len();
    let (rows, cols) = match r {
        0 => (1, 1),
        1 => (1, shape[0]),
        _ => (shape[r - 2], shape[r - 1]),
    };
    let lead = &shape[..r.saturating_sub(2)];
    let count: u32 = lead.iter().product();
    (0..count)
        .map(|k| {
            let mut idx = vec![0; lead.len()];
            let mut rest = k;
            for (j, l) in lead.iter().enumerate().rev() {
                idx[j] = rest % l + 1;
                rest /= l;
            }
            let label = if lead.is_empty() { String::new() } else { format!("{} . .", words(&idx)) };
            Block { label, rows, cols, first: (k * rows * cols) as usize }
        })
        .collect()
}

fn plural(n: u32, word: &str) -> String {
    format!("{n} {word}{}", if n == 1 { "" } else { "s" })
}

/// The program a state writes: the tensor, its memory and strides, the
/// element at the index and its offset, the slice and the view, each
/// with a `###` line saying what it shows.
pub fn program(st: &State) -> String {
    let st = st.clone().normalized();
    let n = st.elements();
    let (data, first, last) = match st.float {
        true => (format!("f_loat r_ange {n}"), "1.0".to_string(), format!("{n}.0")),
        false => (format!("r_ange {n}"), "1".to_string(), n.to_string()),
    };
    let mut p = String::from("# The tensor playground: its controls wrote this program.\n\"tn:\" u_se< \"Tensor\"\n\"ly:\" u_se< \"Layout\"\n");
    if st.shape.is_empty() {
        p += &format!("### A rank-0 tensor, a scalar: its one element {first}\nt := (0 t_ake 1) r_eshape {data}\n");
    } else {
        let z = words(&st.shape);
        p += &format!("### A rank-{} tensor of shape {z}, its elements {first} to {last} in order\nt := {z} r_eshape {data}\n", st.rank());
    }
    p += "t\ntn:d_escribe t\n";
    match st.shape.is_empty() {
        true => p += "### In memory: one row of 1 element, and no strides: a scalar has no axes\n",
        false => p += &format!(
            "### In memory: one row of {}, and for each axis a stride, how far apart its neighbors lie\n",
            plural(n, "element")
        ),
    }
    p += "r_avel t\nly:s_trides s_hape t\n";
    if st.shape.is_empty() {
        return p;
    }
    let i = words(&st.index);
    let selects: String = st.index.iter().rev().map(|k| format!("{k} s_elect ")).collect();
    p += &format!(
        "### The element at index {i} (one s_elect per axis) and its place in memory, counted from 0\ni := {i}\n{selects}t\ni ly:o_ffsetOf ly:v_iew t\n"
    );
    if let Some(s) = &st.slice {
        p += &format!(
            "### A slice, as a view: {} from item {} along axis {}; nothing is copied\ns := {} {} {} ly:s_liceView ly:v_iew t\nly:m_aterialize s\nly:a_ddresses s\n",
            plural(s.count, "item"),
            s.start,
            s.axis,
            s.axis,
            s.start,
            s.count
        );
    }
    match &st.view {
        View::None => {}
        View::Transpose => {
            p += "### The transpose, as a view: the shape and the strides reversed, the memory untouched\nv := ly:t_ransposeView ly:v_iew t\n"
        }
        View::Reshape(z) => {
            let z = words(z);
            p += &format!(
                "### Reshaped to {z}, as a view: the same memory in another shape, with its own strides\nv := {z} ly:r_eshapeView ly:v_iew t\n"
            )
        }
    }
    if st.view != View::None {
        p += "v\nly:m_aterialize v\nly:a_ddresses v\n";
    }
    p
}

const MARK: &str = "@@pg ";

/// Lines appended to the program to print what the page paints, each
/// `@@pg NAME VALUES`.
fn probes(st: &State) -> String {
    let line = |name: &str, expr: &str| format!("\"{MARK}{name} \" c_at f_ormat {expr}\n");
    let mut p = line("values", "r_avel t") + &line("strides", "ly:s_trides s_hape t");
    if !st.shape.is_empty() {
        p += &line("at", "i ly:o_ffsetOf ly:v_iew t");
    }
    if st.slice.is_some() {
        p += &line("slice", "r_avel ly:a_ddresses s");
    }
    if st.view != View::None {
        p += "(pgs, pgst, pgo, pgd) := v\n";
        p += &line("viewstrides", "pgst");
        p += &line("view", "r_avel ly:a_ddresses v");
        p += &line("viewvalues", "r_avel ly:m_aterialize v");
    }
    p
}

/// What the page shows of a state's run: the program's own output and
/// error; the tensor's values in row-major order; its strides; the
/// index's offset; the slice's and the view's addresses (offsets in
/// memory, from 0, in their own row-major order); the view's strides and
/// values; and each top-level binding's type (Check).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Shown {
    pub out: String,
    pub err: String,
    pub values: Vec<String>,
    pub strides: Vec<u64>,
    pub at: Option<u64>,
    pub slice: Vec<u64>,
    pub view: Vec<u64>,
    pub view_strides: Vec<u64>,
    pub view_values: Vec<String>,
    pub types: Vec<(String, String)>,
}

/// Run a state's program, its probes appended, and read what they print.
pub fn play(st: &State) -> Shown {
    let st = st.clone().normalized();
    let src = program(&st);
    let types = crate::bindings_of(&crate::check(&src));
    let ran = crate::run(&format!("{src}{}", probes(&st)));
    let mut shown = Shown { err: ran.err, types, ..Shown::default() };
    let ints = |v: &str| v.split_whitespace().filter_map(|n| n.parse().ok()).collect::<Vec<u64>>();
    let texts = |v: &str| v.split_whitespace().map(str::to_string).collect::<Vec<String>>();
    let mut probed = false;
    for l in ran.out.split_inclusive('\n') {
        let Some(rest) = l.strip_prefix(MARK) else {
            if !probed {
                shown.out.push_str(l);
            }
            continue;
        };
        probed = true;
        let (name, v) = rest.trim_end().split_once(' ').unwrap_or((rest.trim_end(), ""));
        match name {
            "values" => shown.values = texts(v),
            "strides" => shown.strides = ints(v),
            "at" => shown.at = ints(v).first().copied(),
            "slice" => shown.slice = ints(v),
            "viewstrides" => shown.view_strides = ints(v),
            "view" => shown.view = ints(v),
            "viewvalues" => shown.view_values = texts(v),
            _ => {}
        }
    }
    shown
}
