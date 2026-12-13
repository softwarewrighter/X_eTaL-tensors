//! RGB images as tensors (the research's Demo 2): an 8 by 8 picture as
//! a tensor of shape 8 8 3 (height, width, channels). Controls set the
//! channel gains (a vector broadcast along the channel axis, by an
//! explicit call), brightness and contrast, a crop (a slice along the
//! first two axes), gray (a contraction over the channels) and the
//! stored layout (HWC, or CHW by a permute); each state writes an X_eTaL
//! program, [`program`], run on the engine. The page paints what the run
//! prints: lines appended to the program (not shown) print the image,
//! its channels and gray, which [`play`] reads back.

/// The picture, one color's number per pixel, row after row: sky, a
/// sun, a house with a door, grass.
const PICTURE: [[u32; 8]; 8] = [
    [1, 1, 1, 1, 1, 1, 2, 2],
    [1, 1, 1, 1, 1, 1, 2, 2],
    [1, 1, 1, 4, 1, 1, 1, 1],
    [1, 1, 4, 4, 4, 1, 1, 1],
    [1, 4, 4, 4, 4, 4, 1, 1],
    [1, 4, 5, 4, 4, 4, 1, 1],
    [3, 4, 5, 4, 4, 4, 3, 3],
    [3, 3, 3, 3, 3, 3, 3, 3],
];

/// The colors' red, green and blue: sky, sun, grass, wall, door.
const COLORS: [[u32; 3]; 5] = [[120, 180, 240], [250, 210, 40], [60, 160, 60], [200, 60, 50], [90, 60, 30]];

/// The picture's height and width.
pub const SIZE: u32 = 8;

/// The gray weights (ITU-R BT.601 luma).
pub const WEIGHTS: &str = "0.299 0.587 0.114";

/// The rows and columns kept: from row `top` and column `left` (from 1),
/// `height` rows and `width` columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Crop {
    pub top: u32,
    pub left: u32,
    pub height: u32,
    pub width: u32,
}

/// What the controls say: red, green and blue gains in percent (0 to
/// 200), brightness (-100 to 100, added), contrast in percent (0 to 200),
/// the crop, whether to show gray, and whether the image is stored CHW.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct State {
    pub gain: [u32; 3],
    pub brightness: i32,
    pub contrast: u32,
    pub crop: Crop,
    pub gray: bool,
    pub chw: bool,
}

impl Default for State {
    fn default() -> Self {
        State {
            gain: [100; 3],
            brightness: 0,
            contrast: 100,
            crop: Crop { top: 1, left: 1, height: SIZE, width: SIZE },
            gray: true,
            chw: false,
        }
    }
}

/// `n` to the nearest multiple of 10 (a half up).
fn tens(n: i64) -> i64 {
    (n + 5).div_euclid(10) * 10
}

/// A percentage as a decimal: 120 as `1.2`, 50 as `0.5`, 0 as `0.0`.
fn ratio(p: u32) -> String {
    format!("{}.{}", p / 100, p % 100 / 10)
}

fn span(from: u32, n: u32) -> String {
    match from {
        1 => format!("(r_ange {n})"),
        _ => format!("({} + r_ange {n})", from - 1),
    }
}

impl State {
    /// The state in range: gains and contrast 0 to 200 and brightness
    /// -100 to 100, each in steps of 10; the crop inside the picture.
    pub fn normalized(mut self) -> Self {
        for g in &mut self.gain {
            *g = tens(*g as i64).clamp(0, 200) as u32;
        }
        self.brightness = tens(self.brightness as i64).clamp(-100, 100) as i32;
        self.contrast = tens(self.contrast as i64).clamp(0, 200) as u32;
        let c = &mut self.crop;
        c.top = c.top.clamp(1, SIZE);
        c.left = c.left.clamp(1, SIZE);
        c.height = c.height.clamp(1, SIZE - c.top + 1);
        c.width = c.width.clamp(1, SIZE - c.left + 1);
        self
    }

    /// The URL's hash: `#rgb&gain=R.G.B&light=BRIGHTNESS.CONTRAST&crop=T.L.H.W`,
    /// then `&gray` and `&chw` when set.
    pub fn hash(&self) -> String {
        let [r, g, b] = self.gain;
        let c = self.crop;
        let mut h = format!(
            "#{ROUTE}&gain={r}.{g}.{b}&light={}.{}&crop={}.{}.{}.{}",
            self.brightness, self.contrast, c.top, c.left, c.height, c.width
        );
        if self.gray {
            h += "&gray";
        }
        if self.chw {
            h += "&chw";
        }
        h
    }
}

/// The page's route, the URL's `#rgb`.
pub const ROUTE: &str = "rgb";

/// Whether a hash names this page.
pub fn is_route(hash: &str) -> bool {
    let h = hash.trim_start_matches('#');
    h == ROUTE || h.starts_with(&format!("{ROUTE}&"))
}

/// The state a hash carries ([`State::hash`] inverted), in range; the
/// default state for a bare `#rgb`.
pub fn parse(hash: &str) -> State {
    let h = hash.trim_start_matches('#');
    let Some(rest) = h.strip_prefix(ROUTE).and_then(|r| r.strip_prefix('&')) else {
        return State::default();
    };
    let mut s = State { gray: false, ..State::default() };
    for part in rest.split('&') {
        let (key, value) = part.split_once('=').unwrap_or((part, ""));
        let n: Vec<i64> = value.split('.').filter_map(|x| x.parse().ok()).collect();
        match (key, &n[..]) {
            ("gain", [r, g, b]) => s.gain = [*r, *g, *b].map(|x| x.max(0) as u32),
            ("light", [b, c]) => (s.brightness, s.contrast) = (*b as i32, (*c).max(0) as u32),
            ("crop", [t, l, hh, w]) => s.crop = Crop { top: *t as u32, left: *l as u32, height: *hh as u32, width: *w as u32 },
            ("gray", _) => s.gray = true,
            ("chw", _) => s.chw = true,
            _ => {}
        }
    }
    s.normalized()
}

fn rows<const N: usize>(rows: &[[u32; N]]) -> String {
    rows.iter().map(|r| r.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("  ")
}

/// The program a state writes: the picture as a tensor, the gains,
/// brightness and contrast, the crop, the channels first, gray, and the
/// first elements in memory as stored, each with a `###` line.
pub fn program(st: &State) -> String {
    let st = st.normalized();
    let c = st.crop;
    let gain = st.gain.map(ratio).join(" ");
    let n = c.height * c.width * 3;
    let mut p = String::from("# An RGB image as a tensor: its controls wrote this program.\n\"tn:\" u_se< \"Tensor\"\n\"ct:\" u_se< \"Contract\"\n");
    p += "### An 8 by 8 picture, each pixel a color's number, and each color's red, green and blue (0 to 255)\n";
    p += &format!("pic := {SIZE} {SIZE} r_eshape {}\ncolors := {} 3 r_eshape {}\n", rows(&PICTURE), COLORS.len(), rows(&COLORS));
    p += "### The image as a tensor, height by width by channels (HWC): each number picks its color's row\nimg := f_loat pic s_elect colors\ntn:d_escribe img\n";
    p += &format!(
        "### Channel gains {gain} (red, green, blue): the vector broadcast along the channel axis, explicitly\ngain := {gain}\nscaled := img * (s_hape img) tn:b_roadcastTo gain\n"
    );
    p += &format!(
        "### Brightness {} and contrast {}: stretched around the middle, 127.5, and kept within 0 to 255\nlit := 0.0 m_ax 255.0 m_in {}.0 + 127.5 + {} * scaled - 127.5\n",
        st.brightness,
        ratio(st.contrast),
        st.brightness,
        ratio(st.contrast)
    );
    p += &format!(
        "### Cropped to rows {} to {} and columns {} to {}: a slice along the first two axes\ncrop := {} s_elect {} s_elect_2 lit\ntn:d_escribe crop\n",
        c.top,
        c.top + c.height - 1,
        c.left,
        c.left + c.width - 1,
        span(c.top, c.height),
        span(c.left, c.width)
    );
    p += "### Its channels moved first (CHW), a permute: three matrices, red, green and blue\nchw := 3 1 2 tn:p_ermute crop\ntn:d_escribe chw\n";
    if st.gray {
        p += &format!(
            "### Gray: each pixel's channels weighted {WEIGHTS} and summed, a contraction over the channel axis\ngray := (3, 1) ct:c_ontract (crop, {WEIGHTS})\nr_ound gray\n"
        );
    }
    match st.chw {
        false => p += &format!(
            "### In memory, stored HWC: each pixel's red, green and blue in turn (the first 12 of {n})\n12 t_ake r_avel r_ound crop\n"
        ),
        true => p += &format!(
            "### In memory, stored CHW: all the red, then all the green, then all the blue (the first 12 of {n})\n12 t_ake r_avel r_ound chw\n"
        ),
    }
    p
}

const MARK: &str = "@@rgb ";

fn probes(st: &State) -> String {
    let line = |name: &str, expr: &str| format!("\"{MARK}{name} \" c_at f_ormat {expr}\n");
    let mut p = line("shape", if st.chw { "s_hape chw" } else { "s_hape crop" });
    p += &line("image", "r_avel r_ound crop");
    p += &line("channels", "r_avel r_ound chw");
    if st.gray {
        p += &line("gray", "r_avel r_ound gray");
    }
    p
}

/// What the page shows of a state's run: the program's output and
/// error; the stored tensor's shape; the cropped image's height and
/// width; its values HWC (each pixel's red, green, blue), its channels
/// CHW (the red plane, the green, the blue) and gray, rounded to Ints.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Shown {
    pub out: String,
    pub err: String,
    pub shape: Vec<u32>,
    pub height: usize,
    pub width: usize,
    pub image: Vec<u32>,
    pub channels: Vec<u32>,
    pub gray: Vec<u32>,
}

/// Run a state's program, its probes appended, and read what they print.
pub fn play(st: &State) -> Shown {
    let st = st.normalized();
    let ran = crate::run(&format!("{}{}", program(&st), probes(&st)));
    let (out, found) = crate::probed(&ran.out, MARK);
    let ints = |v: &str| v.split_whitespace().filter_map(|n| n.parse().ok()).collect::<Vec<u32>>();
    let mut shown = Shown { out, err: ran.err, height: st.crop.height as usize, width: st.crop.width as usize, ..Shown::default() };
    for (name, v) in found {
        match name.as_str() {
            "shape" => shown.shape = ints(&v),
            "image" => shown.image = ints(&v),
            "channels" => shown.channels = ints(&v),
            "gray" => shown.gray = ints(&v),
            _ => {}
        }
    }
    shown
}
