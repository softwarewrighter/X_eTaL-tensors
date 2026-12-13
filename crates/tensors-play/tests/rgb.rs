//! RGB images as tensors (the research's Demo 2): each state of the
//! controls writes an X_eTaL program, and what the page paints (the
//! image, its three channels, gray, the shape line) is what that
//! program, run on the engine, prints.

use tensors_play::rgb::{Crop, State, parse, play, program};

const SKY: [u32; 3] = [120, 180, 240];
const SUN: [u32; 3] = [250, 210, 40];

#[test]
fn the_default_state_writes_this_program() {
    assert_eq!(
        program(&State::default()),
        "\
# An RGB image as a tensor: its controls wrote this program.
\"tn:\" u_se< \"Tensor\"
\"ct:\" u_se< \"Contract\"
### An 8 by 8 picture, each pixel a color's number, and each color's red, green and blue (0 to 255)
pic := 8 8 r_eshape 1 1 1 1 1 1 2 2  1 1 1 1 1 1 2 2  1 1 1 4 1 1 1 1  1 1 4 4 4 1 1 1  1 4 4 4 4 4 1 1  1 4 5 4 4 4 1 1  3 4 5 4 4 4 3 3  3 3 3 3 3 3 3 3
colors := 5 3 r_eshape 120 180 240  250 210 40  60 160 60  200 60 50  90 60 30
### The image as a tensor, height by width by channels (HWC): each number picks its color's row
img := f_loat pic s_elect colors
tn:d_escribe img
### Channel gains 1.0 1.0 1.0 (red, green, blue): the vector broadcast along the channel axis, explicitly
gain := 1.0 1.0 1.0
scaled := img * (s_hape img) tn:b_roadcastTo gain
### Brightness 0 and contrast 1.0: stretched around the middle, 127.5, and kept within 0 to 255
lit := 0.0 m_ax 255.0 m_in 0.0 + 127.5 + 1.0 * scaled - 127.5
### Cropped to rows 1 to 8 and columns 1 to 8: a slice along the first two axes
crop := (r_ange 8) s_elect (r_ange 8) s_elect_2 lit
tn:d_escribe crop
### Its channels moved first (CHW), a permute: three matrices, red, green and blue
chw := 3 1 2 tn:p_ermute crop
tn:d_escribe chw
### Gray: each pixel's channels weighted 0.299 0.587 0.114 and summed, a contraction over the channel axis
gray := (3, 1) ct:c_ontract (crop, 0.299 0.587 0.114)
r_ound gray
### In memory, stored HWC: each pixel's red, green and blue in turn (the first 12 of 192)
12 t_ake r_avel r_ound crop
"
    );
}

#[test]
fn each_control_changes_its_part_of_the_program() {
    let s = State { gain: [150, 50, 100], brightness: -30, contrast: 120, ..State::default() };
    let p = program(&s);
    assert!(p.contains("### Channel gains 1.5 0.5 1.0 (red, green, blue)"), "{p}");
    assert!(p.contains("gain := 1.5 0.5 1.0\n"), "{p}");
    assert!(p.contains("### Brightness -30 and contrast 1.2:"), "{p}");
    assert!(p.contains("lit := 0.0 m_ax 255.0 m_in -30.0 + 127.5 + 1.2 * scaled - 127.5\n"), "{p}");

    let c = State { crop: Crop { top: 2, left: 3, height: 5, width: 6 }, ..State::default() };
    let p = program(&c);
    assert!(p.contains("### Cropped to rows 2 to 6 and columns 3 to 8: a slice along the first two axes\n"), "{p}");
    assert!(p.contains("crop := (1 + r_ange 5) s_elect (2 + r_ange 6) s_elect_2 lit\n"), "{p}");
    assert!(p.contains("(the first 12 of 90)"), "{p}");

    let g = State { gray: false, chw: true, ..State::default() };
    let p = program(&g);
    assert!(!p.contains("gray :="), "{p}");
    assert!(p.contains(
        "### In memory, stored CHW: all the red, then all the green, then all the blue (the first 12 of 192)\n12 t_ake r_avel r_ound chw\n"
    ));
}

fn pixel(v: &[u32], w: usize, row: usize, col: usize) -> [u32; 3] {
    let i = ((row - 1) * w + col - 1) * 3;
    [v[i], v[i + 1], v[i + 2]]
}

#[test]
fn the_page_shows_what_the_program_prints() {
    let s = play(&State::default());
    assert_eq!(s.err, "");
    assert!(s.out.starts_with("shape 8 8 3, rank 3, 192 elements\n"), "{}", s.out);
    assert!(!s.out.contains("@@"), "{}", s.out);
    assert_eq!(s.shape, vec![8, 8, 3]);
    assert_eq!((s.height, s.width), (8, 8));
    assert_eq!(pixel(&s.image, 8, 1, 1), SKY);
    assert_eq!(pixel(&s.image, 8, 1, 7), SUN);
    assert_eq!(s.channels.len(), 192);
    assert_eq!((s.channels[0], s.channels[64], s.channels[128]), (120, 180, 240), "red, green, blue planes");
    assert_eq!(s.gray[0], 169, "0.299*120 + 0.587*180 + 0.114*240 = 168.9");
    assert_eq!(s.gray.len(), 64);

    let no_red = play(&State { gain: [0, 100, 100], ..State::default() });
    assert!(no_red.image.iter().step_by(3).all(|r| *r == 0));

    let bright = play(&State { brightness: 100, ..State::default() });
    assert_eq!(pixel(&bright.image, 8, 1, 1), [220, 255, 255], "kept within 0 to 255");

    let flat = play(&State { contrast: 0, ..State::default() });
    assert!(flat.image.iter().all(|v| *v == 128), "127.5 everywhere, rounded half to even");

    let crop = play(&State { crop: Crop { top: 2, left: 3, height: 5, width: 6 }, gray: false, chw: true, ..State::default() });
    assert_eq!(crop.err, "");
    assert_eq!(crop.shape, vec![3, 5, 6], "stored CHW");
    assert_eq!((crop.height, crop.width), (5, 6));
    assert_eq!(pixel(&crop.image, 6, 1, 5), SUN, "row 2, column 7 of the picture");
    assert!(crop.gray.is_empty());
}

#[test]
fn the_controls_stay_in_range() {
    let s = State {
        gain: [250, 55, 0],
        brightness: -140,
        contrast: 333,
        crop: Crop { top: 7, left: 0, height: 5, width: 20 },
        gray: true,
        chw: false,
    }
    .normalized();
    assert_eq!(s.gain, [200, 60, 0]);
    assert_eq!((s.brightness, s.contrast), (-100, 200));
    assert_eq!(s.crop, Crop { top: 7, left: 1, height: 2, width: 8 });
}

#[test]
fn the_state_rides_in_the_address() {
    let d = State::default();
    assert_eq!(d.hash(), "#rgb&gain=100.100.100&light=0.100&crop=1.1.8.8&gray");
    assert_eq!(parse("#rgb"), d);
    assert_eq!(parse(&d.hash()), d);
    let s = State { gain: [150, 50, 0], brightness: -30, contrast: 120, crop: Crop { top: 2, left: 3, height: 5, width: 6 }, gray: false, chw: true };
    assert_eq!(s.hash(), "#rgb&gain=150.50.0&light=-30.120&crop=2.3.5.6&chw");
    assert_eq!(parse(&s.hash()), s);
    assert!(tensors_play::rgb::is_route("#rgb&chw"));
    assert!(!tensors_play::rgb::is_route("#rgbx"));
}

#[test]
fn every_crop_corner_and_extreme_runs() {
    for (top, left) in [(1, 1), (1, 8), (8, 1), (4, 5), (8, 8)] {
        for (gain, brightness, contrast) in [([0, 0, 0], -100, 0), ([200, 200, 200], 100, 200)] {
            let s = State { gain, brightness, contrast, crop: Crop { top, left, height: 8, width: 8 }, gray: true, chw: top % 2 == 0 }.normalized();
            let shown = play(&s);
            assert_eq!(shown.err, "", "{s:?}");
            let (h, w) = (9 - top as usize, 9 - left as usize);
            assert_eq!(shown.image.len(), h * w * 3, "{s:?}");
            assert_eq!(shown.gray.len(), h * w, "{s:?}");
            assert!(shown.image.iter().all(|v| *v <= 255), "{s:?}");
        }
    }
}
