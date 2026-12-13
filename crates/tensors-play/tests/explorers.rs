//! The explorers (the research's Demos 3 and 4): the operations table,
//! each operation's program written from the shapes chosen and run, a
//! mismatch giving the library's error; and the convolution explorer,
//! its program written from the kernel, stride, padding, channels and
//! batch, the window, the output size and the feature map read back
//! from the run.

use tensors_play::conv;
use tensors_play::ops;

#[test]
fn the_matmul_row_writes_this_program() {
    assert_eq!(
        ops::program(&ops::State::of("matmul")),
        "\
# The operations table: its controls wrote this program.
\"ct:\" u_se< \"Contract\"
### Matrix multiplication: rows of a with columns of b, the shared length summed
a := 2 3 r_eshape r_ange 6
b := 3 4 r_eshape r_ange 12
c := a ct:m_atmul b
c
s_hape c
"
    );
}

#[test]
fn each_operation_gives_the_research_shapes() {
    let want: [(&str, &[u32]); 9] = [
        ("hadamard", &[3]),
        ("dot", &[]),
        ("outer", &[3, 4]),
        ("matmul", &[2, 4]),
        ("batch", &[8, 2, 4]),
        ("contract", &[2, 3, 5]),
        ("sumaxis", &[2, 4]),
        ("sumall", &[]),
        ("einsum", &[2, 4]),
    ];
    assert_eq!(ops::OPS.len(), want.len());
    for (slug, shape) in want {
        let s = ops::State::of(slug);
        let shown = ops::play(&s);
        assert_eq!(shown.err, "", "{slug}: {}", ops::program(&s));
        assert_eq!(shown.shape.as_deref(), Some(shape), "{slug}");
        assert!(!shown.out.contains("@@"), "{slug}");
    }
}

#[test]
fn a_mismatch_gives_the_library_error_naming_the_shapes() {
    let s = ops::State { b: vec![4, 3], ..ops::State::of("matmul") };
    let shown = ops::play(&s);
    assert!(shown.err.starts_with("error[shape-mismatch]: contracted lengths 3 and 4 differ: shapes 2 3 and 4 3"), "{}", shown.err);
    assert_eq!(shown.shape, None);
    assert_eq!(ops::error_line(&shown.err), "error[shape-mismatch]: contracted lengths 3 and 4 differ: shapes 2 3 and 4 3");

    let bad = ops::State { spec: "ij,j->k".into(), ..ops::State::of("einsum") };
    let shown = ops::play(&bad);
    assert!(shown.err.contains("error[bad-einsum]: output letter k is in no term of ij,j->k"), "{}", shown.err);
}

#[test]
fn the_controls_write_their_parts() {
    let c = ops::State { axes: (2, 1), a: vec![2, 3], b: vec![3, 2], ..ops::State::of("contract") };
    let p = ops::program(&c);
    assert!(p.contains("c := (2, 1) ct:c_ontract (a, b)\n"), "{p}");
    assert_eq!(ops::play(&c).shape, Some(vec![2, 2]));

    let s = ops::State { axis: 3, ..ops::State::of("sumaxis") };
    assert!(ops::program(&s).contains("c := 3 ct:s_umAxes a\n"));
    assert!(!ops::program(&s).contains("b :="), "one operand");
    assert_eq!(ops::play(&s).shape, Some(vec![2, 3]));

    let t = ops::State { spec: "ij->ji".into(), a: vec![2, 3], ..ops::State::of("einsum") };
    let p = ops::program(&t);
    assert!(p.contains("c := \"ij->ji\" ct:e_insum< c\"a\"\n"), "{p}");
    assert!(!p.contains("b :="), "{p}");
    assert_eq!(ops::play(&t).shape, Some(vec![3, 2]));

    let scalar = ops::State { a: vec![], b: vec![], ..ops::State::of("hadamard") };
    assert!(ops::program(&scalar).contains("a := (0 t_ake 1) r_eshape r_ange 1\n"));
    assert_eq!(ops::play(&scalar).shape, Some(vec![]));
}

#[test]
fn shapes_and_specs_are_read_safely() {
    assert_eq!(ops::shape_of("[2, 3]"), Some(vec![2, 3]));
    assert_eq!(ops::shape_of("2 3 4"), Some(vec![2, 3, 4]));
    assert_eq!(ops::shape_of(""), Some(vec![]));
    assert_eq!(ops::shape_of("2 x"), None);
    assert_eq!(ops::shape_of("0 3"), None, "lengths are 1 to 9");
    assert_eq!(ops::shape_of("9 9 9"), None, "at most 200 elements");
    assert_eq!(ops::shape_of("1 1 1 1 1"), None, "at most 4 axes");
    assert_eq!(ops::clean_spec("ij,jk->ik\"; x"), "ij,jk->ikx");
}

#[test]
fn the_operations_state_rides_in_the_address() {
    let s = ops::State { spec: "bij,bjk->bik".into(), a: vec![2, 2, 3], b: vec![2, 3, 4], ..ops::State::of("einsum") };
    assert_eq!(ops::parse(&s.hash()), s);
    assert!(s.hash().starts_with("#operations&op=einsum&a=2.2.3&b=2.3.4"), "{}", s.hash());
    assert_eq!(ops::parse("#operations"), ops::State::default());
    assert_eq!(ops::parse("#operations&op=matmul"), ops::State::of("matmul"));
    assert!(ops::is_route("#operations&op=dot"));
}

#[test]
fn the_default_convolution_writes_this_program() {
    assert_eq!(
        conv::program(&conv::State::default()),
        "\
# The convolution explorer: its controls wrote this program.
\"cv:\" u_se< \"Conv\"
### A 5 by 5 grayscale image, [H,W]: a bright square on a dark ground
x := 5 5 r_eshape 0 0 0 0 0  0 9 9 9 0  0 9 9 9 0  0 9 9 9 0  0 0 0 0 0
### The kernel, [3,3]: edges (the Laplacian)
k := 3 3 r_eshape 0 -1 0  -1 4 -1  0 -1 0
### Stride 1 and padding 0: each side of the output is 1 + (5 + 2*0 - 3) / 1, rounded down
3 1 0 cv:o_utSize 5
### The feature map, [Hout,Wout]: the kernel laid on each window in turn, its products summed
y := 1 0 cv:c_onv (x, k)
y
s_hape y
"
    );
}

#[test]
fn the_feature_map_and_each_window_come_from_the_run() {
    let s = conv::State::default();
    let shown = conv::play(&s);
    assert_eq!(shown.err, "");
    assert_eq!(shown.out_len, 3);
    assert_eq!(shown.y_shape, vec![3, 3]);
    assert_eq!(shown.y, vec![18, 9, 18, 9, 0, 9, 18, 9, 18]);
    assert_eq!(shown.padded.len(), 25);
    let (text, sum) = conv::breakdown(&conv::window_values(&s, &shown, 0), conv::KERNELS[0].weights);
    assert_eq!(sum, 18);
    assert!(text.starts_with("0*0 + 0*-1 + 0*0 + 0*-1 + 9*4"), "{text}");
    assert_eq!(conv::window_cells(&s, 4), vec![(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3)]);
}

#[test]
fn channels_batch_and_outputs_add_axes() {
    let s = conv::State { kernel: 1, padding: 1, channels: 3, outs: 2, batch: 2, ..conv::State::default() };
    let p = conv::program(&s);
    assert!(p.contains("x := 2 3 5 5 r_eshape "), "{p}");
    assert!(p.contains("w := 2 3 3 3 r_eshape (27 r_eshape r_avel k) c_at 27 r_eshape r_avel o_\\ k\n"), "{p}");
    assert!(p.contains("y := 1 1 cv:c_onv (x, w)\n"), "{p}");
    let shown = conv::play(&s);
    assert_eq!(shown.err, "");
    assert_eq!((shown.x_shape.clone(), shown.w_shape.clone(), shown.y_shape.clone()), (vec![2, 3, 5, 5], vec![2, 3, 3, 3], vec![2, 2, 5, 5]));
    let one = conv::play(&conv::State { kernel: 1, padding: 1, ..conv::State::default() });
    let first: Vec<i64> = shown.y[..25].to_vec();
    assert_eq!(first, one.y.iter().map(|v| v * 3).collect::<Vec<_>>(), "three identical channels, summed");

    let strided = conv::State { size: 8, kernel: 4, stride: 2, padding: 1, ..conv::State::default() };
    let shown = conv::play(&strided);
    assert_eq!(shown.out_len, 5, "1 + (8 + 2 - 2) / 2");
    assert_eq!(conv::out_len(&strided), 5);
}

#[test]
fn every_window_sums_to_its_output() {
    for size in 3..=8 {
        for stride in 1..=3 {
            for padding in 0..=2 {
                for kernel in [0, 4] {
                    let s = conv::State { size, stride, padding, kernel, ..conv::State::default() }.normalized();
                    let shown = conv::play(&s);
                    assert_eq!(shown.err, "", "{s:?}");
                    let n = conv::out_len(&s) as usize;
                    assert_eq!(shown.y.len(), n * n, "{s:?}");
                    for w in 0..n * n {
                        let (_, sum) = conv::breakdown(&conv::window_values(&s, &shown, w), conv::KERNELS[s.kernel].weights);
                        assert_eq!(sum, shown.y[w], "{s:?} window {w}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_convolution_state_stays_valid_and_rides_in_the_address() {
    let s = conv::State { size: 1, stride: 9, padding: 7, channels: 0, outs: 5, batch: 9, window: 99, ..conv::State::default() }.normalized();
    assert_eq!((s.size, s.stride, s.padding, s.channels, s.outs, s.batch), (3, 3, 2, 1, 2, 3));
    assert!(s.window < (conv::out_len(&s) * conv::out_len(&s)) as usize);
    let t = conv::State { kernel: 3, stride: 2, padding: 1, channels: 2, outs: 2, batch: 3, window: 4, ..conv::State::default() };
    assert_eq!(conv::parse(&t.hash()), t);
    assert_eq!(conv::parse("#convolution"), conv::State::default());
    assert!(conv::is_route("#convolution&size=6"));
}
