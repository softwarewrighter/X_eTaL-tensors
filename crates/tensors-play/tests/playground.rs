//! The tensor playground (the research's Demo 1): each state of its
//! controls writes an X_eTaL program, and what the page paints (values,
//! strides, the index's place in memory, a slice's and a view's
//! addresses) is what that program, run on the engine, prints.

use tensors_play::playground::{Slice, State, View, blocks, offset_formula, parse, play, program, reshape_options};

fn state(shape: &[u32], index: &[u32], slice: Option<(usize, u32, u32)>, view: View) -> State {
    State {
        shape: shape.to_vec(),
        float: false,
        index: index.to_vec(),
        slice: slice.map(|(axis, start, count)| Slice { axis, start, count }),
        view,
    }
}

#[test]
fn the_default_state_writes_this_program() {
    assert_eq!(
        program(&State::default()),
        "\
# The tensor playground: its controls wrote this program.
\"tn:\" u_se< \"Tensor\"
\"ly:\" u_se< \"Layout\"
### A rank-3 tensor of shape 2 3 4, its elements 1 to 24 in order
t := 2 3 4 r_eshape r_ange 24
t
tn:d_escribe t
### In memory: one row of 24 elements, and for each axis a stride, how far apart its neighbors lie
r_avel t
ly:s_trides s_hape t
### The element at index 2 1 3 (one s_elect per axis) and its place in memory, counted from 0
i := 2 1 3
3 s_elect 1 s_elect 2 s_elect t
i ly:o_ffsetOf ly:v_iew t
### A slice, as a view: 2 items from item 2 along axis 2; nothing is copied
s := 2 2 2 ly:s_liceView ly:v_iew t
ly:m_aterialize s
ly:a_ddresses s
### The transpose, as a view: the shape and the strides reversed, the memory untouched
v := ly:t_ransposeView ly:v_iew t
v
ly:m_aterialize v
ly:a_ddresses v
"
    );
}

#[test]
fn each_control_changes_its_part_of_the_program() {
    let float = State { float: true, ..State::default() };
    assert!(program(&float).contains("t := 2 3 4 r_eshape f_loat r_ange 24\n"));
    assert!(program(&float).contains("its elements 1.0 to 24.0 in order"));

    let reshaped = State { view: View::Reshape(vec![4, 6]), ..State::default() };
    assert!(program(&reshaped).contains(
        "### Reshaped to 4 6, as a view: the same memory in another shape, with its own strides\n\
         v := 4 6 ly:r_eshapeView ly:v_iew t\n"
    ));

    let plain = state(&[5], &[3], None, View::None);
    let p = program(&plain);
    assert!(p.contains("### A rank-1 tensor of shape 5, its elements 1 to 5 in order\nt := 5 r_eshape r_ange 5\n"), "{p}");
    assert!(p.contains("i := 3\n3 s_elect t\n"), "{p}");
    assert!(!p.contains("s :="), "no slice: {p}");
    assert!(!p.contains("v :="), "no view: {p}");

    let scalar = state(&[], &[], None, View::None);
    let p = program(&scalar);
    assert!(p.contains("### A rank-0 tensor, a scalar: its one element 1\nt := (0 t_ake 1) r_eshape r_ange 1\n"), "{p}");
    assert!(p.contains("one row of 1 element, and no strides: a scalar has no axes"), "{p}");
    assert!(!p.contains("i :="), "a scalar has no index: {p}");
}

#[test]
fn the_page_shows_what_the_program_prints() {
    let shown = play(&State::default());
    assert_eq!(shown.err, "");
    assert!(shown.out.starts_with(" 1  2  3  4\n"), "{}", shown.out);
    assert!(shown.out.contains("shape 2 3 4, rank 3, 24 elements\n"));
    assert!(!shown.out.contains("@@"), "the probes are not shown: {}", shown.out);
    assert_eq!(shown.values, (1..=24).map(|n| n.to_string()).collect::<Vec<_>>());
    assert_eq!(shown.strides, vec![12, 4, 1]);
    assert_eq!(shown.at, Some(14));
    assert_eq!(shown.slice, vec![4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 20, 21, 22, 23]);
    assert_eq!(shown.view_strides, vec![1, 4, 12]);
    assert_eq!(shown.view, vec![0, 12, 4, 16, 8, 20, 1, 13, 5, 17, 9, 21, 2, 14, 6, 18, 10, 22, 3, 15, 7, 19, 11, 23]);
    let v: Vec<String> = shown.view.iter().map(|a| (a + 1).to_string()).collect();
    assert_eq!(shown.view_values, v);
    assert_eq!(shown.types.first(), Some(&("t".to_string(), "Int".to_string())));

    let reshaped = play(&State { view: View::Reshape(vec![4, 6]), float: true, ..State::default() });
    assert_eq!(reshaped.err, "");
    assert_eq!(reshaped.view_strides, vec![6, 1]);
    assert_eq!(reshaped.view, (0..24).collect::<Vec<u64>>());
    assert_eq!(reshaped.values[0], "1.0");
    assert_eq!(reshaped.types.first(), Some(&("t".to_string(), "Float".to_string())));

    let scalar = play(&state(&[], &[], None, View::None));
    assert_eq!(scalar.err, "");
    assert_eq!(scalar.values, vec!["1"]);
    assert!(scalar.strides.is_empty());
    assert_eq!(scalar.at, None);
}

#[test]
fn the_offset_is_the_index_against_the_strides() {
    assert_eq!(offset_formula(&[2, 1, 3], &[12, 4, 1]), ("(2-1)*12 + (1-1)*4 + (3-1)*1".to_string(), 14));
    assert_eq!(offset_formula(&[3], &[1]), ("(3-1)*1".to_string(), 2));
}

#[test]
fn the_controls_keep_the_state_valid() {
    let s = State::default();
    let s = s.shrink(3);
    assert_eq!((s.shape.clone(), s.index.clone()), (vec![2, 3, 3], vec![2, 1, 3]));
    let s = s.shrink(3);
    assert_eq!((s.shape.clone(), s.index.clone()), (vec![2, 3, 2], vec![2, 1, 2]));
    assert_eq!(s.view, View::Transpose, "a transpose fits any shape");

    let r = State { view: View::Reshape(vec![4, 6]), ..State::default() }.grow(1);
    assert_eq!(r.shape, vec![3, 3, 4]);
    assert_eq!(r.view, View::None, "a reshape to 4 6 no longer fits 36 elements");

    let a = State::default().add_axis();
    assert_eq!((a.shape.clone(), a.index.clone()), (vec![2, 3, 4, 2], vec![2, 1, 3, 1]));

    let d = State::default().remove_axis(2);
    assert_eq!((d.shape.clone(), d.index.clone()), (vec![2, 4], vec![2, 3]));
    assert_eq!(d.slice, Some(Slice { axis: 2, start: 2, count: 2 }));

    let c = state(&[3], &[3], Some((1, 2, 2)), View::Transpose).shrink(1);
    assert_eq!((c.index.clone(), c.slice.clone()), (vec![2], Some(Slice { axis: 1, start: 2, count: 1 })));

    let z = state(&[3], &[2], Some((1, 1, 2)), View::Transpose).remove_axis(1);
    assert_eq!(z, state(&[], &[], None, View::None), "a scalar has no index, slice or view");

    let big = state(&[5, 5, 4], &[1, 1, 1], None, View::None);
    assert!(!big.can_grow(3), "125 elements is past the limit");
    assert!(big.can_grow(1) || big.shape[0] == 6);
    assert!(!big.add_axis_ok(), "200 elements");
    assert_eq!(big.grow(3), big, "a control past the limit changes nothing");
    assert!(state(&[1], &[1], None, View::None).shrink(1).shape == vec![1], "a length stays 1 or more");
}

#[test]
fn reshape_offers_every_shape_of_the_same_size() {
    assert_eq!(reshape_options(&[2, 3]), vec![vec![6], vec![3, 2]]);
    assert_eq!(reshape_options(&[2, 3, 4]).len(), 15);
    assert_eq!(reshape_options(&[7]), Vec::<Vec<u32>>::new());
}

#[test]
fn the_grid_shows_a_matrix_per_leading_index() {
    let b = blocks(&[2, 3, 4]);
    assert_eq!(b.len(), 2);
    assert_eq!((b[1].label.as_str(), b[1].rows, b[1].cols, b[1].first), ("2 . .", 3, 4, 12));
    let b = blocks(&[2, 2, 2, 3]);
    assert_eq!((b.len(), b[3].label.as_str(), b[3].first), (4, "2 2 . .", 18));
    assert_eq!(blocks(&[5])[0].label, "");
    assert_eq!((blocks(&[5])[0].rows, blocks(&[5])[0].cols), (1, 5));
    assert_eq!((blocks(&[])[0].rows, blocks(&[])[0].cols), (1, 1));
}

#[test]
fn the_state_rides_in_the_address() {
    let d = State::default();
    assert_eq!(d.hash(), "#playground&shape=2.3.4&at=2.1.3&slice=2.2.2&view=t");
    assert_eq!(parse("#playground&shape=2.3.4&at=2.1.3&slice=2.2.2&view=t"), d);
    assert_eq!(parse("#playground"), d);
    let s = State { float: true, view: View::Reshape(vec![4, 6]), slice: None, ..State::default() };
    assert_eq!(s.hash(), "#playground&shape=2.3.4&at=2.1.3&view=4.6&float");
    assert_eq!(parse(&s.hash()), s);
    let scalar = state(&[], &[], None, View::None);
    assert_eq!(parse(&scalar.hash()), scalar);
    assert_eq!(parse("#playground&shape=9.9.9&at=7"), state(&[6, 6, 3], &[6, 1, 1], None, View::None), "clamped to the limits");
    assert!(tensors_play::playground::is_route("#playground&shape=2"));
    assert!(!tensors_play::playground::is_route("#demo-01-scalar-to-tensor"));
}

#[test]
fn every_small_state_runs_and_agrees_with_the_strides() {
    let mut shapes: Vec<Vec<u32>> = vec![vec![]];
    for r in 1..=3 {
        let prev: Vec<Vec<u32>> = shapes.iter().filter(|s| s.len() == r - 1).cloned().collect();
        for s in prev {
            for n in 1..=3 {
                let mut t = s.clone();
                t.push(n);
                shapes.push(t);
            }
        }
    }
    for shape in shapes {
        let n: u32 = shape.iter().product();
        let last = shape.clone();
        let slice = (!shape.is_empty()).then(|| Slice { axis: shape.len(), start: 1, count: *shape.last().unwrap() });
        let mut views = vec![View::None];
        if !shape.is_empty() {
            views.push(View::Transpose);
        }
        if !shape.is_empty() {
            views.extend(reshape_options(&shape).into_iter().take(1).map(View::Reshape));
        }
        for view in views {
            let st = State { shape: shape.clone(), float: false, index: last.clone(), slice: slice.clone(), view };
            let shown = play(&st);
            assert_eq!(shown.err, "", "{st:?}");
            assert_eq!(shown.values.len() as u32, n, "{st:?}");
            if !shape.is_empty() {
                assert_eq!(shown.at, Some(offset_formula(&st.index, &shown.strides).1), "{st:?}");
                assert_eq!(shown.at, Some(n as u64 - 1), "the last index is the last place: {st:?}");
                assert_eq!(shown.slice.len() as u32, n, "a slice of a whole axis reads it all: {st:?}");
            }
            if st.view != View::None {
                let mut seen = shown.view.clone();
                seen.sort();
                assert_eq!(seen, (0..n as u64).collect::<Vec<_>>(), "a view reaches each place once: {st:?}");
            }
        }
    }
}
