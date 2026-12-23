//! The notebook: a program a statement at a time, each statement's
//! output under it, and each top-level binding's type, shape, rank,
//! elements and bytes (Layout's b_ytes at the element type's width).

use tensors_play::{bindings_of, check, demo, demos, notebook};

#[test]
fn a_link_can_ask_for_the_notebook() {
    assert!(tensors_play::notebook_on_open("?notebook"));
    assert!(!tensors_play::notebook_on_open("?run"));
    assert!(!tensors_play::runs_on_open("?notebook"));
}

#[test]
fn a_link_can_ask_for_the_first_statements_run() {
    assert_eq!(tensors_play::notebook_cells("?notebook=2"), Some(2));
    assert_eq!(tensors_play::notebook_cells("?run&notebook=1"), Some(1));
    assert_eq!(tensors_play::notebook_cells("?notebook"), None);
    assert_eq!(tensors_play::notebook_cells("?notebook=x"), None);
    assert!(tensors_play::notebook_on_open("?notebook=2"));
}

#[test]
fn check_names_each_binding_and_its_type() {
    let src = "x := 2 3 r_eshape r_ange 6\n(p, q) := (1, 2.5)\nt := (1, 2.5)\nx\n";
    assert_eq!(
        bindings_of(&check(src)),
        vec![
            ("x".to_string(), "Int".to_string()),
            ("p".to_string(), "Int".to_string()),
            ("q".to_string(), "Float".to_string()),
            ("t".to_string(), "(Int, Float)".to_string()),
        ]
    );
}

#[test]
fn each_statement_has_its_output_and_each_binding_its_shape() {
    let src = "# a matrix\nx := 2 3 r_eshape r_ange 6\nx\ns := 7.0\nn := \"abc\"\nt := (1, 2.5)\n'+ r_/ x\n# the end\n";
    let nb = notebook(src);
    assert_eq!(nb.err, "");
    let cells: Vec<(&str, &str)> = nb.cells.iter().map(|c| (c.src.as_str(), c.out.as_str())).collect();
    assert_eq!(
        cells,
        vec![
            ("# a matrix\nx := 2 3 r_eshape r_ange 6", ""),
            ("x", "1 2 3\n4 5 6\n"),
            ("s := 7.0", ""),
            ("n := \"abc\"", ""),
            ("t := (1, 2.5)", ""),
            ("'+ r_/ x", "5 7 9\n"),
            ("# the end", ""),
        ]
    );
    let b: Vec<String> = nb.bindings.iter().map(|b| format!("{b}")).collect();
    assert_eq!(
        b,
        vec![
            "x Int shape 2 3, rank 2, 6 elements, 48 bytes (cell 1)",
            "s Float shape (scalar), rank 0, 1 element, 8 bytes (cell 3)",
            "n Char shape 3, rank 1, 3 elements, 12 bytes (cell 4)",
            "t (Int, Float) (cell 5)",
        ]
    );
}

#[test]
fn a_program_importing_layout_is_inspected_with_its_own_alias() {
    let src = "\"ly:\" u_se< \"Layout\"\nb := 4 ly:b_ytes 2 2\nb\n";
    let nb = notebook(src);
    assert_eq!(nb.err, "");
    assert_eq!(nb.cells.last().map(|c| c.out.as_str()), Some("2\n"));
    assert_eq!(format!("{}", nb.bindings[0]), "b Int shape (scalar), rank 0, 1 element, 8 bytes (cell 1)");
}

#[test]
fn a_run_that_fails_keeps_the_bindings_before_it() {
    let src = "x := 1 2 3\nx\ny := 2 2 r_eshape x\nz := x + 1 2\nz\n";
    let nb = notebook(src);
    assert!(nb.err.starts_with("error[shape-mismatch]"), "{}", nb.err);
    assert_eq!(nb.cells.len(), 5, "the failing statement is the last cell: {:?}", nb.cells);
    let b: Vec<String> = nb.bindings.iter().map(|b| format!("{b}")).collect();
    assert_eq!(
        b,
        vec![
            "x Int shape 3, rank 1, 3 elements, 24 bytes (cell 1)",
            "y Int shape 2 2, rank 2, 4 elements, 32 bytes (cell 3)",
            "z Int (cell 4)",
        ]
    );
}

#[test]
fn a_program_that_does_not_check_has_no_cells() {
    let nb = notebook("x := 1 2 3\ny := x + \"a\"\n");
    assert!(nb.err.starts_with("error[type-mismatch]"), "{}", nb.err);
    assert!(nb.cells.is_empty());
}

#[test]
fn every_demo_as_a_notebook_prints_its_recorded_output() {
    for name in demos() {
        let (src, recorded) = demo(name).unwrap();
        let nb = notebook(src);
        assert_eq!(nb.err, "", "{name}");
        let out: String = nb.cells.iter().map(|c| c.out.as_str()).collect();
        assert_eq!(out, recorded, "{name}");
        let text: Vec<&str> = nb.cells.iter().map(|c| c.src.as_str()).collect();
        assert_eq!(text.join("\n").trim_end(), src.trim_end(), "{name}: the cells are the program");
        for b in &nb.bindings {
            if ["Int", "Float", "Char"].contains(&b.ty.as_str()) {
                assert!(b.shape.is_some() && b.bytes.is_some(), "{name}: {b}");
            }
        }
    }
}

#[test]
fn bytes_take_one_byte_each() {
    let nb = notebook("b := b_yte 2 3 r_eshape r_ange 6\n");
    assert_eq!(nb.err, "");
    assert_eq!(format!("{}", nb.bindings[0]), "b Byte shape 2 3, rank 2, 6 elements, 6 bytes (cell 1)");
}

#[test]
fn nothing_is_added_to_the_program_so_no_alias_of_its_own_can_clash() {
    let src = "\"nbly:\" u_se< \"Tensor\"\nx := 2 3 nbly:r_eshapeTo r_ange 6\n";
    let nb = notebook(src);
    assert_eq!(nb.err, "");
    assert_eq!(nb.bindings[0].shown_shape().as_deref(), Some("2 3"));
}

#[test]
fn the_bytes_are_layouts_b_ytes() {
    let src = "\"ly:\" u_se< \"Layout\"\ni := 3 4 r_eshape r_ange 12\nf := 5 r_eshape 1.5\nc := \"tensor\"\n";
    let nb = notebook(src);
    let probes = "64 ly:b_ytes s_hape i\n64 ly:b_ytes s_hape f\n32 ly:b_ytes s_hape c\n";
    let ran = tensors_play::run(&format!("{src}{probes}"));
    let by_layout: Vec<u64> = ran.out.lines().map(|l| l.parse().unwrap()).collect();
    let ours: Vec<u64> = nb.bindings.iter().filter_map(|b| b.bytes).collect();
    assert_eq!(ours, by_layout);
}
