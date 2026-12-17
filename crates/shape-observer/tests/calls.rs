//! What the observer reports of a run.

use shape_observer::observe;

fn calls(src: &str) -> Vec<String> {
    let seen = observe(src);
    seen.calls.iter().map(|c| format!("{}{c}", "  ".repeat(c.inside))).collect()
}

#[test]
fn every_call_is_seen_with_its_operands_and_result() {
    let src = "\"ct:\" u_se< \"Contract\"\na := 2 3 r_eshape r_ange 6\na ct:m_atmul o_\\ a\n'ct:d_ot 1 2 3 4 5 6\n";
    let src = src.replace("'ct:d_ot 1 2 3 4 5 6\n", "1 2 3 ct:d_ot 4 5 6\n");
    assert_eq!(
        calls(&src),
        ["[2, 3] Contract:m_atmul [3, 2] -> [2, 2]", "[3] = <1, 2, 3> Contract:d_ot [3] = <4, 5, 6> -> [] = <32>"]
    );
}

#[test]
fn a_call_inside_another_is_seen_too() {
    let src = "\"nn:\" u_se< \"Neural\"\nnn:d_ense (1 2 r_eshape 1, 2 3 r_eshape 1, 3 r_eshape 0)\n";
    let seen = calls(src);
    assert_eq!(seen[0], "Neural:d_ense ([1, 2], [2, 3], [3] = <0, 0, 0>) -> [1, 3]");
    assert_eq!(seen[1], "  [1, 2] Contract:m_atmul [2, 3] -> [1, 3]");
}

#[test]
fn a_call_that_fails_has_no_result_whether_or_not_the_error_is_caught() {
    let fails = "\"ct:\" u_se< \"Contract\"\n1 2 ct:d_ot 1 2 3\n";
    let seen = observe(fails);
    assert!(seen.err.starts_with("error[length-mismatch]"), "{}", seen.err);
    assert_eq!(seen.calls[0].to_string(), "[2] = <1, 2> Contract:d_ot [3] = <1, 2, 3> -> error");
    let caught = "\"ct:\" u_se< \"Contract\"\n'{ @ -> 1 2 ct:d_ot 1 2 3 } []T_RAP '{ e -> []R_ECOVER 1 ct:o_uter 2 }\n1 2 ct:d_ot 3 4\n";
    let seen = observe(caught);
    assert_eq!((seen.err.as_str(), seen.out.as_str()), ("", "2\n11\n"));
    let each: Vec<String> = seen.calls.iter().map(|c| c.to_string()).collect();
    assert_eq!(each, [
        "[2] = <1, 2> Contract:d_ot [3] = <1, 2, 3> -> error",
        "[] = <1> Contract:o_uter [] = <2> -> [] = <2>",
        "[2] = <1, 2> Contract:d_ot [2] = <3, 4> -> [] = <11>",
    ]);
}

#[test]
fn the_program_prints_what_it_prints_when_run() {
    for name in ["07-tensor-contraction", "Layout/memory-explorer"] {
        let (src, recorded) = tensors_play::demo(name).unwrap();
        let seen = observe(src);
        assert_eq!((seen.err.as_str(), seen.out.as_str()), ("", recorded), "{name}");
    }
}
