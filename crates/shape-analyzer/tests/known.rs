//! Shapes known before the run, from what a program writes.

use shape_analyzer::read;

const PROGRAM: &str = r#""tn:" u_se< "Tensor"
a := 2 3 r_eshape 0
s := s_hape a
n := '+ r_/ a
(b, c) := (a, 1 2)
d := { x -> x * 2 } a
e := 1 2 { x y -> x c_at y } 3
f := 4 tn:f_ill 1.5
g := tn:z_eros 3 2
h := tn:a_range 5
i := -2 t_ake s c_at 7
j := 2 3 r_equireShape a
k := 1 d_rop a
l := a '+ '* i_nner 3 4 r_eshape 0
m := { @ -> 0 < 1 ? a
 2 3 r_eshape 1 } @
o := 1 2 + 3 4 5
p := "hi"
q! := 1 2
t := t_ally a
"#;

/// Each top-level binding, as `name fact`.
fn shown(src: &str) -> Vec<String> {
    let read = read(src).unwrap_or_else(|e| panic!("{e}"));
    let known = read.known();
    known.bindings.iter().map(|b| format!("{} {}", b.name, b.fact)).collect()
}

#[test]
fn shapes_from_what_is_written() {
    let want = [
        "a [2, 3]",
        "s [2] = <2, 3>",
        "n [3]",
        "b [2, 3]",
        "c [2] = <1, 2>",
        "d [2, 3]",
        "e [3] = <1, 2, 3>",
        "f [4]",
        "g [3, 2]",
        "h [5]",
        "i [2] = <3, 7>",
        "j [2, 3]",
        "k [1, 3]",
        "l [2, 4]",
        "m [2, 3]",
        // The run fails here: 2 items and 3.
        "o _",
        "p [2]",
        // Mutable: it may change.
        "q! _",
        "t []",
    ];
    assert_eq!(shown(PROGRAM), want);
}

#[test]
fn facts_inside_a_function() {
    let src = "u:f_ := { x -> y := 2 2 r_eshape x\n y }\nu:f_ 1\n";
    let read = read(src).unwrap_or_else(|e| panic!("{e}"));
    let known = read.known();
    let shapes: Vec<String> = known.facts.values().map(ToString::to_string).collect();
    assert!(shapes.contains(&"[2, 2]".to_string()), "{shapes:?}");
}
