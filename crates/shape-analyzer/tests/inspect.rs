//! The inspector: each top-level binding's shape, rank, element type,
//! bytes and strides, and the operation that made it.

use shape_analyzer::{inspect, read, shown_rows};

const PROGRAM: &str = r#""ct:" u_se< "Contract"
a := 2 3 r_eshape 1.0
b := a ct:m_atmul 3 4 r_eshape 1.0
s := s_hape b
n := 7
(p, q) := (a, "hi")
f := { x -> x * 2 }
h! := 4 r_eshape 0
u:r_ows! := { k -> (k c_at 3) r_eshape 0 }
r := u:r_ows! 5
t := r ct:m_atmul 3 2 r_eshape 0
"#;

/// The table's cells, a row a line: columns lie two spaces apart or more.
fn cells(table: &str) -> Vec<Vec<String>> {
    let row = |l: &str| l.split("  ").map(str::trim).filter(|c| !c.is_empty()).map(String::from).collect();
    table.lines().map(row).collect()
}

#[test]
fn each_binding_known_without_running() {
    let read = read(PROGRAM).unwrap_or_else(|e| panic!("{e}"));
    let shown = shown_rows(&inspect(&read, PROGRAM, false));
    let want: Vec<Vec<&str>> = vec![
        vec!["name", "type", "shape", "rank", "elements", "bytes", "strides", "made by", "line", "known"],
        vec!["a", "Float", "2 3", "2", "6", "48", "3 1", "r_eshape", "2", "before the run"],
        vec!["b", "Float", "2 4", "2", "8", "64", "4 1", "ct:m_atmul", "3", "before the run"],
        vec!["s", "Int", "2", "1", "2", "16", "1", "s_hape", "4", "before the run"],
        vec!["n", "Int", "scalar", "0", "1", "8", "-", "a literal", "5", "before the run"],
        vec!["p", "Float", "2 3", "2", "6", "48", "3 1", "a tuple, part 1", "6", "before the run"],
        vec!["q", "Char", "2", "1", "2", "8", "1", "a tuple, part 2", "6", "before the run"],
        vec!["f", "Num a => a -> a", "-", "-", "-", "-", "-", "a function", "7", "-"],
        vec!["h!", "Int", "?", "?", "?", "?", "?", "r_eshape", "8", "no (mutable)"],
        vec!["r", "Int", "?", "?", "?", "?", "?", "u:r_ows!", "10", "no"],
        vec!["t", "Int", "_ 2", "2", "?", "?", "?", "ct:m_atmul", "11", "in part"],
        vec!["? not known before the run (just inspect --run fills it in)"],
    ];
    assert_eq!(cells(&shown), want, "{shown}");
}

#[test]
fn a_run_fills_in_the_rest() {
    let read = read(PROGRAM).unwrap_or_else(|e| panic!("{e}"));
    let shown = shown_rows(&inspect(&read, PROGRAM, true));
    let rows = cells(&shown);
    let row = |name: &str| rows.iter().find(|r| r[0] == name).cloned().unwrap_or_default();
    assert_eq!(row("r"), ["r", "Int", "5 3", "2", "15", "120", "3 1", "u:r_ows!", "10", "from the run"]);
    assert_eq!(row("h!")[2..5], ["4", "1", "4"]);
    assert_eq!(row("a")[9], "before the run");
    assert_eq!(row("t")[2..], ["5 2", "2", "10", "80", "2 1", "ct:m_atmul", "11", "from the run"]);
}

#[test]
fn every_demo_inspected_with_a_run_has_each_shape() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut dirs = vec![root.join("demos")];
    dirs.extend(tensors_play::HERE.iter().map(|l| root.join(format!("libs/{l}/demos"))));
    let mut problems = Vec::new();
    for dir in dirs {
        for f in std::fs::read_dir(&dir).expect("a directory").map(|e| e.expect("an entry").path()) {
            if f.extension().is_none_or(|x| x != "xtl") {
                continue;
            }
            let src = std::fs::read_to_string(&f).expect("a program");
            let read = read(&src).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
            let before = inspect(&read, &src, false);
            let after = inspect(&read, &src, true);
            let ran = shape_analyzer::ran(&src);
            for (b, a) in before.iter().zip(&after) {
                let bound = ran.iter().any(|(n, s)| *n == a.name && s.is_some());
                if bound && a.source == shape_analyzer::Source::Unknown {
                    problems.push(format!("{}: {} is still unknown after the run", f.display(), a.name));
                }
                if b.source == shape_analyzer::Source::Before && b.shape() != a.shape() {
                    problems.push(format!("{}: {} changed with the run", f.display(), a.name));
                }
            }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
