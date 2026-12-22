//! Shape errors before the run: at the call, in X_eTaL's error format,
//! with the library's own message; checked on every panic program, and
//! on every demo and passing test, which have none.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use shape_analyzer::read;
use tensors_play::HERE;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every `.xtl` program in `dir`, by its path from the repository's root.
fn programs(dir: &str) -> Vec<(String, String)> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(root().join(dir))
        .unwrap_or_else(|e| panic!("{dir}: {e}"))
        .map(|e| e.expect("an entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "xtl"))
        .collect();
    files.sort();
    let name = |f: &PathBuf| format!("{dir}/{}", f.file_name().unwrap_or_default().to_string_lossy());
    files.iter().map(|f| (name(f), std::fs::read_to_string(f).expect("a program"))).collect()
}

/// The panic programs that are not reported, each with the reason it
/// cannot be: `tests/unreported.txt`, `NAME: reason` a line.
fn unreported() -> BTreeMap<String, String> {
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/unreported.txt")).expect("the list");
    let lines = text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    lines.map(|l| l.split_once(": ").map(|(n, r)| (n.to_string(), r.to_string())).expect("NAME: reason")).collect()
}

#[test]
fn a_call_that_fails_is_reported_at_the_call_with_the_librarys_message() {
    let src = "\"ct:\" u_se< \"Contract\"\na := 2 3 r_eshape 1\nb := a ct:m_atmul 5 4 r_eshape 1\n";
    let read = read(src).unwrap_or_else(|e| panic!("{e}"));
    let found = read.findings();
    assert_eq!(found.len(), 1, "{found:?}");
    let f = &found[0];
    assert_eq!(f.message, "contracted lengths 3 and 5 differ: shapes 2 3 and 5 4");
    assert_eq!((f.code.as_str(), f.at.line, f.at.col, f.own), ("shape-mismatch", 3, 6, true));
    let shown = read.shown(f);
    assert!(shown.starts_with("error[shape-mismatch]: contracted lengths 3 and 5 differ"), "{shown}");
    assert!(shown.contains(":3:6"), "{shown}");
}

#[test]
fn a_call_that_may_pass_is_not_reported() {
    let src = "\"ct:\" u_se< \"Contract\"\nu:f_ := { x -> x ct:m_atmul 5 4 r_eshape 1 }\nu:f_ 2 5 r_eshape 1\n";
    let read = read(src).unwrap_or_else(|e| panic!("{e}"));
    assert!(read.findings().is_empty());
}

#[test]
fn each_panic_program_is_reported_as_it_fails_or_listed() {
    let listed = unreported();
    let mut problems = Vec::new();
    let mut seen = Vec::new();
    let (mut own, mut rule) = (0, 0);
    for lib in HERE {
        let dir = format!("libs/{lib}/tests");
        for (name, src) in programs(&dir).into_iter().filter(|(n, _)| n.contains("/panic-") && !n.contains("/panic-macro-")) {
            seen.push(name.clone());
            let err = std::fs::read_to_string(root().join(name.replace(".xtl", ".err"))).expect("a baseline");
            let first = err.lines().next().unwrap_or_default();
            let read = read(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
            let found = read.findings();
            match (found.first(), listed.get(&name)) {
                (Some(f), None) => {
                    let line = read.shown(f).lines().next().unwrap_or_default().to_string();
                    // In the rule's words (no stand-in could be made): the
                    // same failure, its message the run's, its code not known.
                    let said = |l: &str| l.split_once("]: ").map(|(_, m)| m.to_string());
                    let same = match f.own {
                        true => line == first,
                        false => said(&line) == said(first),
                    };
                    *if f.own { &mut own } else { &mut rule } += 1;
                    if !same {
                        problems.push(format!("{name}: reported `{line}`, the run says `{first}`"));
                    }
                }
                (None, Some(_)) => {}
                (Some(f), Some(_)) => problems.push(format!("{name}: listed as unreported, and reported: {}", f.message)),
                (None, None) => problems.push(format!("{name}: not reported and not listed (`{first}`)")),
            }
        }
    }
    eprintln!("{} panic programs: {own} reported in the library's words, {rule} in the rule's, {} not reported", seen.len(), listed.len());
    for name in listed.keys().filter(|n| !seen.contains(n)) {
        problems.push(format!("{name}: listed, and there is no such panic program"));
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn no_demo_or_passing_test_has_a_finding() {
    let mut dirs = vec!["demos".to_string()];
    HERE.iter().for_each(|lib| dirs.extend([format!("libs/{lib}/tests"), format!("libs/{lib}/demos")]));
    let mut problems = Vec::new();
    for dir in dirs {
        for (name, src) in programs(&dir).into_iter().filter(|(n, _)| !n.contains("/panic-")) {
            let read = read(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
            problems.extend(read.findings().iter().map(|f| format!("{name}: {}", read.shown(f))));
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn nothing_xetal_lint_reports_is_reported_again() {
    let mut problems = Vec::new();
    for lib in HERE {
        for (name, src) in programs(&format!("libs/{lib}/tests")).into_iter().filter(|(n, _)| !n.contains("/panic-macro-")) {
            let read = read(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
            let report = xetal_play::lint(&src);
            let linted: Vec<&str> = report.lines.iter().map(|l| l.text.as_str()).collect();
            for f in read.findings() {
                let place = format!(":{}:{}", f.at.line, f.at.col);
                if linted.iter().any(|l| l.contains(&place)) {
                    problems.push(format!("{name}: {} is also a lint finding", f.message));
                }
            }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
