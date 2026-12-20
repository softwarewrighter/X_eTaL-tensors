//! Every test and demo program read: each call of an export the analyzer
//! finds is one written there, each one written is found, and each call
//! the program makes when it runs is one of them.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use shape_analyzer::{Form, Read, read};
use shape_rules::Fact;
use tensors_play::HERE;
use xetal_lex::{TokenKind, lex};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every program: the numbered demos, and each library's tests and demos;
/// not the programs that stop when their macros expand (`panic-macro-*`),
/// which are checked to stop.
fn every_program() -> Vec<(String, String)> {
    let all = all_programs();
    for (name, src) in all.iter().filter(|(n, _)| n.contains("/panic-macro-")) {
        assert!(read(src).is_err(), "{name} reads");
    }
    all.into_iter().filter(|(n, _)| !n.contains("/panic-macro-")).collect()
}

fn all_programs() -> Vec<(String, String)> {
    let mut dirs = vec!["demos".to_string()];
    HERE.iter().for_each(|lib| dirs.extend([format!("libs/{lib}/tests"), format!("libs/{lib}/demos")]));
    let mut out = Vec::new();
    for dir in dirs {
        let mut files: Vec<PathBuf> = std::fs::read_dir(root().join(&dir))
            .unwrap_or_else(|e| panic!("{dir}: {e}"))
            .map(|e| e.expect("an entry").path())
            .filter(|p| p.extension().is_some_and(|x| x == "xtl"))
            .collect();
        files.sort();
        for f in files {
            let text = std::fs::read_to_string(&f).expect("a program");
            out.push((format!("{dir}/{}", f.file_name().unwrap_or_default().to_string_lossy()), text));
        }
    }
    out
}

/// Each library a file names, by the prefix it is written with: its
/// `u_se<` aliases (`ct:`), and `l:` for its own library.
fn aliases(name: &str, text: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let Some((alias, rest)) = line.trim().strip_prefix('"').and_then(|l| l.split_once("\" u_se< \"")) else { continue };
        out.insert(alias.to_string(), rest.trim_end_matches('"').to_string());
    }
    let file = name.rsplit('/').next().unwrap_or(name);
    if let Some(lib) = file.strip_suffix(".xtl").filter(|l| HERE.contains(l)) {
        out.insert("l:".to_string(), lib.to_string());
    }
    out
}

/// Where an export's name is written in file `file` of `read`: its
/// offset, library and export.
fn written(read: &Read, file: usize, exports: &BTreeSet<(String, String)>) -> BTreeSet<(usize, String, String)> {
    let sources = &read.loaded.sources;
    let text = sources.written_text(file);
    let prefixes = aliases(sources.name(file), text);
    let mut out = BTreeSet::new();
    let tokens = lex(text).expect("a program that loaded lexes");
    for (i, token) in tokens.iter().enumerate() {
        // Not a definition (`l:m_atmul := ...`).
        let defined = tokens.get(i + 1).is_some_and(|t| t.kind == TokenKind::Assign);
        if !matches!(token.kind, TokenKind::Func(_)) || defined {
            continue;
        }
        let word = &text[token.span.start..token.span.end];
        for (prefix, lib) in &prefixes {
            let Some(rest) = word.strip_prefix(prefix.as_str()) else { continue };
            let name = rest.split_once('_').map_or(rest, |(stem, after)| match after.chars().next() {
                Some(c) if c.is_ascii_digit() => stem,
                _ => rest,
            });
            let local = exports.iter().find(|(l, e)| l == lib && (e == rest || e == name));
            if let Some((l, e)) = local {
                out.insert((token.span.start, l.clone(), e.clone()));
            }
        }
    }
    out
}

#[test]
fn every_call_written_in_every_program_is_found_where_it_is() {
    let (mut programs, mut found) = (0, 0);
    let mut problems = Vec::new();
    let mut checked_files = BTreeSet::new();
    for (name, src) in every_program() {
        let read = read(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        let calls = read.calls();
        let exports: BTreeSet<(String, String)> =
            shape_analyzer::exports(&read.loaded).iter().map(|e| (e.library.clone(), e.name.to_string())).collect();
        let sources = &read.loaded.sources;
        for file in 0..sources.file_count() {
            let fname = sources.name(file).to_string();
            let ours = file == 0 || HERE.iter().any(|l| fname.ends_with(&format!("{l}.xtl")));
            // Each library once: it reads the same in every program.
            if !ours || (file > 0 && !checked_files.insert(fname.clone())) {
                continue;
            }
            let shown = if file == 0 { name.clone() } else { fname.clone() };
            let text = written(&read, file, &exports);
            let seen: BTreeSet<(usize, String, String)> = calls
                .iter()
                .filter(|c| c.at.file == file && !c.at.expanded)
                .map(|c| (c.at.offset, c.library.clone(), c.export.clone()))
                .collect();
            let all = calls.iter().filter(|c| c.at.file == file && !c.at.expanded).count();
            if all != seen.len() {
                problems.push(format!("{shown}: a place found twice"));
            }
            problems.extend(text.difference(&seen).map(|w| format!("{shown}: {w:?} written, not found")));
            problems.extend(seen.difference(&text).map(|s| format!("{shown}: {s:?} found, not written")));
            found += seen.len();
        }
        for c in &calls {
            let full = matches!(c.form, Form::Monadic | Form::Dyadic);
            if full != (c.operands.len() == c.arity) {
                problems.push(format!("{name}: {}:{} {:?} with {} of {} operands", c.library, c.export, c.form, c.operands.len(), c.arity));
            }
        }
        programs += 1;
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    assert!(programs > 100 && found > 700, "{programs} programs, {found} calls");
    println!("{programs} programs and {} library files read, {found} calls found where they are written", checked_files.len());
}

#[test]
fn each_call_a_program_makes_when_it_runs_is_written_in_it() {
    let mut problems = Vec::new();
    for (name, src) in every_program() {
        let read = read(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        let written: BTreeSet<(String, String)> =
            read.calls().iter().filter(|c| c.at.file == 0).map(|c| (c.library.clone(), c.export.clone())).collect();
        let ran = shape_observer::observe(&src);
        for call in ran.calls.iter().filter(|c| c.inside == 0) {
            if !written.contains(&(call.library.clone(), call.export.clone())) {
                problems.push(format!("{name}: {call} ran, and is not found in the program"));
            }
        }
    }
    problems.dedup();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// What a notebook run of `src` binds at the top level, in order: each
/// name and its shape (none for a tuple or a function).
fn ran(src: &str) -> Vec<(String, Option<Vec<usize>>)> {
    let work = || {
        tensors_play::install();
        let mut cell = |_: &str| {};
        let run = xetal_play::notebook_to(src, tensors_play::SEED, None, &mut cell, &mut std::io::sink());
        run.bindings.into_iter().map(|b| (b.name, b.shape)).collect()
    };
    std::thread::scope(|scope| {
        let worker = std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, work);
        worker.expect("a thread").join().expect("the run")
    })
}

/// How many of the run's shapes were known in full, and in part (the rank).
#[derive(Default)]
struct Share {
    shapes: usize,
    full: usize,
    rank: usize,
}

#[test]
fn every_shape_known_before_the_run_is_the_one_the_run_binds() {
    let (mut problems, mut demos, mut all) = (Vec::new(), Share::default(), Share::default());
    for (name, src) in every_program() {
        let read = read(&src).unwrap_or_else(|e| panic!("{name}: {e}"));
        let known = read.known();
        let ran = ran(&src);
        let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
        for b in &known.bindings {
            let k = seen.entry(&b.name).or_default();
            *k += 1;
            // The k-th binding of this name in the run; none when it stopped before it.
            let Some((_, shape)) = ran.iter().filter(|(n, _)| *n == b.name).nth(*k - 1) else { continue };
            let actual = shape.as_ref().map(|s| Fact::shaped(&s.iter().map(|&n| n as i64).collect::<Vec<_>>()));
            match (&b.fact, &actual) {
                (Fact::Unknown, _) => {}
                (Fact::Tuple(_), None) => {}
                (said, Some(is)) if said.holds(is) => {}
                (said, is) => problems.push(format!("{name}: {} is said to be {said}, and the run binds {is:?}", b.name)),
            }
            if actual.is_some() {
                let full = matches!(&b.fact, Fact::Array { shape: Some(s), .. } if s.iter().all(|e| e.num().is_some()));
                let rank = matches!(&b.fact, Fact::Array { shape: Some(_), .. });
                for share in [&mut all].into_iter().chain(name.contains("demos/").then_some(&mut demos)) {
                    share.shapes += 1;
                    share.full += usize::from(full);
                    share.rank += usize::from(rank);
                }
            }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    for (what, s) in [("demos", &demos), ("every program", &all)] {
        eprintln!("{what}: {} shapes bound, {} known before the run, {} more by rank", s.shapes, s.full, s.rank - s.full);
    }
    // As found (2026-12-20, every library's rules applied): demos 78 of
    // 97, every program 161 of 189.
    assert!(demos.shapes >= 90 && demos.full >= 78 && all.full >= 161, "fewer shapes than before");
}
