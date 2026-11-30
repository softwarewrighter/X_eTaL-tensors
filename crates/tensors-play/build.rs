//! Embeds the libraries a program on the site can import, by file name:
//! every libs/<Name>/src/<Name>.xtl and .xtlm of this repository, and the
//! X_eTaL-libraries libraries used here (scripts/libraries.sh: Check,
//! Strings, Parsing, Format, Lists) from the pinned clone work/libraries
//! (LIBRARIES_COMMIT); and the demos, numbered (demos/NN-name.xtl) and
//! each library's (libs/<Name>/demos/D.xtl), with their recorded outputs.

use std::fmt::Write;
use std::path::{Path, PathBuf};

const USED: [&str; 5] = ["Check", "Strings", "Parsing", "Format", "Lists"];

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut libs: Vec<(String, PathBuf)> = Vec::new();
    for dir in sorted(&root.join("libs")) {
        libs.extend(sources(&dir.join("src")));
    }
    for name in USED {
        let src = root.join("work/libraries/libs").join(name).join("src");
        let found = sources(&src);
        assert!(!found.is_empty(), "no {name} in {} (run just libraries)", src.display());
        libs.extend(found);
    }
    let mut demos: Vec<(String, PathBuf, PathBuf)> = Vec::new();
    for p in sorted(&root.join("demos")) {
        let stem = stem(&p);
        if p.extension().is_some_and(|e| e == "xtl") && stem.as_bytes()[0].is_ascii_digit() {
            demos.push((stem.clone(), p.clone(), root.join("demos/baselines").join(format!("{stem}.out"))));
        }
    }
    for dir in sorted(&root.join("libs")) {
        let lib = dir.file_name().unwrap().to_string_lossy().into_owned();
        for p in sorted(&dir.join("demos")) {
            let stem = stem(&p);
            demos.push((format!("{lib}/{stem}"), p.clone(), dir.join("tests").join(format!("demo-{stem}.out"))));
        }
    }
    let mut out = String::from("/// The libraries: (file name, text).\npub static LIBRARIES: &[(&str, &str)] = &[\n");
    for (name, path) in &libs {
        println!("cargo:rerun-if-changed={}", path.display());
        writeln!(out, "    ({name:?}, include_str!({:?})),", path.canonicalize().unwrap()).unwrap();
    }
    out.push_str("];\n/// This repository's libraries, which the static site has source pages for.\npub static HERE: &[&str] = &[\n");
    for dir in sorted(&root.join("libs")) {
        if dir.join("src").is_dir() {
            writeln!(out, "    {:?},", dir.file_name().unwrap().to_string_lossy()).unwrap();
        }
    }
    out.push_str("];\n/// The demos: (name, program, recorded output), numbered first.\npub static DEMOS: &[(&str, &str, &str)] = &[\n");
    for (name, src, rec) in &demos {
        println!("cargo:rerun-if-changed={}", src.display());
        println!("cargo:rerun-if-changed={}", rec.display());
        writeln!(out, "    ({name:?}, include_str!({:?}), include_str!({:?})),", src.canonicalize().unwrap(), rec.canonicalize().unwrap()).unwrap();
    }
    out.push_str("];\n");
    println!("cargo:rerun-if-changed={}", root.join("demos").display());
    println!("cargo:rerun-if-changed={}", root.join("libs").display());
    let target = Path::new(&std::env::var("OUT_DIR").unwrap()).join("collection.rs");
    std::fs::write(target, out).unwrap();
}

/// The entries of dir, sorted by name (none if it does not exist).
fn sorted(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|e| e.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    v.sort();
    v
}

/// The .xtl and .xtlm files of a library's src/, by file name.
fn sources(src: &Path) -> Vec<(String, PathBuf)> {
    sorted(src)
        .into_iter()
        .filter(|p| p.extension().is_some_and(|e| e == "xtl" || e == "xtlm"))
        .map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), p))
        .collect()
}

fn stem(p: &Path) -> String {
    p.file_stem().unwrap_or_default().to_string_lossy().into_owned()
}
