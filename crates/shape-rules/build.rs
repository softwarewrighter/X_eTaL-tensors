//! Embeds each library's shape rules, libs/<Name>/shapes.txt.

use std::fmt::Write;
use std::path::Path;

fn main() {
    let libs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../libs");
    println!("cargo:rerun-if-changed={}", libs.display());
    let mut files: Vec<_> = std::fs::read_dir(&libs)
        .expect("libs/")
        .filter_map(|e| e.ok().map(|e| e.path().join("shapes.txt")))
        .filter(|p| p.exists())
        .collect();
    files.sort();
    let mut out = String::from("/// Each library's rules as written: (library, text).\npub static TEXTS: &[(&str, &str)] = &[\n");
    for p in files {
        println!("cargo:rerun-if-changed={}", p.display());
        let name = p.parent().unwrap().file_name().unwrap().to_string_lossy().into_owned();
        writeln!(out, "    ({name:?}, include_str!({:?})),", p.canonicalize().unwrap()).unwrap();
    }
    out.push_str("];\n");
    std::fs::write(Path::new(&std::env::var("OUT_DIR").unwrap()).join("rules.rs"), out).unwrap();
}
