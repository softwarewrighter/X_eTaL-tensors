//! `shapes PROGRAM.xtl`: the shape errors of the program's calls of the
//! tensor libraries' exports, found before it runs, each as X_eTaL
//! prints an error. Exit 1 when there is one, or the program does not
//! load or type-check.

use std::process::ExitCode;

fn main() -> ExitCode {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: shapes PROGRAM.xtl");
        return ExitCode::from(2);
    };
    let src = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("shapes: {path}: {e}");
            return ExitCode::from(2);
        }
    };
    let name = std::path::Path::new(&path).file_name().map_or(path.clone(), |n| n.to_string_lossy().into_owned());
    let read = match shape_analyzer::read_as(&name, &src) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let found = read.findings();
    for f in &found {
        eprintln!("{}", read.shown(f));
    }
    let calls = read.calls().iter().filter(|c| c.at.file == 0).count();
    match found.len() {
        0 => {
            println!("shapes: {name}: no shape error found before the run ({calls} library calls)");
            ExitCode::SUCCESS
        }
        n => {
            eprintln!("shapes: {name}: {n} shape error{} found before the run", if n == 1 { "" } else { "s" });
            ExitCode::FAILURE
        }
    }
}
