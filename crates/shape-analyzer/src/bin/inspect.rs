//! `inspect [--run] PROGRAM.xtl`: each top-level binding's type, shape,
//! rank, elements, bytes and strides, and the operation that made it,
//! known before the run where the analyzer knows them; `--run` runs the
//! program as a notebook and fills in the rest.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let run = args.iter().any(|a| a == "--run");
    let files: Vec<&String> = args.iter().filter(|a| *a != "--run").collect();
    let [path] = files[..] else {
        eprintln!("usage: inspect [--run] PROGRAM.xtl");
        return ExitCode::from(2);
    };
    let src = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("inspect: {path}: {e}");
            return ExitCode::from(2);
        }
    };
    let name = std::path::Path::new(path).file_name().map_or(path.clone(), |n| n.to_string_lossy().into_owned());
    let read = match shape_analyzer::read_as(&name, &src) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    print!("{}", shape_analyzer::shown_rows(&shape_analyzer::inspect(&read, &src, run)));
    ExitCode::SUCCESS
}
