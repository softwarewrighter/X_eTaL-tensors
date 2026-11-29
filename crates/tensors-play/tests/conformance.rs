//! Every demo, run through the site's engine, prints exactly the output
//! its test recorded (demos/baselines/NN-name.out,
//! libs/<Name>/tests/demo-D.out): the browser runs what the gate checks.

#[test]
fn the_demos_are_embedded() {
    let names = tensors_play::demos();
    assert!(names.contains(&"01-scalar-to-tensor"), "{names:?}");
    assert!(names.contains(&"Conv/edge-detect"), "{names:?}");
    assert_eq!(names.iter().filter(|n| !n.contains('/')).count(), 12, "the twelve numbered demos");
}

#[test]
fn the_libraries_are_embedded() {
    for f in ["Tensor.xtl", "Contract.xtl", "Contract.xtlm", "Quantize.xtl", "Check.xtl", "Format.xtl", "Lists.xtl"] {
        assert!(tensors_play::library(f).is_some(), "{f}");
    }
}

#[test]
fn every_demo_prints_its_recorded_output() {
    let mut differ = Vec::new();
    for name in tensors_play::demos() {
        let (src, recorded) = tensors_play::demo(name).unwrap();
        let got = tensors_play::run(src);
        if !got.err.is_empty() || got.out != recorded {
            differ.push(format!("== {name}\n-- recorded\n{recorded}\n-- engine\n{}{}", got.out, got.err));
        }
    }
    assert!(differ.is_empty(), "{} demo(s) differ:\n{}", differ.len(), differ.join("\n"));
}

#[test]
fn a_library_is_checked_for_its_types() {
    let types = tensors_play::check("\"tn:\" u_se< \"Tensor\"\nx := tn:z_erosF 2 3\nx");
    assert!(types.iter().any(|t| t.contains("Float")), "{types:?}");
}

#[test]
fn an_error_names_the_shapes() {
    let got = tensors_play::run("\"ct:\" u_se< \"Contract\"\n(2 3 r_eshape 1) ct:m_atmul 5 4 r_eshape 1");
    assert!(got.err.contains("contracted lengths 3 and 5 differ"), "{got:?}");
}
