//! The site's pure parts: routes as the static site names its pages,
//! titles from the demos' header comments, the decorated program.

#[test]
fn routes_are_the_static_pages_names() {
    assert_eq!(tensors_play::route("07-tensor-contraction"), "demo-07-tensor-contraction");
    assert_eq!(tensors_play::route("Conv/edge-detect"), "lib-Conv-edge-detect");
    for name in tensors_play::demos() {
        assert_eq!(tensors_play::from_route(&tensors_play::route(name)), Some(name));
        assert_eq!(tensors_play::from_route(&format!("#{}", tensors_play::route(name))), Some(name));
    }
    assert_eq!(tensors_play::from_route("demo-99-nothing"), None);
}

#[test]
fn a_numbered_demo_has_a_title_and_a_description() {
    let (src, _) = tensors_play::demo("07-tensor-contraction").unwrap();
    let (title, desc) = tensors_play::header(src);
    assert_eq!(title, "07. Contraction");
    assert!(desc.starts_with("The dot product, the outer product"), "{desc}");
    assert!(!desc.contains("Run with"), "{desc}");
    assert_eq!(tensors_play::title("07-tensor-contraction"), "07. Contraction");
    assert_eq!(tensors_play::title("Conv/edge-detect"), "Conv: edge detect");
}

#[test]
fn every_demo_has_a_description() {
    for name in tensors_play::demos() {
        let (src, _) = tensors_play::demo(name).unwrap();
        assert!(!tensors_play::header(src).1.is_empty(), "{name}");
    }
}

#[test]
fn the_program_is_decorated() {
    let html = tensors_play::decorated_html("\"tn:\" u_se< \"Tensor\"\ntn:s_ize 2 3 r_eshape 0");
    assert!(html.contains("c-libfunc"), "{html}");
    assert!(html.contains("c-builtin"), "{html}");
    assert!(html.contains("&quot;"), "escaped: {html}");
}

#[test]
fn run_in_the_query_runs_on_opening() {
    assert!(tensors_play::runs_on_open("?run"));
    assert!(tensors_play::runs_on_open("?x=1&run"));
    assert!(!tensors_play::runs_on_open(""));
    assert!(!tensors_play::runs_on_open("?running"));
}
