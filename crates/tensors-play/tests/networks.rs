//! The networks pages (the research's Demos 5, 6 and 7, and the memory
//! calculator): a network's tensors layer by layer, the transformer
//! microscope, LoRA's parameter counts and the memory a tensor needs,
//! each written as a program from its controls and run, the numbers the
//! page shows read back from the run.

use tensors_play::{attention, lora, memory, network};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9 * b.abs().max(1.0)
}

#[test]
fn the_research_network_flows_from_32_784_to_a_loss() {
    let s = network::State::default();
    let p = network::program(&s);
    assert!(p.starts_with("# A neural network as a succession of tensor shapes: its controls wrote this program.\n\"nn:\" u_se< \"Neural\"\n"), "{p}");
    assert!(p.contains("x := 32 784 r_eshape ((f_loat r_oll! 25088 r_eshape 2001) - 1001.0) / 1000.0\n"), "{p}");
    assert!(p.contains("h1 := nn:r_elu nn:d_ense (x, w1, b1)\n"), "{p}");
    assert!(p.contains("z := nn:d_ense (h1, w2, b2)\n"), "{p}");
    assert!(p.contains("loss := z nn:c_rossEntropy y\n"), "{p}");
    let shown = network::play(&s);
    assert_eq!(shown.err, "");
    let shapes: Vec<(&str, Vec<u64>)> = shown.shapes.iter().map(|(n, z)| (n.as_str(), z.clone())).collect();
    assert_eq!(shapes, [("x", vec![32, 784]), ("h1", vec![32, 128]), ("z", vec![32, 10]), ("loss", vec![])]);
    assert_eq!(shown.params, [784 * 128 + 128, 128 * 10 + 10]);
    assert_eq!(shown.total, 101_770);
    // An untrained network's loss is near log 10.
    let loss = shown.loss.unwrap();
    assert!((1.5..3.5).contains(&loss), "{loss}");
    assert_eq!(shown.predictions.len(), 32);
    assert!(shown.predictions.iter().all(|c| (1..=10).contains(c)));
}

#[test]
fn layers_come_and_go() {
    let s = network::State { batch: 4, input: 6, hidden: vec![], classes: 3 };
    let shown = network::play(&s);
    assert_eq!(shown.err, "");
    assert_eq!(shown.shapes.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["x", "z", "loss"]);
    assert_eq!(shown.params, [6 * 3 + 3]);
    let s = network::State { batch: 4, input: 6, hidden: vec![5, 4, 2], classes: 3 };
    let shown = network::play(&s);
    assert_eq!(shown.err, "");
    let shapes: Vec<Vec<u64>> = shown.shapes.iter().map(|(_, z)| z.clone()).collect();
    assert_eq!(shapes, [vec![4, 6], vec![4, 5], vec![4, 4], vec![4, 2], vec![4, 3], vec![]]);
    assert_eq!(shown.params, [35, 24, 10, 9]);
    assert_eq!(shown.total, 78);
    assert!(network::program(&s).contains("nn:p_arameters (e_nclose (w1, b1)) c_at (e_nclose (w2, b2)) c_at (e_nclose (w3, b3)) c_at e_nclose (w4, b4)\n"));
}

#[test]
fn a_network_stays_small_enough_to_run_here() {
    let s = network::State { batch: 64, input: 5000, hidden: vec![900, 512, 512, 512, 7], classes: 50 }.normalized();
    assert_eq!((s.input, s.hidden.clone(), s.classes), (1024, vec![512, 512, 512], 20));
    // 1024 512 + 512 512 + 512 512 + 512 20 multiply-adds per example.
    assert_eq!(s.work(), s.batch as u64 * 1_058_816);
    assert_eq!(s.batch, 3);
    assert!(s.work() <= network::MAX_WORK);
    assert_eq!(network::widths_of("128, 64"), Some(vec![128, 64]));
    assert_eq!(network::widths_of("[ ]"), Some(vec![]));
    assert_eq!(network::widths_of("12 x"), None);
}

#[test]
fn a_network_rides_in_the_hash() {
    let s = network::State { batch: 8, input: 20, hidden: vec![16, 8], classes: 4 };
    assert_eq!(s.hash(), "#network&b=8&in=20&h=16.8&c=4");
    assert_eq!(network::parse(&s.hash()), s);
    let none = network::State { hidden: vec![], ..s.clone() };
    assert_eq!(none.hash(), "#network&b=8&in=20&h=&c=4");
    assert_eq!(network::parse(&none.hash()), none);
    assert_eq!(network::parse("#network"), network::State::default());
    assert!(network::is_route("#network&b=1") && !network::is_route("#networks"));
}

#[test]
fn the_microscope_shows_each_tensor_of_attention() {
    let s = attention::State::default();
    let p = attention::program(&s);
    assert!(p.contains("kt := 1 2 4 3 tn:p_ermute k\n"), "{p}");
    assert!(p.contains("s := (q ct:b_atchMatmul kt) / s_qrt 3.0\n"), "{p}");
    assert!(p.contains("a := nn:s_oftmax s\n") && p.contains("o := a ct:b_atchMatmul v\n"), "{p}");
    let shown = attention::play(&s);
    assert_eq!(shown.err, "");
    let shapes: Vec<(&str, Vec<u64>)> = shown.shapes.iter().map(|(n, z)| (n.as_str(), z.clone())).collect();
    assert_eq!(
        shapes,
        [
            ("q", vec![2, 2, 4, 3]),
            ("k", vec![2, 2, 4, 3]),
            ("v", vec![2, 2, 4, 3]),
            ("kt", vec![2, 2, 3, 4]),
            ("s", vec![2, 2, 4, 4]),
            ("a", vec![2, 2, 4, 4]),
            ("o", vec![2, 2, 4, 3])
        ]
    );
    assert!(shown.all_rows_sum_to_1);
    // The chosen head's scores are its queries times its keys, over sqrt 3.
    let (t, d) = (4, 3);
    for i in 0..t {
        for j in 0..t {
            let dot: f64 = (0..d).map(|x| shown.q[i * d + x] * shown.k[j * d + x]).sum();
            assert!(close(shown.scores[i * t + j], dot / 3f64.sqrt()), "{i} {j}");
        }
        let row = &shown.weights[i * t..(i + 1) * t];
        assert!(close(row.iter().sum(), 1.0));
        // Softmax keeps the order of the scores.
        let top = |r: &[f64]| (0..t).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap();
        assert_eq!(top(row), top(&shown.scores[i * t..(i + 1) * t]));
        let out: Vec<f64> = (0..d).map(|x| (0..t).map(|j| row[j] * shown.v[j * d + x]).sum()).collect();
        for x in 0..d {
            assert!(close(shown.out_rows[i * d + x], out[x]));
        }
    }
}

#[test]
fn the_microscope_picks_any_head() {
    let s = attention::State { batch: 3, heads: 4, seq: 5, dim: 2, at: (3, 4) };
    let shown = attention::play(&s);
    assert_eq!(shown.err, "");
    assert_eq!(shown.shapes[4].1, [3, 4, 5, 5]);
    assert_eq!((shown.scores.len(), shown.q.len()), (25, 10));
    assert!(attention::program(&s).contains("s := (q ct:b_atchMatmul kt) / s_qrt 2.0\n"));
    let big = attention::State { batch: 9, heads: 9, seq: 99, dim: 0, at: (7, 7) }.normalized();
    assert_eq!(big, attention::State { batch: 4, heads: 4, seq: 8, dim: 1, at: (4, 4) });
    assert_eq!(s.hash(), "#attention&b=3&h=4&t=5&d=2&at=3.4");
    assert_eq!(attention::parse(&s.hash()), s);
    assert_eq!(attention::parse("#attention"), attention::State::default());
}

#[test]
fn lora_counts_the_research_matrix() {
    let s = lora::State::default();
    assert_eq!(
        lora::program(&s),
        "\
# LoRA: its controls wrote this program.
\"qz:\" u_se< \"Quantize\"
\"ly:\" u_se< \"Layout\"
### A frozen weight matrix W, d_out by d_in: its parameters
s := 4096 4096
'* r_/ s
### The update B A at rank 16, B [4096,16] and A [16,4096], trained: r (d_in + d_out) parameters
16 qz:l_oraParameters s
### Their share of the full matrix's
16 qz:l_oraRatio s
### Bytes at 16 bits a parameter: the full matrix, then B and A
16 ly:b_ytes s
16 ly:b_ytes 16 qz:l_oraParameters s
"
    );
    let shown = lora::play(&s);
    assert_eq!(shown.err, "");
    assert_eq!((shown.full, shown.trained, shown.full_bytes, shown.trained_bytes), (16_777_216, 131_072, 33_554_432, 262_144));
    assert!(close(shown.ratio, 0.0078125));
    let ranks: Vec<u64> = shown.ranks.iter().map(|(r, _)| *r).collect();
    assert_eq!(ranks, [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]);
    assert!(shown.ranks.iter().all(|(r, p)| *p == r * 8192));
}

#[test]
fn lora_takes_any_matrix() {
    let s = lora::State { d_out: 512, d_in: 64, rank: 100, bits: 4 }.normalized();
    assert_eq!(s.rank, 64);
    let shown = lora::play(&s);
    assert_eq!(shown.err, "");
    assert_eq!((shown.full, shown.trained), (32_768, 64 * 576));
    assert!(close(shown.ratio, 1.125));
    assert_eq!((shown.full_bytes, shown.trained_bytes), (16_384, 18_432));
    assert_eq!(*shown.ranks.last().unwrap(), (64, 36_864));
    let s = lora::State { d_out: 300, d_in: 200, rank: 3, bits: 8 };
    assert_eq!(s.hash(), "#lora&size=300.200&r=3&bits=8");
    assert_eq!(lora::parse(&s.hash()), s);
    assert_eq!(lora::parse("#lora&bits=5"), lora::State::default());
}

#[test]
fn memory_for_the_research_attention_tensor() {
    let s = memory::State::default();
    assert_eq!(
        memory::program(&s),
        "\
# The memory calculator: its controls wrote this program.
\"ly:\" u_se< \"Layout\"
### A tensor of shape 4 32 2048 128: its elements
s := 4 32 2048 128
'* r_/ s
### Its bytes at 16 bits an element (the data alone)
b := 16 ly:b_ytes s
b
### In MiB, then GiB
(f_loat b) / 1048576.0
(f_loat b) / 1073741824.0
### Its share of a 24 GiB device
(f_loat b) / 24.0 * 1073741824.0
### Its bytes at 32, 16, 8 and 4 bits an element
'{ k -> k ly:b_ytes s } e_ach 32 16 8 4
"
    );
    let shown = memory::play(&s);
    assert_eq!(shown.err, "");
    assert_eq!((shown.elements, shown.bytes), (33_554_432, 67_108_864));
    assert_eq!(shown.each, [134_217_728, 67_108_864, 33_554_432, 16_777_216]);
    assert!(close(shown.share, 67_108_864.0 / (24.0 * 1_073_741_824.0)));
}

#[test]
fn memory_rounds_up_to_a_byte_and_reads_any_shape() {
    let s = memory::State { shape: vec![3], bits: 4, gib: 8 };
    let shown = memory::play(&s);
    assert_eq!((shown.elements, shown.bytes), (3, 2));
    assert_eq!(memory::shape_of("7000000000"), Some(vec![7_000_000_000]));
    assert_eq!(memory::shape_of("[2, 32, 1, 32, 4096, 128]"), Some(vec![2, 32, 1, 32, 4096, 128]));
    assert_eq!(memory::shape_of(""), None);
    assert_eq!(memory::shape_of("0 3"), None);
    assert_eq!(memory::shape_of("1000000 1000000 1000000"), None);
    assert_eq!(memory::shape_of("1 2 3 4 5 6 7"), None);
    let big = memory::play(&memory::State { shape: vec![7_000_000_000], bits: 32, gib: 80 });
    assert_eq!(big.bytes, 28_000_000_000);
    assert!(close(big.share, 28e9 / (80.0 * 1_073_741_824.0)));
    let s = memory::State { shape: vec![32, 3, 224, 224], bits: 8, gib: 12 };
    assert_eq!(s.hash(), "#memory&shape=32.3.224.224&bits=8&gib=12");
    assert_eq!(memory::parse(&s.hash()), s);
    assert_eq!(memory::parse("#memory&gib=7"), memory::State::default());
}

#[test]
fn numbers_read_as_people_read_them() {
    use tensors_play::{grouped, in_units, percent};
    assert_eq!((grouped(0), grouped(999), grouped(1000), grouped(16_777_216)), ("0".into(), "999".into(), "1,000".into(), "16,777,216".into()));
    assert_eq!(in_units(512), "512 bytes");
    assert_eq!(in_units(262_144), "256.00 KiB");
    assert_eq!(in_units(67_108_864), "64.00 MiB");
    assert_eq!(in_units(28_000_000_000), "26.08 GiB");
    assert_eq!(in_units(2 * 1_099_511_627_776), "2.00 TiB");
    assert_eq!((percent(0.0078125), percent(1.125), percent(0.00001), percent(0.0)), ("0.78%".into(), "112.50%".into(), "under 0.01%".into(), "0.00%".into()));
}
