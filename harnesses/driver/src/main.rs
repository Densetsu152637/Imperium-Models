//! Runs one scenario and prints what it returned and its model calls' first system lines.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let func = args.get(1).map_or("clean_plan", String::as_str);
    let replies: Vec<&str> = args[2.min(args.len())..].iter().map(String::as_str).collect();
    let ran = harness_driver::run(func, &replies);
    match &ran.outcome {
        Ok(v) => println!("RETURNED {v}"),
        Err(e) => println!("RAISED {e}"),
    }
    for (i, s) in ran.systems.iter().enumerate() {
        println!("CALL {i}: {}", s.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim());
    }
}
