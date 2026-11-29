//! Emperor's plan gate, run on Ratio's scripted host. Its loop needs conversation `model.chat`,
//! which arrives with RatioHost (stage 13); the gate's decisions are pure and run now.

use harness_driver::run;

#[test]
fn the_plan_gate_decides_as_designed() {
    let names = [
        "a status tick is not a plan change",
        "a new goal is a plan change",
        "a changed check is a plan change",
        "an update dropping the goal and checks is a change (replace semantics)",
        "undecodable update_plan arguments count as a change",
        "a reply with no update_plan changes nothing",
        "the last update_plan of a reply decides",
        "a write is held while the plan changes",
        "a read runs while the plan changes",
        "update_plan itself runs",
        "a brief over the limit is refused",
        "the first review round holds",
        "after the last round nothing is held",
    ];
    let ran = run("gate_cases", &[]);
    let text = ran.outcome.unwrap_or_else(|e| panic!("raised: {e}"));
    let got: Vec<bool> = serde_json::from_str(&text).expect("a list of booleans");
    assert_eq!(got.len(), names.len());
    let wrong: Vec<&str> = names.iter().zip(&got).filter(|(_, ok)| !**ok).map(|(n, _)| *n).collect();
    assert!(wrong.is_empty(), "wrong: {wrong:?}");
    assert!(ran.systems.is_empty(), "the gate's decisions make no model call");
}
