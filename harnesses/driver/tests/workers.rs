//! The worker harnesses' decisions (Aedile, Apparitor, Quaestor), run on Ratio's scripted host.
//! Their loops need conversation `model.chat` and `model.loop`, which arrive with RatioHost
//! (stage 13).

use harness_driver::run;

#[test]
fn the_worker_harnesses_decide_as_designed() {
    let names = [
        "aedile: a brief naming a test command is code work",
        "aedile: a writing brief is general work",
        "aedile: an aedile-code profile chooses code",
        "aedile: the Check: line's command is the test command",
        "aedile: no Check: line, no command",
        "aedile: a report with Done, Verified and Not done is complete",
        "aedile: a report without them is not",
        "apparitor: the Tools: line names the only tools",
        "apparitor: the Output: line declares the format",
        "apparitor: numbered lines are the steps",
        "apparitor: JSON output meets a json contract",
        "apparitor: prose does not meet a json contract",
        "apparitor: a named tool is allowed",
        "apparitor: an unnamed tool is refused",
        "apparitor: a brief with no Tools: line allows none",
        "quaestor: a right step holds",
        "quaestor: a wrong step does not",
        "quaestor: only the wrong steps are reported",
        "quaestor: a final answer with separators is read",
        "quaestor: a bold final answer is read",
        "quaestor: no final answer reads as none",
        "quaestor: 10/3 = 3.3 holds at its stated precision",
        "quaestor: 2,000,000 + 1,000 = 2,000,000 does not hold",
        "quaestor: 100/3 = 33.33 holds",
        "quaestor: the final answer is the last step's result",
        "quaestor: a final answer that no step computes is not ok",
        "quaestor: with no steps the answer is not computed",
        "apparitor: JSON followed by prose fails a json contract",
        "apparitor: two JSON values with prose between fail a json contract",
    ];
    let ran = run("worker_cases", &[]);
    let text = ran.outcome.unwrap_or_else(|e| panic!("raised: {e}"));
    let got: Vec<bool> = serde_json::from_str(&text).expect("a list of booleans");
    assert_eq!(got.len(), names.len());
    let wrong: Vec<&str> = names.iter().zip(&got).filter(|(_, ok)| !**ok).map(|(n, _)| *n).collect();
    assert!(wrong.is_empty(), "wrong: {wrong:?}");
}
