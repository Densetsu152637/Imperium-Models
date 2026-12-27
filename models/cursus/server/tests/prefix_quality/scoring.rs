use cursus_server::chat::{OutputParser, Reply};
use cursus_server::engine::Finish;
use cursus_server::vocab::Vocab;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub(super) const MAX_TOKENS: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub(super) enum Outcome {
    Correct,
    Wrong,
    TokenLimit,
    EarlyLength,
    MissingStop,
    UnclosedChannel,
    MissingAnswer,
    EngineError,
}

impl Outcome {
    fn complete(self) -> bool {
        matches!(self, Self::Correct | Self::Wrong)
    }
}

#[derive(Debug, Deserialize, Serialize)]
pub(super) struct Score {
    pub outcome: Outcome,
    // Used only for pair agreement inside the runner. Keep model text out of the report.
    answer_sha256: Option<String>,
}

impl Score {
    pub(super) fn incomplete(outcome: Outcome) -> Self {
        Self { outcome, answer_sha256: None }
    }
}

fn channels_closed(vocab: &Vocab, tokens: &[u32]) -> bool {
    let ids = vocab.ids;
    let mut closing = None;
    for &token in tokens {
        if closing == Some(token) {
            closing = None;
        } else if token == ids.think || token == ids.tool_call {
            if closing.is_some() {
                return false;
            }
            closing = Some(if token == ids.think { ids.think_end } else { ids.tool_call_end });
        } else if token == ids.think_end || token == ids.tool_call_end {
            return false;
        }
    }
    closing.is_none()
}

pub(super) fn score(vocab: &Vocab, tokens: &[u32], finish: Finish, expected: &str) -> Score {
    if finish == Finish::Length {
        let outcome =
            if tokens.len() == MAX_TOKENS { Outcome::TokenLimit } else { Outcome::EarlyLength };
        return Score::incomplete(outcome);
    }
    if !tokens.last().is_some_and(|&id| vocab.ids.is_stop(id)) {
        return Score::incomplete(Outcome::MissingStop);
    }
    if !channels_closed(vocab, tokens) {
        return Score::incomplete(Outcome::UnclosedChannel);
    }

    let mut parser = OutputParser::new(vocab, true);
    let mut reply = Reply::default();
    for &token in tokens {
        for event in parser.push(token) {
            reply.apply(event);
        }
    }
    for event in parser.finish() {
        reply.apply(event);
    }
    if !reply.tool_calls.is_empty() {
        return Score { outcome: Outcome::Wrong, answer_sha256: None };
    }
    let answer = reply.content.trim();
    if answer.is_empty() {
        return Score::incomplete(Outcome::MissingAnswer);
    }
    Score {
        outcome: if answer == expected { Outcome::Correct } else { Outcome::Wrong },
        answer_sha256: Some(format!("{:x}", Sha256::digest(answer))),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Comparison {
    Higher,
    Tied,
    Lower,
    Incomplete,
    ZeroScore,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Summary {
    pub default_correct: usize,
    pub aligned_correct: usize,
    pub gains: usize,
    pub losses: usize,
    pub both_correct: usize,
    pub both_wrong: usize,
    pub answer_agreements: usize,
    pub default_incomplete: usize,
    pub aligned_incomplete: usize,
}

impl Summary {
    pub(super) fn add(&mut self, default: &Score, aligned: &Score) {
        let (default_ok, aligned_ok) =
            (default.outcome == Outcome::Correct, aligned.outcome == Outcome::Correct);
        self.default_correct += usize::from(default_ok);
        self.aligned_correct += usize::from(aligned_ok);
        let default_finished = default.outcome.complete();
        let aligned_finished = aligned.outcome.complete();
        self.default_incomplete += usize::from(!default_finished);
        self.aligned_incomplete += usize::from(!aligned_finished);
        if default_finished && aligned_finished {
            self.both_correct += usize::from(default_ok && aligned_ok);
            self.both_wrong += usize::from(!default_ok && !aligned_ok);
            self.gains += usize::from(!default_ok && aligned_ok);
            self.losses += usize::from(default_ok && !aligned_ok);
            self.answer_agreements += usize::from(
                default.answer_sha256.is_some() && default.answer_sha256 == aligned.answer_sha256,
            );
        }
    }

    pub(super) fn comparison(&self) -> Comparison {
        if self.default_incomplete != 0 || self.aligned_incomplete != 0 {
            return Comparison::Incomplete;
        }
        match (self.default_correct, self.aligned_correct) {
            (0, 0) => Comparison::ZeroScore,
            (default, aligned) if aligned > default => Comparison::Higher,
            (default, aligned) if aligned == default => Comparison::Tied,
            _ => Comparison::Lower,
        }
    }
}

#[cfg(test)]
mod tests {
    use cursus_server::testing::{BYTE_TOKENIZER_SIZE, byte_tokenizer};

    use super::*;

    #[test]
    fn scoring_requires_a_finished_exact_visible_answer() {
        let vocab = Vocab::new(byte_tokenizer(), BYTE_TOKENIZER_SIZE).unwrap();
        let completed = |text| {
            let mut tokens = vocab.encode(text).unwrap();
            tokens.push(vocab.ids.im_end);
            score(&vocab, &tokens, Finish::Stop, "43").outcome
        };
        assert_eq!(completed("<think>17+26 is 43</think>\n43 "), Outcome::Correct);
        assert_eq!(completed("43 because 17+26 is 43"), Outcome::Wrong);
        assert_eq!(completed("43<think>unfinished"), Outcome::UnclosedChannel);
        assert_eq!(completed(""), Outcome::MissingAnswer);
        assert_eq!(
            completed(r#"<tool_call>{"name":"inventory","arguments":{}}</tool_call>"#),
            Outcome::Wrong
        );
        let tokens = vocab.encode("43").unwrap();
        assert_eq!(score(&vocab, &tokens, Finish::Stop, "43").outcome, Outcome::MissingStop);
        assert_eq!(score(&vocab, &tokens, Finish::Length, "43").outcome, Outcome::EarlyLength);
        let at_limit = vec![vocab.ids.pad; MAX_TOKENS];
        assert_eq!(score(&vocab, &at_limit, Finish::Length, "43").outcome, Outcome::TokenLimit);
    }

    #[test]
    fn paired_counts_distinguish_ties_and_failures() {
        let vocab = Vocab::new(byte_tokenizer(), BYTE_TOKENIZER_SIZE).unwrap();
        let finished = |text| {
            let mut tokens = vocab.encode(text).unwrap();
            tokens.push(vocab.ids.im_end);
            score(&vocab, &tokens, Finish::Stop, "43")
        };
        let right = finished("43");
        let wrong = finished("42");
        let also_wrong = finished("41");
        let mut summary = Summary::default();
        summary.add(&wrong, &wrong);
        assert_eq!(summary.comparison(), Comparison::ZeroScore);
        summary.add(&right, &wrong);
        assert_eq!(summary.comparison(), Comparison::Lower);
        summary.add(&also_wrong, &right);
        summary.add(&right, &right);
        summary.add(&wrong, &also_wrong);
        assert_eq!(summary.comparison(), Comparison::Tied);
        assert_eq!(
            summary,
            Summary {
                default_correct: 2,
                aligned_correct: 2,
                gains: 1,
                losses: 1,
                both_correct: 1,
                both_wrong: 2,
                answer_agreements: 2,
                default_incomplete: 0,
                aligned_incomplete: 0,
            }
        );
        summary.add(&wrong, &right);
        assert_eq!(summary.comparison(), Comparison::Higher);
        summary.add(&right, &Score::incomplete(Outcome::EngineError));
        assert_eq!(summary.comparison(), Comparison::Incomplete);
        assert_eq!(summary.losses, 1);
        assert_eq!(summary.aligned_incomplete, 1);
    }
}
