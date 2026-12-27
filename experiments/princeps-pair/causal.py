"""A tiny CPU causal model that shows when a completed-span feature may be seen.

The feature at position `t` comes from the latest span whose last ID is at or before `t`. It is not
a trained model: its weights are seeded, and it only serves to compare logits bit for bit.
"""

import copy

import numpy as np

import pairs

CONTROL_IDS = 16  # reserved framing IDs cover no text and never count toward a span


class SpanState:
    """One sequence's committed text IDs. Drafts work on a fork; edits truncate."""

    def __init__(self, ids=()):
        self.ids = []
        self.commit(ids)

    def commit(self, ids):
        self.ids += [int(i) for i in ids if i >= CONTROL_IDS]

    def truncate(self, count):
        del self.ids[count:]

    def reset(self):
        self.ids.clear()

    def fork(self):
        return copy.deepcopy(self)

    def save(self):
        return list(self.ids)

    def spans(self):
        return [self.ids[i : i + pairs.SPAN]
                for i in range(0, len(self.ids) - pairs.SPAN + 1, pairs.SPAN)]


class CommittedText:
    """A text stream whose IDs reach the span state only when its buffered bytes are sealed."""

    def __init__(self, stream):
        """`stream` buffers bytes (`feed`) and encodes them at a real boundary (`finish`)."""
        self.stream, self.state = stream, SpanState()

    def feed(self, chunk):
        self.stream.feed(chunk)

    def commit(self):
        self.state.commit(self.stream.finish())


class Model:
    def __init__(self, table, vocab_size, seed):
        rng = np.random.default_rng(seed)
        self.table = table
        self.embedding = rng.normal(size=(vocab_size, table.dim))
        self.output = rng.normal(size=(table.dim, vocab_size))

    def span_feature(self, ids):
        residual = self.embedding[ids] - pairs.early_projector() @ self.embedding[ids]
        return self.table.lookup(self.table.labels(residual))

    def features(self, state, feature=None):
        """One row per committed ID; zero until the first span closes."""
        feature = feature or self.span_feature
        out = np.zeros((len(state.ids), self.table.dim))
        for index, span in enumerate(state.spans()):
            values = feature(span)
            closed = (index + 1) * pairs.SPAN - 1
            stop = min(closed + pairs.SPAN, len(state.ids))
            out[closed:stop] = values[: stop - closed]
        return out

    def logits(self, states):
        """Per batch member, one row of next-ID logits per committed ID."""
        features = [self.features(state) for state in states]
        out = [np.zeros((len(state.ids), self.output.shape[1])) for state in states]
        for t in range(max((len(s.ids) for s in states), default=0)):
            live = [b for b, state in enumerate(states) if t < len(state.ids)]
            rows = np.stack([self.embedding[states[b].ids[t]] + features[b][t] for b in live])
            for b, row in zip(live, rows @ self.output):
                out[b][t] = row
        return out
