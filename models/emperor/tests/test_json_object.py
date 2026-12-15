"""Characterisation of the balanced-object scan both parsers use: the judge's and Consul's
answers are read for their first JSON object, whatever surrounds it."""

import pytest

from emperor.data.judge import JudgeParseError, _extract_object

CASES = [
    ('{"a": 1}', '{"a": 1}'),
    ('prose {"a": {"b": "}"}} trailing {"c": 2}', '{"a": {"b": "}"}}'),
    ('```json\n{"a": "x\\"}"}\n```', '{"a": "x\\"}"}'),
    ('text ```{"k": [1, {"z": 2}]}``` more', '{"k": [1, {"z": 2}]}'),
    ('{"a": "\\\\"} {"b": 1}', '{"a": "\\\\"}'),
]


@pytest.mark.parametrize(("text", "expected"), CASES)
def test_the_first_balanced_object_is_found(text, expected):
    assert _extract_object(text) == expected


def test_missing_and_unterminated_objects_are_errors():
    with pytest.raises(JudgeParseError, match="no JSON object"):
        _extract_object("nothing here")
    with pytest.raises(JudgeParseError, match="unterminated"):
        _extract_object('{"a": {"b": 1}')
    with pytest.raises(JudgeParseError, match="unterminated"):
        _extract_object('{"a": "open string}')
