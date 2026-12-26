import pytest

from summarization_model.hosted import Hosted


def hosted(monkeypatch, content, finish="stop", limit=1.0):
    monkeypatch.setattr("summarization_model.hosted.get_token", lambda: "test-value")
    model = Hosted("some/model", price_in=1.0, price_out=2.0, limit=limit)
    model.sent = []
    reply = {
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 500_000},
    }
    monkeypatch.setattr(model, "_post", lambda body: model.sent.append(body) or reply)
    return model


def test_adds_up_the_cost_and_stops_at_the_limit(monkeypatch):
    model = hosted(monkeypatch, "A summary")
    assert model("prompt") == "A summary"
    assert model.spent == 2.0
    with pytest.raises(RuntimeError, match="spending limit"):
        model("prompt")
    assert len(model.sent) == 1


@pytest.mark.parametrize("content, finish", [("", "length"), (None, "stop"), ("Half a summ", "length")])
def test_an_empty_or_cut_off_reply_is_an_error(monkeypatch, content, finish):
    with pytest.raises(RuntimeError, match="empty or cut off"):
        hosted(monkeypatch, content, finish)("prompt")
