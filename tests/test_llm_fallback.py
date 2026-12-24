from types import SimpleNamespace

from ledgercat.llm_fallback import ClaudeFallback, from_env


class MockMessages:
    def __init__(self, text=None, stop_reason="end_turn", exc=None):
        self.text, self.stop_reason, self.exc = text, stop_reason, exc
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if self.exc:
            raise self.exc
        return SimpleNamespace(stop_reason=self.stop_reason,
                               content=[SimpleNamespace(type="text", text=self.text)])


def mock_client(**kw):
    msgs = MockMessages(**kw)
    return SimpleNamespace(messages=msgs, beta=SimpleNamespace(messages=msgs)), msgs


def test_valid_answer_parsed_and_request_shape():
    client, msgs = mock_client(text='{"category": "Travel", "confidence": 0.91}')
    fb = ClaudeFallback(client)
    assert fb.categorize("CARD PURCHASE ASHGROVE AIR SHUTTLE", -320.0) == ("Travel", 0.91)
    req = msgs.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in req["betas"]
    prompt = req["messages"][0]["content"]
    assert "ASHGROVE AIR SHUTTLE" in prompt and "money out" in prompt
    assert "ACCT-" not in prompt


def test_plain_messages_endpoint_when_server_fallbacks_disabled():
    client, msgs = mock_client(text='{"category": "Travel", "confidence": 0.5}')
    ClaudeFallback(client, use_server_fallbacks=False).categorize("X", -1)
    assert "betas" not in msgs.requests[0]


def test_unknown_category_or_bad_json_rejected():
    for text in ['{"category": "Crypto", "confidence": 0.99}', "I think Travel", '{"category": }', ""]:
        client, _ = mock_client(text=text)
        assert ClaudeFallback(client).categorize("X", -1) is None


def test_confidence_clamped_and_wrapped_json_extracted():
    client, _ = mock_client(text='Sure: {"category": "Utilities", "confidence": 7}')
    assert ClaudeFallback(client).categorize("X", -1) == ("Utilities", 1.0)


def test_refusal_and_exceptions_return_none():
    client, _ = mock_client(text='{"category": "Travel", "confidence": 0.9}', stop_reason="refusal")
    assert ClaudeFallback(client).categorize("X", -1) is None
    client, _ = mock_client(exc=RuntimeError("network down"))
    assert ClaudeFallback(client).categorize("X", -1) is None


def test_from_env_disabled_without_key():
    assert from_env({}) is None
    assert from_env({"ANTHROPIC_API_KEY": ""}) is None


def test_from_env_with_key_but_no_sdk(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "anthropic":
            raise ImportError
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert from_env({"ANTHROPIC_API_KEY": "test-not-a-real-key"}) is None
