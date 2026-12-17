import httpx, pytest

from app.config import get_settings
from app.rag import llm


@pytest.fixture(autouse=True)
def cfg(monkeypatch):
    s = get_settings()
    for k, v in dict(llm_provider="gemini", llm_api_key="k", llm_max_retries=2).items():
        monkeypatch.setattr(s, k, v)
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)
    llm._cache.clear()


def fake(monkeypatch, *codes):
    calls = []
    def post(url, **kw):
        calls.append(1)
        code = codes[min(len(calls), len(codes)) - 1]
        return httpx.Response(code, json={"candidates": [{"content": {"parts": [{"text": "جواب"}]}}]})
    monkeypatch.setattr(llm.httpx, "post", post)
    return calls


def ask():
    return llm._call_llm([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}])


def test_retry_then_success_and_cache(monkeypatch):
    calls = fake(monkeypatch, 429, 200)
    assert ask() == ask() == "جواب" and len(calls) == 2


@pytest.mark.parametrize("code,status,n", [(429, 429, 3), (503, 503, 3), (401, 502, 1)])
def test_failures_are_bounded(monkeypatch, code, status, n):
    calls = fake(monkeypatch, code)
    with pytest.raises(llm.LLMError) as e:
        ask()
    assert e.value.status == status and len(calls) == n
