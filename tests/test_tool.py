import json

import httpx
import langchain_voicehue._client as api
import pytest

VOICE = "vh-s3-en-sarah"
TEST_KEY = "offline-fixture"
AUDIO = b"ID3\x04mock-data"


def mock_api(monkeypatch, case="ok"):
    calls = []

    def handle(request):
        path = request.url.path
        assert request.url.host == "voicehue.com" and request.url.scheme == "https"
        calls.append(path)
        if path == "/v1/voices":
            assert request.method == "GET" and "authorization" not in request.headers
            row = {"id": VOICE, "tier": "premium" if case == "premium" else "standard"}
            return httpx.Response(
                200, json={"data": [row, row] if case == "duplicate" else [row]}
            )
        assert request.headers["authorization"] == "Bearer " + TEST_KEY
        if path == "/v1/usage":
            assert request.method == "GET"
            if case == "bad_key":
                return httpx.Response(401, text=TEST_KEY)
            standard = {
                k: {"remaining": 0 if case == k else 5000} for k in ("daily", "monthly")
            }
            return httpx.Response(
                200,
                json={
                    "object": "usage",
                    "standard": None if case == "unknown" else standard,
                },
            )
        assert path == "/v1/audio/speech" and request.method == "POST"
        assert json.loads(request.content) == {
            "input": "Hello.",
            "voice": VOICE,
            "model": "voicehue-tts",
            "response_format": "mp3",
        }
        if case == "offline":
            raise httpx.ReadTimeout(TEST_KEY)
        if isinstance(case, int):
            return httpx.Response(
                case, text=TEST_KEY, headers={"location": "https://example.invalid"}
            )
        return httpx.Response(
            200,
            content=b"bad" if case == "truncated" else AUDIO,
            headers={"content-type": "text/html" if case == "html" else "audio/mpeg"},
        )

    monkeypatch.setattr(
        api, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handle))
    )
    return calls


@pytest.mark.parametrize(
    "case", ["premium", "duplicate", "bad_key", "daily", "monthly", "unknown"]
)
def test_fail_closed(monkeypatch, case):
    calls = mock_api(monkeypatch, case)
    with pytest.raises(api.SpeechError) as exc:
        api.speech(TEST_KEY, "Hello.")
    assert TEST_KEY not in str(exc.value)
    assert "/v1/audio/speech" not in calls


@pytest.mark.parametrize(
    "case", [302, 401, 403, 402, 429, 500, "offline", "html", "truncated"]
)
def test_single_attempt(monkeypatch, case):
    calls = mock_api(monkeypatch, case)
    with pytest.raises(api.SpeechError) as exc:
        api.speech(TEST_KEY, "Hello.")
    assert TEST_KEY not in str(exc.value)
    assert calls.count("/v1/audio/speech") == 1


@pytest.mark.parametrize("text", ["", "  ", "a" * 5001])
def test_input(monkeypatch, text):
    calls = mock_api(monkeypatch)
    with pytest.raises(api.Invalid):
        api.speech(TEST_KEY, text)
    assert not calls


def test_no_synthesis_on_validation(monkeypatch):
    calls = mock_api(monkeypatch)
    api.validate_key(TEST_KEY)
    assert calls == ["/v1/usage"]


def test_tool(monkeypatch):
    from langchain_voicehue import VoiceHueTTS

    tool = VoiceHueTTS(api_key=TEST_KEY)
    assert list(tool.args) == ["text"]
    assert TEST_KEY not in repr(tool) + str(tool.model_dump())
    calls = mock_api(monkeypatch)
    output = tool.invoke(
        {"type": "tool_call", "name": tool.name, "id": "s1", "args": {"text": "Hello."}}
    )
    assert output.artifact == AUDIO
    assert output.content == "MP3 audio is ready."
    assert calls.count("/v1/audio/speech") == 1


def test_async(monkeypatch):
    import asyncio

    from langchain_voicehue import VoiceHueTTS

    monkeypatch.setenv("VOICEHUE_API_KEY", TEST_KEY)
    tool = VoiceHueTTS()
    mock_api(monkeypatch)
    output = asyncio.run(
        tool.ainvoke(
            {
                "type": "tool_call",
                "name": tool.name,
                "id": "s2",
                "args": {"text": "Hello."},
            }
        )
    )
    assert output.artifact == AUDIO


def test_agent_cannot_override_voice(monkeypatch):
    from langchain_voicehue import VoiceHueTTS
    from pydantic import ValidationError

    calls = mock_api(monkeypatch)
    with pytest.raises(ValidationError):
        VoiceHueTTS(api_key=TEST_KEY).invoke(
            {"text": "Hello.", "voice": "vh-s3-en-adrian"}
        )
    assert not calls
