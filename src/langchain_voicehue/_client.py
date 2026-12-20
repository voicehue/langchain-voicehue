"""Fixed-origin, Standard-only speech client. No retries or background requests."""

import httpx

_ROOT = "https://voicehue.com/v1"
DEFAULT = "vh-s3-en-sarah"
MODEL = "voicehue-tts"


class SpeechError(Exception):
    """Public errors never include response bodies, input, URLs or credentials."""


class Authorization(SpeechError):
    pass


class Limit(SpeechError):
    pass


class Invalid(SpeechError):
    pass


class Network(SpeechError):
    pass


def _request(client, method, path, key=None, payload=None):
    headers = {"Authorization": "Bearer " + key} if key else {}
    try:
        response = client.request(method, _ROOT + path, headers=headers, json=payload)
    except (httpx.HTTPError, ValueError, UnicodeError):
        raise Network("Connection failed. Check usage before trying again.") from None
    code = response.status_code
    if code in (401, 403):
        raise Authorization("Check your VoiceHue API key and access.")
    if code in (402, 429):
        raise Limit("Check VoiceHue quota and rate limits before retrying.")
    if code in (400, 404, 413, 422):
        raise Invalid("Check the voice and length of your text.")
    if code != 200:
        raise Network(f"VoiceHue returned HTTP {code}. Check usage before retrying.")
    return response


def _json(response):
    try:
        obj = response.json()
    except ValueError:
        obj = None
    if not isinstance(obj, dict):
        raise Network("Invalid VoiceHue metadata.")
    return obj


def _key(key):
    if (
        not isinstance(key, str)
        or not key
        or not key.isascii()
        or not key.isprintable()
        or any(c.isspace() for c in key)
    ):
        raise Authorization(
            "Set a dedicated VoiceHue API key without the Bearer prefix."
        )
    return key


def _client():
    return httpx.Client(
        timeout=httpx.Timeout(60, connect=10), trust_env=False, follow_redirects=False
    )


def _allowance(client, key):
    data = _json(_request(client, "GET", "/usage", _key(key)))
    if data.get("object") != "usage":
        raise Network("Could not verify the VoiceHue API account.")
    return data.get("standard")


def validate_key(key):
    with _client() as client:
        _allowance(client, key)


def speech(key, text, voice=DEFAULT):
    if not isinstance(text, str) or not text.strip() or len(text) > 5000:
        raise Invalid("Provide 1 to 5000 characters of nonblank text.")
    if not isinstance(voice, str) or not voice.startswith("vh-s3-"):
        raise Invalid("Choose a supported Standard voice.")
    _key(key)
    with _client() as client:
        rows = _json(_request(client, "GET", "/voices")).get("data")
        if not isinstance(rows, list):
            raise Network("Voice catalog unavailable.")
        matches = [v for v in rows if isinstance(v, dict) and v.get("id") == voice]
        if len(matches) != 1 or matches[0].get("tier") != "standard":
            raise Invalid("Voice is unavailable or outside the Standard tier.")
        standard = _allowance(client, key)
        try:
            remaining = [
                standard[period]["remaining"] for period in ("daily", "monthly")
            ]
        except (KeyError, TypeError):
            raise Network("Cannot verify Standard allowance.") from None
        if not all(type(n) is int and n >= len(text) for n in remaining):
            raise Limit("Check remaining daily and monthly Standard characters.")
        response = _request(
            client,
            "POST",
            "/audio/speech",
            key,
            {"model": MODEL, "voice": voice, "input": text, "response_format": "mp3"},
        )
        mime = (
            response.headers.get("content-type", "").partition(";")[0].strip().lower()
        )
        audio = response.content
        if (
            mime != "audio/mpeg"
            or len(audio) < 4
            or not (
                audio.startswith(b"ID3") or (audio[0] == 255 and audio[1] & 224 == 224)
            )
        ):
            raise Network("Expected MP3 audio. Check usage before retrying.")
        return audio
