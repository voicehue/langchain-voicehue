# VoiceHue for LangChain

A LangChain tool that turns approved text into an MP3. The application selects the voice and provides the key. The model can only supply text. Use a ToolCall to receive the audio in the artifact field while the model gets a short status message.

## Installation

Use Python 3.10 or later. From a checkout run `python -m pip install .`. For a published release use `python -m pip install langchain-voicehue`.

Create a dedicated key through [VoiceHue developer settings](https://voicehue.com/developers?utm_source=github&utm_medium=referral&utm_campaign=voicehue_langchain_tool) and set VOICEHUE_API_KEY in your server's secret manager. Keep keys out of prompts and source code. API usage has its own allowance.

## Play one completed answer

This example sends one sentence to VoiceHue and uses Standard API allowance. Run it only after checking your quota. The caller chooses the output path.

```python
from pathlib import Path
from langchain_voicehue import VoiceHueTTS

tool = VoiceHueTTS(voice="vh-s3-en-sarah")
result = tool.invoke(
    {
        "type": "tool_call",
        "name": tool.name,
        "id": "turn-1",
        "args": {"text": "Our next stop is Central Park."},
    }
)
print(result.content)
Path("answer.mp3").write_bytes(result.artifact)
```

Use `await tool.ainvoke(call)` for the async entry point. For a direct server-side call use `tool.synthesize(text)` to get bytes. Passing a plain string or dict to `invoke` returns only a status message and still generates audio. Choose one method per turn.

## Avoid duplicate clips

Wait for a complete, approved response. Skip tool calls and partial chunks. Deduplicate replays by turn ID in your application. If the request times out, inspect usage before retrying. [Practice with a mock transport](https://github.com/voicehue/voicehue/tree/main/examples/tts-migration-langchain/one-call) without consuming quota.

The client checks the public catalog for a Standard voice with a vh-s3- ID, then reads remaining daily and monthly Standard characters. It sends at most one speech POST per invocation, refuses redirects and never retries automatically. Each input must be nonblank and at most 5,000 characters. Quota can change between requests. Network, authentication and quota failures raise ToolException.

## Privacy

Text, voice ID, model and output format go to VoiceHue over HTTPS. Usage and synthesis use Bearer authentication. The public catalog request carries no key. The integration does not persist audio. Review your own tracing, callbacks and chat history settings before using sensitive inputs or storing artifacts. See [VoiceHue privacy](https://voicehue.com/privacy).

## Tests

From a checkout, install the package and pytest, then run `python -m pytest -q`. The suite uses mock HTTP responses. No account is required.

[Source and issues](https://github.com/voicehue/langchain-voicehue) · MIT · Maintained by the VoiceHue team
