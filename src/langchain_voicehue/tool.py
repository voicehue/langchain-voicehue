"""A user-approved speech tool. The model only supplies text."""

import os
from typing import Literal

from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ._client import DEFAULT, SpeechError, speech


class SpeechInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(
        min_length=1, max_length=5000, description="Approved text to speak."
    )


class VoiceHueTTS(BaseTool):
    """Return MP3 bytes as the artifact of a LangChain ToolCall."""

    name: str = "voicehue_tts"
    description: str = (
        "Convert one approved final text to MP3 using VoiceHue cloud. "
        "Sends text externally and uses Standard API allowance. Never retry automatically."
    )
    args_schema: type[BaseModel] = SpeechInput
    response_format: Literal["content_and_artifact"] = "content_and_artifact"
    api_key: SecretStr = Field(
        default_factory=lambda: SecretStr(os.environ.get("VOICEHUE_API_KEY", "")),
        exclude=True,
        repr=False,
    )
    voice: str = DEFAULT

    def synthesize(self, text: str) -> bytes:
        """Return raw MP3 bytes for a server-side caller."""
        try:
            return speech(self.api_key.get_secret_value(), text, self.voice)
        except SpeechError as exc:
            raise ToolException(str(exc)) from None

    def _run(self, text: str) -> tuple[str, bytes]:
        audio = self.synthesize(text)
        return ("MP3 audio is ready.", audio)
