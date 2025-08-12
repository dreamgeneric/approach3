"""
ElevenLabs Speech-to-Text plugin for LiveKit Agents
"""

from dotenv import load_dotenv
import asyncio
import json
import logging
import os
import tempfile
from typing import Optional
import aiohttp
import aiofiles
from livekit import rtc
from livekit.agents import stt
from livekit.agents.utils import AudioBuffer
from livekit import agents


# Configure logging early so it's available during import-time branches
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    # Import plugins - these require separate installation
    from livekit.plugins import openai, cartesia, silero, elevenlabs
    from livekit.plugins.turn_detector.multilingual import MultilingualModel

    # Try importing noise cancellation (may not be available in all versions)
    try:
        from livekit.plugins import noise_cancellation
        use_noise_cancellation = True
    except ImportError:
        use_noise_cancellation = False
        logger.warning("Noise cancellation plugin not available")

except ImportError as e:
    raise ImportError(
        f"Missing LiveKit plugin: {e}\n"
        "Install with: pip install \"livekit-agents[openai,cartesia,silero,turn-detector]~=1.0\""
    )


# Load env from .env first, then override with .local.env if present
load_dotenv(dotenv_path=".env", override=False)
load_dotenv(dotenv_path=".local.env", override=True)


class STT(stt.STT):
    """ElevenLabs Speech-to-Text implementation for LiveKit"""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: str = "scribe_v1",
        language: Optional[str] = None,
        base_url: str = "https://api.elevenlabs.io/v1",
        sample_rate: int = 16000,
        num_channels: int = 1,
        **kwargs,
    ):
        """
        Initialize ElevenLabs STT

        Args:
            api_key: ElevenLabs API key (or set ELEVEN_API_KEY / ELEVENLABS_API_KEY env var)
            model: Model to use (default: "scribe_v1")
            language: Language code (optional, auto-detected if not provided)
            base_url: API base URL
            sample_rate: Audio sample rate
            num_channels: Number of audio channels
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=False,  # ElevenLabs STT doesn't support real-time streaming
                interim_results=False,
            )
        )

        # Accept explicit param, ELEVEN_API_KEY, or ELEVENLABS_API_KEY
        self._api_key = api_key or os.getenv("ELEVEN_API_KEY") or os.getenv("ELEVENLABS_API_KEY")
        if not self._api_key:
            raise ValueError(
                "ElevenLabs API key is required. Set ELEVEN_API_KEY or ELEVENLABS_API_KEY environment variable or pass api_key parameter."
            )

        self._model = model
        self._language = language
        self._base_url = base_url
        self._sample_rate = sample_rate
        self._num_channels = num_channels
        self._session: Optional[aiohttp.ClientSession] = None

    async def _ensure_session(self) -> aiohttp.ClientSession:
        """Ensure aiohttp session is created"""

        if self._session is None or self._session.closed:
            # ElevenLabs APIs use `xi-api-key` header for auth
            self._session = aiohttp.ClientSession(
                headers={
                    "xi-api-key": self._api_key,
                    "Accept": "application/json",
                }
            )
        return self._session

    async def _recognize_impl(
        self,
        conn_options,
        buffer: AudioBuffer,
        language: Optional[str] = None,
    ) -> stt.SpeechEvent:
        """
        Recognize speech from audio buffer using ElevenLabs STT API

        Args:
            buffer: Audio buffer containing the speech to transcribe
            language: Language code override
            conn_options: Connection options (ignored for ElevenLabs API)

        Returns:
            SpeechEvent with transcription results
        """
        session = await self._ensure_session()

        # Resolve language early so it is available on all return paths
        target_language = language or self._language

        # Convert audio buffer to bytes
        # AudioBuffer can contain multiple AudioFrame objects
        if hasattr(buffer, "frames") and buffer.frames:
            # Handle AudioBuffer with frames list
            audio_data = b""
            for frame in buffer.frames:
                if hasattr(frame, "data"):
                    if isinstance(frame.data, (bytes, bytearray)):
                        audio_data += frame.data
                    elif hasattr(frame.data, "tobytes"):
                        audio_data += frame.data.tobytes()
                    else:
                        # Handle memoryview or other buffer types
                        audio_data += bytes(frame.data)
        elif hasattr(buffer, "data"):
            # Handle single AudioFrame-like object
            if isinstance(buffer.data, (bytes, bytearray)):
                audio_data = buffer.data
            elif hasattr(buffer.data, "tobytes"):
                audio_data = buffer.data.tobytes()
            else:
                # Handle memoryview or other buffer types
                audio_data = bytes(buffer.data)
        else:
            # Try to iterate over buffer directly (if it's a list of frames)
            audio_data = b""
            for frame in buffer:
                if hasattr(frame, "data"):
                    if isinstance(frame.data, (bytes, bytearray)):
                        audio_data += frame.data
                    elif hasattr(frame.data, "tobytes"):
                        audio_data += frame.data.tobytes()
                    else:
                        audio_data += bytes(frame.data)

        if not audio_data:
            logger.warning("No audio data found in buffer")
            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[
                    stt.SpeechData(text="", confidence=0.0, language=target_language or "en")
                ],
            )

        # Create temporary file for audio data
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            # Get audio format info from buffer/frames
            sample_rate = self._sample_rate
            num_channels = self._num_channels

            # Try to get format info from the buffer/frames if available
            if hasattr(buffer, "frames") and buffer.frames:
                first_frame = buffer.frames[0]
                if hasattr(first_frame, "sample_rate"):
                    sample_rate = first_frame.sample_rate
                if hasattr(first_frame, "num_channels"):
                    num_channels = first_frame.num_channels
            elif hasattr(buffer, "sample_rate"):
                sample_rate = buffer.sample_rate
            elif hasattr(buffer, "num_channels"):
                num_channels = buffer.num_channels

            # Write WAV header for 16-bit PCM audio
            await self._write_wav_file(temp_file, audio_data, sample_rate, num_channels)
            temp_file_path = temp_file.name

        try:
            # Prepare the API request
            url = f"{self._base_url}/speech-to-text"

            # Prepare form data
            data = aiohttp.FormData()
            data.add_field("model_id", self._model)

            # Add language if specified
            if target_language:
                data.add_field("language", target_language)

            # Add the audio file
            async with aiofiles.open(temp_file_path, "rb") as audio_file:
                audio_content = await audio_file.read()
                data.add_field(
                    "file", audio_content, filename="audio.wav", content_type="audio/wav"
                )

            # Make the API request
            async with session.post(url, data=data) as response:
                if response.status != 200:
                    error_text = await response.text()
                    logger.error(
                        f"ElevenLabs STT API error ({response.status}): {error_text}"
                    )
                    return stt.SpeechEvent(
                        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                        alternatives=[
                            stt.SpeechData(
                                text="", confidence=0.0, language=target_language or "en"
                            )
                        ],
                    )

                result = await response.json()

                # Extract transcription text
                transcription = result.get("text", "").strip()

                # ElevenLabs doesn't provide confidence scores in the current API
                # so we'll use a default confidence of 1.0 for successful transcriptions
                confidence = 1.0 if transcription else 0.0

                logger.debug(
                    f"ElevenLabs STT transcription: '{transcription}' (confidence: {confidence})"
                )

                return stt.SpeechEvent(
                    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                    alternatives=[
                        stt.SpeechData(
                            text=transcription,
                            confidence=confidence,
                            language=target_language or "en",
                        )
                    ],
                )

        except Exception as e:
            logger.error(f"Error during ElevenLabs STT recognition: {e}")
            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[
                    stt.SpeechData(text="", confidence=0.0, language=target_language or "en")
                ],
            )
        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_file_path)
            except OSError:
                pass

    async def _write_wav_file(self, file_obj, audio_data: bytes, sample_rate, num_channels):
        """Write WAV file header and audio data"""
        import struct

        # WAV file header for 16-bit PCM
        sample_rate = self._sample_rate
        num_channels = self._num_channels
        bits_per_sample = 16
        byte_rate = sample_rate * num_channels * bits_per_sample // 8
        block_align = num_channels * bits_per_sample // 8
        data_size = len(audio_data)

        # WAV header
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + data_size,
            b"WAVE",
            b"fmt ",
            16,  # fmt chunk size
            1,  # PCM format
            num_channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
            b"data",
            data_size,
        )

        file_obj.write(header)
        file_obj.write(audio_data)

    async def recognize(
        self,
        *,
        buffer: AudioBuffer,
        language: Optional[str] = None,
        conn_options=None,
    ) -> stt.SpeechEvent:
        """
        Recognize speech from buffer (non-streaming)

        Args:
            buffer: Audio buffer to transcribe
            language: Language code override
            conn_options: Connection options (passed by LiveKit)

        Returns:
            SpeechEvent with transcription results
        """
        # Directly call the implementation since ElevenLabs STT is not streaming
        event = await self._recognize_impl(
            conn_options=conn_options, buffer=buffer, language=language
        )
        try:
            alt = event.alternatives[0] if getattr(event, "alternatives", None) else None
            transcript = getattr(alt, "text", "") if alt else ""
            resolved_lang = language or self._language or "auto"
            logger.info(
                "STT complete provider=ElevenLabs model=%s language=%s chars=%d",
                self._model,
                resolved_lang,
                len(transcript),
            )
        except Exception:
            # Best-effort logging; don't let logging issues break flow
            logger.info("STT complete provider=ElevenLabs model=%s", self._model)
        return event

    async def aclose(self):
        """Close the STT instance and cleanup resources"""
        if self._session and not self._session.closed:
            await self._session.close()
        await super().aclose()


# Example usage integration
class ElevenLabsSTTIntegration:
    """Helper class for integrating ElevenLabs STT into LiveKit agents"""

    @staticmethod
    def create_stt(
        api_key: Optional[str] = None,
        model: str = "scribe_v1",
        language: Optional[str] = None,
        **kwargs,
    ) -> STT:
        """
        Create an ElevenLabs STT instance

        Args:
            api_key: ElevenLabs API key
            model: Model to use
            language: Language code
            **kwargs: Additional arguments

        Returns:
            STT instance ready for use with LiveKit
        """
        return STT(api_key=api_key, model=model, language=language, **kwargs)


# Updated example usage with your original code
async def entrypoint_with_elevenlabs(ctx):
    """Example entrypoint using ElevenLabs STT"""
    from livekit.agents import AgentSession, Agent, RoomInputOptions

    class Assistant(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="You are a helpful voice AI assistant.")

    # Create ElevenLabs STT instance
    elevenlabs_stt = ElevenLabsSTTIntegration.create_stt(
        model="scribe_v1",
        language="en",  # or "multi" for multilingual detection
    )

    # Configure room input options
    room_options = RoomInputOptions()
    if use_noise_cancellation:
        room_options.noise_cancellation = noise_cancellation.BVC()

    # Resolve OpenAI key early and validate
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key or openai_api_key.strip() in {"", "sk-openai-key"}:
        raise ValueError(
            "OPENAI_API_KEY is missing or a placeholder. Set a valid key in .env or .local.env."
        )

    # Bella: (Now updated to Sarah) EXAVITQu4vr4xnSDxMaL
    # Ryan: (Now updated to Arnold) wViXBPUzp2ZZixB1xQuM
    # Aria: 9BWtsMINqrJLrRacOk9x
    session = AgentSession(
        stt=elevenlabs_stt,  # Use ElevenLabs instead of Deepgram
        llm=openai.LLM(model="gpt-4o-mini", api_key=openai_api_key),
        tts=elevenlabs.TTS(
            api_key=os.getenv("ELEVEN_API_KEY") or os.getenv("ELEVENLABS_API_KEY"),
            voice_id="wViXBPUzp2ZZixB1xQuM",
            model="eleven_multilingual_v2",
        ),
        vad=silero.VAD.load(),
        turn_detection=MultilingualModel(),
    )

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_input_options=room_options,
    )

    await session.generate_reply(instructions="Greet the user and offer your assistance.")


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint_with_elevenlabs))


