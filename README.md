## Set Up Instructions
# pip install -r requirements.txt
# python .\main.py console

## main.py — Block-by-block explanation

### Module docstring and imports
- **Docstring**: Describes this file as an ElevenLabs Speech-to-Text (STT) plugin for LiveKit Agents.
- **Imports**: Loads environment variables, async tooling, HTTP/file utilities, logging, and LiveKit Agent building blocks:
  - `dotenv.load_dotenv`, `asyncio`, `json`, `logging`, `os`, `tempfile`, `typing.Optional`
  - `aiohttp`, `aiofiles` for async HTTP and file I/O
  - `livekit.rtc`, `livekit.agents.stt`, `livekit.agents.utils.AudioBuffer`, `livekit.agents`

### Early logging configuration
- `logging.basicConfig(level=logging.INFO)` and `logger = logging.getLogger(__name__)` set up logging so later code paths can log reliably, including during import-time checks.

### Plugin imports and optional noise cancellation
- Attempts to import optional LiveKit plugins: `openai`, `cartesia`, `silero`, `elevenlabs`, and multilingual turn detection `MultilingualModel`.
- Tries to import `noise_cancellation`; if missing, logs a warning and continues without it.
- If any critical plugin import fails, raises an informative `ImportError` with an installation hint.

### Environment loading
- Loads variables from `.env`, then overrides with `.local.env` if present:
  - `load_dotenv(dotenv_path=".env", override=False)`
  - `load_dotenv(dotenv_path=".local.env", override=True)`

### Class `STT(stt.STT)` — ElevenLabs Speech-to-Text implementation
- Wraps ElevenLabs STT to conform to LiveKit Agents’ `stt.STT` interface.

#### `__init__(...)`
- Sets STT capabilities: `streaming=False`, `interim_results=False` (non-streaming API).
- Resolves API key from `api_key` param or `ELEVEN_API_KEY`/`ELEVENLABS_API_KEY` env vars; errors if missing.
- Stores `model`, `language`, `base_url`, `sample_rate`, `num_channels`.
- Prepares an `aiohttp.ClientSession` placeholder.

#### `_ensure_session()`
- Lazily creates and returns an `aiohttp.ClientSession` that includes the `xi-api-key` auth header expected by ElevenLabs APIs.

#### `_recognize_impl(conn_options, buffer, language)`
- Transcribes audio bytes via ElevenLabs’ STT endpoint.
- Steps:
  - Resolves `target_language` from arg or default.
  - Extracts raw audio bytes from `AudioBuffer`, handling multiple shapes: `buffer.frames`, single `buffer.data`, or iterables of frames. If no audio is found, returns an empty `FINAL_TRANSCRIPT` event.
  - Creates a temporary `.wav` file, infers `sample_rate`/`num_channels` from the first frame or buffer when available, then writes a proper WAV header and audio payload via `_write_wav_file`.
  - Builds multipart form data: `model_id`, optional `language`, and the audio file. Posts to `{base_url}/speech-to-text`.
  - On non-200 response, logs the error and returns an empty transcript. On success, parses JSON, extracts `text`, and returns a `FINAL_TRANSCRIPT` with that text (confidence defaulted to 1.0 when text exists).
  - Ensures the temp file is deleted in a `finally` block.

#### `_write_wav_file(file_obj, audio_data, sample_rate, num_channels)`
- Writes a 16-bit PCM WAV header and the provided audio bytes. Calculates `byte_rate`, `block_align`, and `data_size`, then writes the RIFF/WAVE chunks followed by the audio payload.

#### `recognize(buffer, language, conn_options)`
- Public non-streaming entrypoint that calls `_recognize_impl` and logs a summary (`provider`, `model`, `language`, character count). Returns the `SpeechEvent` with the transcription.

#### `aclose()`
- Closes the `aiohttp` session if open and calls the parent `aclose` for cleanup.

### Helper `ElevenLabsSTTIntegration`
- `create_stt(...)`: Convenience factory to instantiate the `STT` class with common parameters (`api_key`, `model`, `language`).

### `entrypoint_with_elevenlabs(ctx)` — Example app entrypoint
- Defines a simple `Assistant` agent with default instructions.
- Creates the ElevenLabs STT instance via `ElevenLabsSTTIntegration.create_stt(...)`.
- Prepares `RoomInputOptions`; enables noise cancellation if the plugin is available.
- Validates `OPENAI_API_KEY` early and fails fast if missing/placeholder.
- Creates an `AgentSession` with:
  - `stt`: ElevenLabs STT
  - `llm`: `openai.LLM(model="gpt-4o-mini", api_key=OPENAI_API_KEY)`
  - `tts`: `elevenlabs.TTS(...)` with voice/model configured
  - `vad`: `silero.VAD.load()`
  - `turn_detection`: `MultilingualModel()`
- Starts the session bound to `ctx.room` and the `Assistant` agent.
- Sends an initial `generate_reply` to greet the user.

### `if __name__ == "__main__":`
- Runs the app using `agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint_with_elevenlabs))`, which boots the worker and uses the above entrypoint to handle a room session.

---

## Environment variables used by `main.py`
- **`ELEVEN_API_KEY` / `ELEVENLABS_API_KEY`**: ElevenLabs API key (either name supported).
- **`OPENAI_API_KEY`**: OpenAI key for the LLM.

Optional, used if you integrate token generation (`token_api.py`):
- **`LIVEKIT_API_KEY`**, **`LIVEKIT_API_SECRET`**: Used by the token API to mint access tokens for rooms.

