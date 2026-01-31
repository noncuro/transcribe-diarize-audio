# Audio Transcription with Speaker Diarization

A macOS tool for transcribing audio with automatic speaker identification.

## Architecture

```
Audio File
    ↓
[GCS Upload] ─────────────────────┐
    ↓                             ↓
[AssemblyAI Transcription]   [Pyannote Diarization]
    ↓                             ↓
Words with timing           Speaker segments
    ↓                             ↓
    └─────────┬───────────────────┘
              ↓
    [Merge by temporal overlap]
              ↓
    Raw transcript: "SPEAKER_00", "SPEAKER_01"
              ↓
    [AI Speaker Identification]
              ↓
    [User confirms via dialog]
              ↓
    [Save .txt with real names]
```

## File Structure

| File | Purpose |
|------|---------|
| `transcribe.py` | Main entry point - CLI and Automator integration |
| `standalone_transcript.py` | Core pipeline - upload, transcribe, diarize, merge |
| `speaker_identifier.py` | AI conversation to identify speakers from transcript |
| `menubar_status.py` | macOS menu bar progress indicator (rumps) |
| `ui_dialogs.py` | AppleScript dialogs for user interaction |
| `transcription.py` | AssemblyAI API wrapper |
| `pyannote.py` | Pyannote.ai API wrapper with async polling |
| `merge_transcript_diarization.py` | Algorithm to assign words to speakers |
| `gcs.py` | Google Cloud Storage upload + signed URLs |
| `settings.py` | Pydantic settings from environment variables |

## Key Components

### `standalone_transcript.py`

Core processing function:

```python
async def process_audio_to_transcript(audio_path, progress_callback) -> TranscriptResult:
    # 1. Upload to GCS (single upload, shared URL)
    # 2. Run transcription + diarization concurrently (asyncio.gather)
    # 3. Merge results by temporal overlap
    # 4. Return TranscriptResult with raw_segments for re-formatting
```

### `speaker_identifier.py`

Interactive AI conversation for speaker identification:

- Uses GPT-5.2 to analyze transcript for names/context
- Shows concise quotes per speaker (limited to 2000 chars for AppleScript dialog)
- User provides corrections in natural language ("02=John, 03=Sarah")
- Structured output (Pydantic) extracts final mappings

### `merge_transcript_diarization.py`

Merge algorithm:
- Words have timing in milliseconds (from AssemblyAI)
- Diarization segments have timing in seconds (from Pyannote)
- For each word, find overlapping diarization segments
- Assign word to speaker with maximum temporal overlap
- Group consecutive words by speaker

### `menubar_status.py`

Uses `rumps` library:
- Spinning indicator (⠋⠙⠹...) in menu bar during processing
- Dropdown shows current status
- Cancel option available
- Communicates via temp files (`/tmp/transcribe_status.txt`)

## API Integration

### AssemblyAI (transcription.py)

- Endpoint: SDK-based (`assemblyai` package)
- Config: `speaker_labels=False`, `language_code="en"`, `punctuate=False`
- Output: Word-level timing with confidence scores

### Pyannote.ai (pyannote.py)

- Endpoint: `https://api.pyannote.ai/v1/diarize`
- Auth: Bearer token
- Flow: Submit job → Poll for completion → Get segments
- Output: Speaker segments with start/end times

### Google Cloud Storage (gcs.py)

- Purpose: Temporary hosting for audio files (APIs need URLs)
- Signed URLs: 24-hour expiration by default
- Path format: `uploads/YYYY/MM/DD/uuid-filename.ext`

## Configuration

All settings via environment variables (`.env` file):

```python
# settings.py - Pydantic Settings
gcs_bucket: str          # GCS bucket name
assemblyai_api_key: str  # AssemblyAI API key
pyannote_api_key: str    # Pyannote.ai API key
openai_api_key: str      # OpenAI API key (for speaker guessing)
```

## Extending

### Adding new audio formats

Edit `transcribe.py`:
```python
supported_formats = {".wav", ".mp3", ".m4a", ...}
```

### Changing the AI model for speaker identification

Edit `speaker_identifier.py`:
```python
speaker_identifier_agent = Agent(
    model="gpt-5.2",  # Change model here
    ...
)
```

### Customizing the speaker identification prompt

Edit `SPEAKER_IDENTIFIER_INSTRUCTIONS` in `speaker_identifier.py`.

## Dependencies

- `assemblyai` - Transcription API
- `aiohttp` - Async HTTP for Pyannote
- `google-cloud-storage` - GCS uploads
- `pydantic-settings` - Configuration
- `openai-agents` - AI agent framework
- `rumps` - macOS menu bar
