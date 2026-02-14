# Audio Transcription with Speaker Diarization

A macOS tool for transcribing audio with automatic speaker identification.

## Maintenance

**Keep `CLAUDE.md` and `README.md` in sync with code changes.** When adding or modifying features, update both files to reflect the current state of the project.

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
    [Audio clip extraction per speaker]
              ↓
    [Voiceprint matching against ~/.voiceprints/]
              ↓
    [AI name guessing from transcript context]
              ↓
    [Per-speaker dialog: play clip + confirm name]
    (Skip cycles through additional clips before giving up)
              ↓
    [Save voiceprints for confirmed speakers]
              ↓
    [Save .txt with real names]
```

## File Structure

| File | Purpose |
|------|---------|
| `transcribe.py` | Main entry point - CLI and Automator integration |
| `standalone_transcript.py` | Core pipeline - upload, transcribe, diarize, merge |
| `speaker_identifier.py` | Per-speaker audio clip + AI guess identification with dialog loop |
| `audio_clips.py` | Audio clip extraction (ffmpeg) and playback (afplay) per speaker |
| `voiceprints.py` | Speaker voice embedding extraction, storage, and matching (SpeechBrain ECAPA-TDNN) |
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

Hybrid speaker identification with three signal sources:

1. **Voiceprint matching** — compares speaker audio clips against stored embeddings in `~/.voiceprints/`
2. **AI name guessing** — GPT-5.2 analyzes transcript for names, introductions, context clues
3. **Audio clip playback** — user hears each speaker and confirms/corrects the pre-filled name

Dialog flow per speaker:
- Shows speech time (m:ss, % of audio), voiceprint match, AI guess, sample quote
- Plays best audio clip, shows "clip X of Y"
- **◀ Prev** / **Next ▶** → navigate between clips (lazy extraction, cached)
- **Confirm** → accept text field name; empty = "Unknown"
- At clip boundaries, Prev/Next replays current clip

After confirmation, voiceprint embeddings are saved for future recognition.

Falls back to a conversation-based loop if audio clips aren't available.

### `audio_clips.py`

Audio clip extraction and playback:
- `select_best_segment()` — picks best single segment (closest to 6s, >= 2s, skips intro)
- `select_ranked_segments()` — returns all segments ranked by quality (for skip-to-next-clip)
- `extract_clip()` — extracts clip via ffmpeg with fade in/out, supports multiple clips per speaker
- `extract_all_clips()` — parallel extraction for all speakers
- `play_clip()` / `stop_playback()` — non-blocking afplay

### `voiceprints.py`

Speaker voice print storage and matching using SpeechBrain ECAPA-TDNN (192-dim embeddings):
- **Graceful degradation** — works without speechbrain/torch installed (`is_available()` check)
- **Lazy model loading** — loads on first use, cached as module singleton
- **Storage** — `~/.voiceprints/<SpeakerName>/001.npy` with `meta.json`, FIFO limit of 10 per speaker
- **Matching** — cosine similarity against averaged stored embeddings, threshold 0.70 (0.75 for "high confidence")
- `match_clips()` — high-level: extract + match for all speakers
- `save_confirmed_embeddings()` — saves embeddings after user confirmation (skips Unknown/raw labels)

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

### SpeechBrain ECAPA-TDNN (voiceprints.py)

- Model: `speechbrain/spkrec-ecapa-voxceleb` from HuggingFace
- Install from develop branch: `pip install git+https://github.com/speechbrain/speechbrain.git@develop`
- Also requires `torchcodec` for torchaudio 2.10+ audio I/O
- Output: 192-dim float32 speaker embeddings
- Cached to `~/.cache/speechbrain/spkrec-ecapa-voxceleb`

## Configuration

All settings via environment variables (`.env` file):

```python
# settings.py - Pydantic Settings
gcs_bucket: str            # GCS bucket name
assemblyai_api_key: str    # AssemblyAI API key
pyannote_api_key: str      # Pyannote.ai API key
openai_api_key: str        # OpenAI API key (for speaker guessing)
voiceprint_dir: str        # Voiceprint storage path (default: ~/.voiceprints)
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

### Adjusting voiceprint matching thresholds

Edit `voiceprints.py`:
```python
SIMILARITY_THRESHOLD = 0.70    # Minimum to consider a match
STRONG_MATCH_THRESHOLD = 0.75  # "High confidence" label
MAX_PRINTS_PER_SPEAKER = 10    # FIFO limit per speaker
```

## Dependencies

- `assemblyai` - Transcription API
- `aiohttp` - Async HTTP for Pyannote
- `google-cloud-storage` - GCS uploads
- `pydantic-settings` - Configuration
- `openai-agents` - AI agent framework
- `rumps` - macOS menu bar
- `speechbrain` (optional) - Speaker embeddings (ECAPA-TDNN)
- `torchcodec` (optional) - Audio I/O for torchaudio 2.10+
- `numpy` (optional) - Embedding storage/computation
