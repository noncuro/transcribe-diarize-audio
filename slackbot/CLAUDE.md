# Transcription Slack Bot

A multi-user Slack bot that transcribes audio files, identifies speakers, and generates AI-powered meeting notes — all within a Slack thread. Each user configures their own personal context, meeting types, and prompt templates via `/transcribe-settings`.

## Intention

The parent `transcribe-diarize-audio` tool runs as a macOS CLI/Quick Action — great for local use, but it requires AppleScript dialogs for speaker identification and can't run headlessly. This Slack bot wraps the same transcription + diarization pipeline and adds:

- **Headless speaker ID** via voiceprints + AI guessing (no dialogs)
- **Interactive corrections** — posts audio clips to Slack so you can listen and correct names naturally in-thread
- **Per-user preferences** — each user configures personal context, meeting types, and prompt templates via `/transcribe-settings`
- **Dynamic meeting type detection** — classifies meetings against user's configured types (not hardcoded)
- **Meeting type override** — reply "use interview template" to re-generate notes with a different type
- **Cloud voiceprint storage** — GCS-backed instead of local `~/.voiceprints/`, works across deploys
- **Separate voiceprint service** — SpeechBrain/PyTorch runs in its own Railway service (scale-to-zero)

The core pipeline modules (`standalone_transcript.py`, `speaker_identifier.py`, `audio_clips.py`, etc.) live in the parent directory and are imported at runtime via `sys.path`.

## Architecture

```
Audio file in Slack (DM, emoji reaction, or @mention)
    ↓
👀 Acknowledged
    ↓
[Download audio from Slack]
    ↓
🎧 Transcribing
    ↓
[GCS Upload] ─────────────────────┐
    ↓                             ↓
[AssemblyAI Transcription]   [Pyannote Diarization]
    ↓                             ↓
    └─────────┬───────────────────┘
              ↓
    [Merge by temporal overlap]
              ↓
    [AI speaker guessing + Voiceprint matching via HTTP service]
              ↓
    [Post audio clips to thread — one per speaker]
              ↓
    ┌─── All speakers identified? ───┐
    │ YES                            │ NO
    │                                │
    │                          💬 Waiting
    │                          "I couldn't identify
    │                           SPEAKER_01..."
    │                                │
    │                          [User replies naturally
    │                           in thread]
    │                                │
    │                          [AI parses corrections]
    │                                │
    ├────────────────────────────────┘
    ↓
📝 Generating notes
    ↓
[Load user preferences from GCS]
[Classify meeting type against user's configured types]
[Claude Opus 4.6 → meeting notes with user's context + prompt]
    ↓
[Upload transcript.txt to thread]
[Post meeting notes inline + upload .md]
    ↓
✅ Done
    ↓
[User can correct names or change meeting type by replying]
```

### Service Architecture

```
[Main Slackbot — Railway Service 1]
  ├── Audio processing pipeline
  ├── Per-user preferences (GCS)
  ├── /transcribe-settings modal
  └── POST clip to Voiceprint Service

[Voiceprint Service — Railway Service 2, scale-to-zero]
  └── POST /embed: audio file → 192-dim embedding

[GCS Bucket]
  ├── uploads/       — temp audio files
  ├── voiceprints/   — speaker embeddings (.npy)
  └── preferences/   — per-user JSON configs
```

## Triggers

Three ways to activate the bot:

1. **Emoji reaction** — React with :studio_microphone: on any message that has an audio file attachment
2. **@mention** — Mention the bot in a thread that contains an audio file
3. **DM** — Send an audio file directly to the bot in a DM (auto-processes, no trigger needed)

The **triggering user's** preferences are used for notes generation (from `event["user"]`).

## Two-Phase Pipeline

The pipeline splits at the speaker identification step:

**Phase 1** (always runs): Download → Transcribe + Diarize → Speaker ID → Post audio clips
- If all speakers are identified (by voiceprint or AI guess): immediately continue to Phase 2
- If any speaker is still `SPEAKER_XX` (unknown): **pause** — store partial state, post a natural-language prompt asking the user to identify speakers, and wait

**Phase 2** (after corrections or immediately): Load user prefs → Classify meeting type → Generate notes → Upload transcript `.txt` → Post notes inline + `.md` file → Done

### Post-completion interactions

- **Speaker corrections** — Reply with corrections (e.g., "Speaker 01 is Ashley") and the bot re-generates transcript + notes
- **Meeting type override** — Reply with "use interview template" or "this was a standup" and the bot re-generates notes with the specified type's prompt

Both are parsed by GPT-5-mini from natural language.

## File Structure

```
slackbot/
├── pyproject.toml          # uv project with all dependencies
├── .env.example            # Required env vars template
├── .env                    # Local env vars (gitignored)
├── Dockerfile              # Railway deployment (python 3.13 + ffmpeg)
├── CLAUDE.md               # This file
└── slackbot/
    ├── __init__.py
    ├── main.py             # Typer CLI entry point
    ├── app.py              # Slack event handlers + FastAPI + slash command registration
    ├── config.py           # Settings + bootstrap
    ├── pipeline.py         # Two-phase pipeline orchestrator + correction/override parsing
    ├── speaker_id.py       # Headless speaker identification
    ├── voiceprint_store.py # GCS-backed voiceprint storage (HTTP service for embeddings)
    ├── notes_generator.py  # Dynamic meeting notes via Claude Opus 4.6
    ├── preferences.py      # Per-user GCS-backed preference storage
    ├── settings_modal.py   # /transcribe-settings slash command + modal handlers
    ├── slack_messages.py   # Emoji reactions, file uploads, message formatting
    └── task_store.py       # In-memory state for corrections (24h TTL)
```

## Module Details

### `main.py` — CLI Entry Point

Typer CLI with two commands:
- `dev` — Socket Mode for local development (uses `SLACK_APP_TOKEN` / xapp-...). No public URL or ngrok needed.
- `serve --port 3000` — HTTP mode for Railway production (FastAPI + AsyncSlackRequestHandler)

Both commands validate that all required env vars are set before starting.

### `config.py` — Settings + Bootstrap

`SlackBotSettings` (pydantic-settings) reads from `.env` then falls back to `../.env` for shared API keys.

**Critical: the `bootstrap()` function.** The parent `settings.py:56` instantiates a `Settings()` singleton at module level, which reads `os.environ` on import. Our `bootstrap()` must set all env vars (`ASSEMBLYAI_API_KEY`, `PYANNOTE_API_KEY`, etc.) and add the parent directory to `sys.path` BEFORE any parent modules are imported. Every module that imports from parent code calls `bootstrap()` at the top.

Also handles Railway-style GCS credentials: if `GOOGLE_APPLICATION_CREDENTIALS_JSON` is set (base64-encoded JSON), it decodes it to a temp file and sets `GOOGLE_APPLICATION_CREDENTIALS`.

### `app.py` — Slack Event Handlers

Registers four event handlers on the `slack_bolt.AsyncApp`:

- **`reaction_added`** — Fires when someone reacts with the trigger emoji. Fetches the reacted-to message, checks for audio file, dispatches pipeline with `user_id`.
- **`app_mention`** — Fires when bot is @mentioned. Looks for audio file in the message or its parent thread.
- **`message` (subtype: `file_share`)** — Catches audio file uploads in DMs and auto-processes them.
- **`message`** (generic) — Handles thread replies: speaker corrections, meeting type overrides, or DM audio files.

Also registers `/transcribe-settings` slash command and modal handlers from `settings_modal.py`.

All pipeline work runs as background `asyncio.create_task` to avoid Slack's 3-second ack timeout. References are held in `_background_tasks` set to prevent garbage collection.

### `pipeline.py` — Two-Phase Pipeline Orchestrator

Key functions:
- **`run_pipeline()`** — Phase 1: download audio, transcribe+diarize, speaker ID, post clips. Accepts `user_id` for per-user prefs. If unknowns → store `PendingCorrection` and return. If all identified → call `_complete_pipeline()`.
- **`_complete_pipeline()`** — Phase 2: load user prefs, classify meeting type, generate notes, upload files, store result.
- **`continue_after_corrections()`** — Resume paused pipeline after user provides speaker corrections.
- **`handle_post_correction()`** — Re-generate after speaker corrections on completed pipeline.
- **`handle_type_override()`** — Re-generate notes with a different meeting type.
- **`parse_corrections_natural()`** — GPT-5-mini parses natural language speaker corrections.
- **`parse_type_override()`** — GPT-5-mini parses meeting type override requests.

Emoji status progression: 👀 → 🎧 → 💬 (if waiting) → 📝 → ✅ (or ❌ on error).

### `preferences.py` — Per-User Preferences

GCS-backed preferences at `gs://<BUCKET>/preferences/<USER_ID>.json`.

- **`UserPreferences`** — Pydantic model with `personal_context`, `meeting_types` list
- **`MeetingType`** — `id`, `name`, `detector_hint`, `prompt` template
- **`load_preferences(user_id)`** — Download from GCS, return defaults if not found
- **`save_preferences(prefs)`** — Upload to GCS
- **`get_default_preferences()`** — Out-of-box defaults (General Meeting + Interview)

### `settings_modal.py` — /transcribe-settings Modal

Multi-view Slack modal flow:

1. **Main view** — Shows personal context summary, lists meeting types with overflow menus (edit/delete), buttons to edit context or add type
2. **Edit Personal Context** — Large textarea, saves to GCS on submit
3. **Add/Edit Meeting Type** — Name, detection hint, prompt template fields

Uses `views_push` for stacked navigation and `views_update` to refresh the main view after changes.

### `notes_generator.py` — Dynamic Meeting Notes

No hardcoded personal context. Accepts `UserPreferences` and:

1. **Classifies meeting type** — GPT-5-mini matches transcript against user's configured types
2. **Builds agent dynamically** — Injects user's `personal_context` into Claude instructions
3. **Generates notes** — Claude Opus 4.6 with the matched type's prompt template

Supports `force_meeting_type` for type override re-generation.

### `voiceprint_store.py` — GCS-Backed Voiceprint Storage

Stores 192-dim float32 speaker embeddings on GCS at `gs://<BUCKET>/voiceprints/<Name>/NNN.npy`.

Embedding extraction is delegated to the voiceprint HTTP service via `_extract_embedding_remote()`. If `VOICEPRINT_SERVICE_URL` is not set, voiceprint matching is skipped gracefully.

GCS operations (list, load, save) and cosine similarity matching remain in this module.

### `speaker_id.py` — Headless Speaker Identification

`identify_speakers_headless()` runs AI guessing and audio clip extraction concurrently, then tries voiceprint matching. Returns `SpeakerIDResult` with:
- `mappings` — `{SPEAKER_00: "Daniel", SPEAKER_01: "SPEAKER_01"}` (unknown stays as raw label)
- `match_info` — `{SPEAKER_00: "voiceprint 82%", SPEAKER_01: "unknown"}`
- `clip_paths` — `{SPEAKER_00: Path(...), ...}` (extracted `.wav` clips for posting to Slack)

### `task_store.py` — In-Memory State

Two states stored keyed by `(channel_id, thread_ts)`:

- **`PendingCorrection`** — Pipeline paused for unknown speakers. Holds transcript result, speaker ID result, mappings, audio path, `user_id`. Expires after 24h.
- **`ProcessingResult`** — Completed pipeline. Holds transcript result, speaker mappings, notes markdown, `user_id`, `meeting_type`, file IDs, message timestamps. Used for post-completion corrections and type overrides. Expires after 24h.

## Parent Module Dependencies

These modules are imported from the parent `transcribe-diarize-audio/` directory via `sys.path` (set by `bootstrap()`):

| Parent module | What we import | Used by |
|---------------|----------------|---------|
| `standalone_transcript` | `process_audio_to_transcript()`, `replace_speaker_names()`, `TranscriptResult` | `pipeline.py` |
| `speaker_identifier` | `_get_ai_guesses()` | `speaker_id.py` |
| `audio_clips` | `extract_all_clips()`, `SpeakerClip` | `speaker_id.py` |
| `gcs` | (indirect, via standalone_transcript) | — |
| `transcription` | (indirect, via standalone_transcript) | — |
| `pyannote` | (indirect, via standalone_transcript) | — |
| `merge_transcript_diarization` | (indirect, via standalone_transcript) | — |

Note: `voiceprints` parent module is **no longer imported** — embedding extraction is done via the voiceprint HTTP service.

## Running

```bash
cd transcribe-diarize-audio/slackbot

# Install dependencies
uv sync

# Local development (Socket Mode)
uv run python -m slackbot.main dev

# Production (HTTP mode for Railway)
uv run python -m slackbot.main serve --port 3000
```

## Configuration

### Environment Variables

Reads from `slackbot/.env`, falls back to parent `../.env`:

```bash
# Slack
SLACK_BOT_TOKEN=xoxb-...           # Bot User OAuth Token
SLACK_SIGNING_SECRET=...            # Request verification (HTTP mode)
SLACK_APP_TOKEN=xapp-...            # Socket Mode only (dev)

# Transcription APIs
ASSEMBLYAI_API_KEY=...
PYANNOTE_API_KEY=...

# Google Cloud Storage
GCS_BUCKET=meeting-notes-temp-files
GOOGLE_APPLICATION_CREDENTIALS=/path/to/credentials.json
# GOOGLE_APPLICATION_CREDENTIALS_JSON=...  # Railway: base64-encoded JSON

# AI
OPENAI_API_KEY=...                  # Speaker guessing, meeting type detection
ANTHROPIC_API_KEY=...               # Meeting notes (Claude Opus 4.6)

# Optional
TRIGGER_EMOJI=studio_microphone     # Default trigger emoji (without colons)
VOICEPRINT_SERVICE_URL=http://voiceprint-service.railway.internal:8000  # Voiceprint service
```

### Slack App Setup

At [api.slack.com/apps](https://api.slack.com/apps):

**OAuth & Permissions** — Bot Token Scopes:
- `files:read`, `files:write` — download audio, upload results
- `chat:write` — post messages
- `reactions:read`, `reactions:write` — emoji status tracking
- `app_mentions:read` — @mention trigger
- `channels:history`, `groups:history` — fetch messages in channels
- `im:history` — fetch messages in DMs
- `commands` — slash commands

**Event Subscriptions**:
- Request URL: `https://<railway-url>/slack/events`
- Subscribe to bot events: `reaction_added`, `app_mention`, `message.channels`, `message.groups`, `message.im`

**Slash Commands**:
- `/transcribe-settings` → Request URL: `https://<railway-url>/slack/events`

**Interactivity & Shortcuts**:
- Request URL: `https://<railway-url>/slack/events`

**App Home**:
- Enable "Allow users to send Slash commands and messages from the messages tab" (for DMs)

**Socket Mode**: Enable for local development (requires `SLACK_APP_TOKEN`)

## Deployment

### Main Slackbot (Railway Service 1)

The `Dockerfile` is at `slackbot/Dockerfile` — it copies the entire `transcribe-diarize-audio` directory because parent modules are needed at runtime.

- Base image: `python:3.13-slim` + ffmpeg + uv
- Health check: `GET /health`
- Entry: `uv run python -m slackbot.main serve --port 3000`
- No SpeechBrain/PyTorch (kept lightweight ~500MB)

### Voiceprint Service (Railway Service 2)

Separate service at `voiceprint-service/` for SpeechBrain embedding extraction.

- Base image: `python:3.12-slim` with CPU-only PyTorch from `https://download.pytorch.org/whl/cpu` (~1.3GB image)
- Audio loading: uses `soundfile` library directly (not `torchaudio.load()`) to avoid torchcodec dependency
- Private networking: `http://voiceprint-service.railway.internal:8000`
- PORT env var: set to `8000` explicitly (Railway injects PORT, but we fix it for internal URL stability)
- API: `POST /embed` (multipart audio file → 192-dim embedding JSON), `GET /health`
- Uses `pip install` directly (not uv)

**Deployment note:** The voiceprint service uses a different Dockerfile (`voiceprint-service/Dockerfile`) than the main bot. To deploy it:
1. `railway service link voiceprint-service`
2. Temporarily change `railway.toml` → `dockerfilePath = "voiceprint-service/Dockerfile"` and `healthcheckTimeout = 300`
3. `railway up --ci`
4. Restore `railway.toml` back to `slackbot/Dockerfile` and `healthcheckTimeout = 120`
5. `railway service link transcribe-slackbot`

**Key learnings:**
- `python:3.12-slim` works with CPU-only PyTorch wheels from `--index-url https://download.pytorch.org/whl/cpu` (~1.3GB total image)
- `python:3.13` has glibc too new (`manylinux_2_41`) for CPU-only PyTorch wheels — use `python:3.12-slim` instead
- `torchaudio >= 2.10` hardcodes `torchcodec` as its audio I/O backend; `backend="soundfile"` param is ignored. Workaround: use `soundfile.read()` directly instead of `torchaudio.load()`
- `torchcodec` has no wheels on the CPU PyTorch index or for all platforms — avoid depending on it
- `hatchling` rejects direct git references (e.g., `speechbrain @ git+...`) unless `tool.hatch.metadata.allow-direct-references = true` in pyproject.toml

### Railway Multi-Service Tips

- `railway.toml` at repo root applies to whichever service is currently linked via `railway service link`
- To deploy different services, switch the linked service and temporarily update `dockerfilePath`
- Private networking: `http://<service-name>.railway.internal:<PORT>` — set PORT explicitly on the target service
- `railway service redeploy --yes` to redeploy after env var changes

## Known Issues / TODOs

- No Google Calendar integration yet (parent `meeting-notes/` has this for meeting context)
- The voiceprint service cold start may add ~30s to first request after scale-to-zero
