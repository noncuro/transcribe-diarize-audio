# Transcribe & Diarize Audio

A macOS tool that transcribes audio files with automatic speaker identification. Right-click any audio file in Finder to get a speaker-labeled transcript.

## Features

- **Parallel processing**: Transcription and speaker diarization run concurrently
- **Audio clip playback**: Hear each speaker's voice during identification
- **Voice print matching**: Remembers speaker voices across sessions using SpeechBrain ECAPA-TDNN embeddings stored in `~/.voiceprints/`
- **AI speaker identification**: Analyzes transcript for names, introductions, and context clues
- **Interactive confirmation**: Per-speaker dialogs with clip playback, voice match confidence, and AI guess. Skip cycles through additional clips before falling back to "keep as Unknown?"
- **Menu bar progress**: Shows processing status in macOS menu bar
- **Finder integration**: Right-click any audio file to transcribe

## Requirements

- macOS 12+
- Python 3.11+
- ffmpeg (`brew install ffmpeg`) - for audio clip extraction
- API keys for:
  - [AssemblyAI](https://www.assemblyai.com/) - transcription
  - [Pyannote.ai](https://www.pyannote.ai/) - speaker diarization
  - [Google Cloud Storage](https://cloud.google.com/storage) - temporary file hosting
  - [OpenAI](https://platform.openai.com/) - speaker name guessing
- Optional: SpeechBrain for voice print matching (tool works without it)

## Installation

### 1. Clone and set up Python environment

```bash
git clone https://github.com/yourusername/transcribe-diarize-audio.git
cd transcribe-diarize-audio

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API keys

Copy the example environment file and add your API keys:

```bash
cp .env.example .env
```

Edit `.env` with your keys:

```
ASSEMBLYAI_API_KEY=your_assemblyai_key
PYANNOTE_API_KEY=your_pyannote_key
GCS_BUCKET=your_gcs_bucket_name
OPENAI_API_KEY=your_openai_key
```

### 3. Set up Google Cloud credentials

1. Create a GCS bucket for temporary audio file uploads
2. Create a service account with Storage Object Admin permissions
3. Download the JSON key file
4. Set the path in your `.env`:

```
GOOGLE_APPLICATION_CREDENTIALS=/path/to/your/credentials.json
```

### 4. Install Finder Quick Action

Run the install script:

```bash
./install.sh
```

Or manually create an Automator Quick Action:

1. Open **Automator** → New → **Quick Action**
2. Set "Workflow receives" to **files or folders** in **Finder**
3. Add **Run Shell Script** action:
   - Shell: `/bin/bash`
   - Pass input: **as arguments**
   - Script:
     ```bash
     cd /path/to/transcribe-diarize-audio
     for f in "$@"; do
         .venv/bin/python transcribe.py "$f"
     done
     ```
4. Save as "Transcribe Audio"

## Usage

### From Finder (recommended)

1. Right-click any audio file (.m4a, .mp3, .wav, etc.)
2. Select **Quick Actions** → **Transcribe Audio**
3. A spinner appears in the menu bar during processing
4. Review and confirm speaker names in the dialog
5. Transcript saved as `.txt` next to the audio file

### From command line

```bash
source .venv/bin/activate
python transcribe.py /path/to/audio.m4a
```

## Supported Formats

- `.wav`
- `.mp3`
- `.m4a`
- `.aac`
- `.flac`
- `.ogg`

## Output

The transcript is saved as a `.txt` file next to the input audio:

```
input: ~/Downloads/meeting.m4a
output: ~/Downloads/meeting.txt
```

Example output:

```
Sarah (0.000-5.300):
hi everyone thanks for joining let's get started

Mike (5.500-12.100):
thanks sarah i have a few updates on the project
```

## How It Works

1. **Upload**: Audio file uploaded to GCS (temporary, signed URL)
2. **Transcribe**: AssemblyAI generates word-level transcript
3. **Diarize**: Pyannote.ai identifies speaker segments
4. **Merge**: Words assigned to speakers by temporal overlap
5. **Extract clips**: Best audio segment per speaker extracted via ffmpeg
6. **Match voiceprints**: Compare clips against stored voice embeddings in `~/.voiceprints/`
7. **AI guess**: GPT analyzes transcript for names and context clues
8. **Confirm**: Per-speaker dialog plays clip, shows voice match + AI guess, user confirms name. Skip tries more clips before falling back to Unknown
9. **Save voiceprints**: Confirmed speaker embeddings saved for future recognition
10. **Save transcript**: Final transcript with names saved to `.txt` file

## License

MIT
