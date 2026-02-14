#!/usr/bin/env python3
"""Audio transcription with speaker diarization.

This script transcribes audio files with speaker identification using:
- AssemblyAI for transcription
- Pyannote.ai for speaker diarization
- AI (GPT/Claude) for guessing speaker names from context

Can be run directly or via macOS Automator Quick Action.

Usage:
    python transcribe.py <audio_file>
"""

import sys
import asyncio
from pathlib import Path

# Add the project directory to the path
PROJECT_DIR = Path(__file__).parent
sys.path.insert(0, str(PROJECT_DIR))

from standalone_transcript import process_audio_to_transcript, replace_speaker_names
from speaker_identifier import run_interactive_identification
from ui_dialogs import (
    show_progress_notification,
    show_error_dialog,
    show_completion_dialog,
)
import subprocess
import os
import signal

# Menu bar status helper - use paths relative to this script
PYTHON = sys.executable  # Use the same Python that's running this script
MENUBAR_SCRIPT = str(PROJECT_DIR / "menubar_status.py")
_menubar_process = None


def start_menubar(message: str) -> None:
    """Start the menu bar status indicator."""
    global _menubar_process
    _menubar_process = subprocess.Popen(
        [PYTHON, MENUBAR_SCRIPT, message],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def update_menubar(message: str) -> None:
    """Update the menu bar status message."""
    subprocess.run([PYTHON, MENUBAR_SCRIPT, "--update", message], capture_output=True)


def stop_menubar() -> None:
    """Stop the menu bar status indicator."""
    global _menubar_process
    subprocess.run([PYTHON, MENUBAR_SCRIPT, "--quit"], capture_output=True)
    if _menubar_process:
        try:
            _menubar_process.terminate()
            _menubar_process.wait(timeout=2)
        except:
            pass
        _menubar_process = None


async def process_single_file(audio_path: Path) -> None:
    """Process a single audio file."""
    # Check file extension
    supported_formats = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"}
    if audio_path.suffix.lower() not in supported_formats:
        print(f"Error: Unsupported format: {audio_path.suffix}")
        print(f"Supported: {', '.join(supported_formats)}")
        return

    print(f"\n{'='*60}")
    print(f"Processing: {audio_path.name}")
    print('='*60)

    # Start menu bar indicator
    start_menubar(f"Starting: {audio_path.name}")

    try:
        # Step 1: Process the audio file (transcription + diarization)
        def progress_update(msg: str):
            print(f"  {msg}")
            update_menubar(msg)

        update_menubar("Uploading audio...")
        result = await process_audio_to_transcript(
            audio_path,
            progress_callback=progress_update
        )

        print(f"\nFound {len(result.speaker_labels)} speakers: {list(result.speaker_labels.keys())}")
        update_menubar(f"Identifying {len(result.speaker_labels)} speakers...")

        # Step 2: Interactive speaker identification conversation
        # Stop menubar during dialog interaction (dialog is visible feedback)
        stop_menubar()

        confirmed_names = await run_interactive_identification(
            result.merged_text,
            list(result.speaker_labels.keys()),
            audio_path=audio_path,
            raw_segments=result.raw_segments,
        )

        # Restart menubar for saving
        start_menubar("Saving transcript...")

        # Step 3: Apply name replacements
        final_transcript = replace_speaker_names(result, confirmed_names)

        # Step 4: Save to file next to the audio
        output_path = audio_path.with_suffix(".txt")
        output_path.write_text(final_transcript, encoding="utf-8")

        print(f"\n{'='*60}")
        print(f"SAVED: {output_path}")
        print(f"Processing time: {result.processing_time_seconds:.1f}s")
        print('='*60)

    finally:
        # Always stop menu bar when done
        stop_menubar()


async def main():
    if len(sys.argv) < 2:
        print("Usage: python transcribe.py <audio_file>")
        print("No file provided. Please select an audio file.")
        sys.exit(1)

    # Process each file passed as argument
    for arg in sys.argv[1:]:
        audio_path = Path(arg).expanduser().resolve()

        if not audio_path.exists():
            print(f"Error: File not found: {audio_path}")
            continue

        if audio_path.is_dir():
            print(f"Error: Cannot process directory: {audio_path.name}")
            continue

        try:
            await process_single_file(audio_path)
        except Exception as e:
            print(f"Error processing {audio_path.name}: {str(e)}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
