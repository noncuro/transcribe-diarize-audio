"""Interactive speaker identification through conversation.

Provides a per-speaker audio clip + AI guess hybrid interface,
with fallback to a chat-based loop when audio clips aren't available.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field
from agents import Agent, Runner, set_tracing_disabled

# Disable OpenAI Agents SDK tracing
set_tracing_disabled(True)

logger = logging.getLogger(__name__)


class SpeakerMappingItem(BaseModel):
    """A single speaker mapping."""
    speaker_label: str = Field(description="Original speaker label, e.g. SPEAKER_00")
    identified_name: str = Field(description="Identified name, or 'Unknown' if not identified")


class FinalSpeakerMappings(BaseModel):
    """Final confirmed speaker mappings."""
    mappings: List[SpeakerMappingItem] = Field(
        description="List of speaker label to name mappings"
    )
    all_identified: bool = Field(
        description="True if all speakers have been identified with names"
    )
    notes: Optional[str] = Field(
        default=None,
        description="Any notes about uncertain identifications"
    )


# --- Agents ---

SPEAKER_IDENTIFIER_INSTRUCTIONS = """You are helping identify speakers in a meeting transcript.

Your role is to have a conversation with the user to figure out who each speaker is.

**CRITICAL: Keep responses under 2000 characters total.** Your output is shown in a macOS dialog box with strict size limits. Be concise.

On your FIRST response:
1. List each speaker label with 1-2 SHORT identifying quotes each (just the key phrase, not full sentences)
2. Make your best guess for each speaker
3. Keep it scannable - use bullet points, not paragraphs

Example format:
• SPEAKER_00: "as the CEO I think..." / "when I founded this" → Likely founder/CEO
• SPEAKER_01: "our engineering team" / "the backend changes" → Engineering lead
• SPEAKER_02: Unknown - only brief interjections

On SUBSEQUENT responses:
- Process corrections briefly (e.g., "Got it: 00=Daniel, 01=Neil")
- Only show additional quotes if specifically asked
- Keep responses SHORT

The user may say things like:
- "00 is Daniel, 01 is Neil, rest correct"
- "Who is speaker 5? More quotes?"
- "Done"

Stay concise. No lengthy analysis."""

speaker_identifier_agent = Agent(
    name="Speaker Identifier",
    instructions=SPEAKER_IDENTIFIER_INSTRUCTIONS,
    model="gpt-5.2",
)

FINAL_EXTRACTION_INSTRUCTIONS = """Extract the final speaker mappings from the conversation.

Based on the conversation history, output a structured mapping of each speaker label to their identified name.
Use "Unknown" for any speakers that were not identified.
Set all_identified to true only if every speaker has a real name (not "Unknown")."""

final_mapping_agent = Agent(
    name="Final Mapping Extractor",
    instructions=FINAL_EXTRACTION_INSTRUCTIONS,
    model="gpt-5.2",
    output_type=FinalSpeakerMappings,
)

AI_GUESS_INSTRUCTIONS = """Analyze this meeting transcript and guess the real name of each speaker.

Look for:
- Self-introductions ("I'm Daniel", "This is Sarah")
- Others addressing them by name ("Thanks Daniel", "Sarah mentioned")
- Role/context clues (interviewer vs candidate, manager vs report)

For each speaker label, provide your best guess name. Use "Unknown" only if there are truly no clues.
Set all_identified based on whether every speaker has a real name guess."""

ai_guess_agent = Agent(
    name="Speaker Name Guesser",
    instructions=AI_GUESS_INSTRUCTIONS,
    model="gpt-5.2",
    output_type=FinalSpeakerMappings,
)

# AppleScript dialog character limit (with buffer for safety)
DIALOG_CHAR_LIMIT = 2000
DIALOG_CHAR_LIMIT_WITH_BUFFER = 1800


# --- Dialog helpers ---

def show_dialog(message: str, default_text: str = "", title: str = "Speaker Identification") -> Optional[str]:
    """Show an AppleScript dialog and return user input, or None if cancelled.

    Returns:
        User text (prefixed with "DONE:" if Done was clicked), or None if cancelled.
    """
    import subprocess

    if len(message) > DIALOG_CHAR_LIMIT:
        logging.warning(f"Dialog message too long ({len(message)} chars, limit {DIALOG_CHAR_LIMIT}). Truncating.")
        message = message[:DIALOG_CHAR_LIMIT_WITH_BUFFER] + "\n\n[TRUNCATED - response too long]"

    message = message.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    default_text = default_text.replace("\\", "\\\\").replace('"', '\\"')
    title = title.replace("\\", "\\\\").replace('"', '\\"')

    script = f'''
    set dialogResult to display dialog "{message}" default answer "{default_text}" with title "{title}" buttons {{"Cancel", "Done", "Continue"}} default button "Continue"
    set buttonPressed to button returned of dialogResult
    set textEntered to text returned of dialogResult
    return buttonPressed & "|||" & textEntered
    '''

    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
        )
        output = result.stdout.strip()
        if "|||" in output:
            button, text = output.split("|||", 1)
            if button == "Cancel":
                return None
            return ("DONE:" + text) if button == "Done" else text
        return None
    except Exception as e:
        logging.error(f"Dialog error: {e}")
        return None


def show_speaker_dialog(
    message: str,
    default_name: str = "",
    title: str = "Identify Speaker",
) -> Tuple[str, str]:
    """Show a per-speaker identification dialog with clip navigation and confirm.

    Buttons:
        ◀ Prev — navigate to previous clip
        Next ▶ — navigate to next clip
        Confirm — accept the name (empty = Unknown)

    Returns:
        (button, text) where button is "◀ Prev", "Next ▶", or "Confirm",
        and text is the content of the text field.
        Returns ("Cancel", "") if dialog was cancelled or errored.
    """
    import subprocess

    if len(message) > DIALOG_CHAR_LIMIT:
        message = message[:DIALOG_CHAR_LIMIT_WITH_BUFFER] + "\n\n[TRUNCATED]"

    message = message.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    default_name = default_name.replace("\\", "\\\\").replace('"', '\\"')
    title = title.replace("\\", "\\\\").replace('"', '\\"')

    script = f'''
    set dialogResult to display dialog "{message}" default answer "{default_name}" with title "{title}" buttons {{"◀ Prev", "Next ▶", "Confirm"}} default button "Confirm"
    set buttonPressed to button returned of dialogResult
    set textEntered to text returned of dialogResult
    return buttonPressed & "|||" & textEntered
    '''

    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
        )
        output = result.stdout.strip()
        if "|||" in output:
            button, text = output.split("|||", 1)
            return (button, text)
        return ("Cancel", "")
    except Exception as e:
        logging.error(f"Speaker dialog error: {e}")
        return ("Cancel", "")


def show_summary_dialog(summary_text: str) -> Optional[str]:
    """Show a summary dialog with all mappings. Returns edited text or None if OK."""
    import subprocess

    summary_text_escaped = summary_text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

    script = f'''
    set dialogResult to display dialog "{summary_text_escaped}" default answer "" with title "Speaker Identification - Summary" buttons {{"Edit", "OK"}} default button "OK"
    set buttonPressed to button returned of dialogResult
    set textEntered to text returned of dialogResult
    return buttonPressed & "|||" & textEntered
    '''

    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
        )
        output = result.stdout.strip()
        if "|||" in output:
            button, text = output.split("|||", 1)
            if button == "Edit" and text.strip():
                return text.strip()
        return None
    except Exception as e:
        logging.error(f"Summary dialog error: {e}")
        return None


def _get_speaker_quote(speaker: str, raw_segments: List[dict], max_chars: int = 120) -> str:
    """Get a short representative quote from a speaker's segments."""
    for seg in raw_segments:
        if seg["speaker"] != speaker:
            continue
        words = [w["word"] for w in seg["words"]]
        text = " ".join(words)
        if len(text) >= 20:  # Skip very short segments
            if len(text) > max_chars:
                return text[:max_chars] + "..."
            return text
    # Fallback: concatenate whatever we have
    all_words = []
    for seg in raw_segments:
        if seg["speaker"] == speaker:
            all_words.extend(w["word"] for w in seg["words"])
    text = " ".join(all_words)
    if len(text) > max_chars:
        return text[:max_chars] + "..."
    return text if text else "(no speech detected)"


# --- Main identification flows ---

async def run_interactive_identification(
    transcript_text: str,
    speaker_labels: List[str],
    *,
    audio_path: Optional[Path] = None,
    raw_segments: Optional[List[dict]] = None,
) -> Dict[str, str]:
    """Run interactive speaker identification.

    When audio_path and raw_segments are provided, uses per-speaker audio clip
    playback with AI name guesses. Otherwise falls back to the conversation loop.

    Args:
        transcript_text: The merged transcript with speaker labels
        speaker_labels: List of unique speaker labels found
        audio_path: Path to the original audio file (optional)
        raw_segments: Merged segments with start/end times (optional)

    Returns:
        Mapping of speaker labels to identified names
    """
    # Try the audio clip flow if we have what we need
    if audio_path and raw_segments and len(speaker_labels) > 1:
        try:
            return await _run_audio_clip_identification(
                transcript_text, speaker_labels, audio_path, raw_segments
            )
        except Exception as e:
            logger.warning(f"Audio clip identification failed, falling back to conversation: {e}")

    # Single speaker — just ask for the name
    if len(speaker_labels) == 1:
        return await _run_single_speaker_identification(speaker_labels[0], raw_segments)

    # Fallback: original conversation loop
    return await _run_conversation_identification(transcript_text, speaker_labels)


async def _run_single_speaker_identification(
    speaker_label: str,
    raw_segments: Optional[List[dict]] = None,
) -> Dict[str, str]:
    """Simple flow for a single speaker — just ask for their name."""
    quote = ""
    if raw_segments:
        quote = _get_speaker_quote(speaker_label, raw_segments)

    message = f"Only one speaker detected.\n\nSample: \"{quote}\"\n\nEnter the speaker's name:"
    button, name = show_speaker_dialog(message, default_name="", title="Single Speaker")

    if button == "Cancel" or not name.strip():
        return {speaker_label: speaker_label}
    return {speaker_label: name.strip()}


def _format_speech_time(seconds: float) -> str:
    """Format seconds as m:ss."""
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def _get_total_audio_duration(raw_segments: List[dict]) -> float:
    """Estimate total audio duration from segment end times."""
    if not raw_segments:
        return 0.0
    return max(seg["end"] for seg in raw_segments)


def _build_speaker_message(
    speaker: str,
    speaker_num: int,
    total_speakers: int,
    clip_num: int,
    num_clips: int,
    speech_seconds: float,
    audio_duration: float,
    vp_best,
    ai_guess: str,
    quote: str,
) -> str:
    """Build the dialog message for a speaker identification dialog."""
    brief_note = ""
    if speech_seconds < 1.0:
        brief_note = " (brief interjections only)"

    speech_time = _format_speech_time(speech_seconds)
    speech_pct = int(speech_seconds / audio_duration * 100) if audio_duration > 0 else 0

    parts = [f"Speaker {speaker_num} of {total_speakers}: {speaker}{brief_note}"]
    parts.append(f"Speech: {speech_time} ({speech_pct}% of audio)")

    if vp_best:
        confidence_pct = int(vp_best.similarity * 100)
        confidence_label = "high" if vp_best.is_strong else "moderate"
        parts.append(f"Voice match: {vp_best.speaker_name} ({confidence_pct}% {confidence_label})")

    if ai_guess and (not vp_best or ai_guess != vp_best.speaker_name):
        parts.append(f"AI guess: {ai_guess}")

    parts.append(f'\nSample: "{quote}"')
    clip_info = f"clip {clip_num} of {num_clips}" if num_clips > 1 else "1 clip available"
    parts.append(f"Playing {clip_info}...")
    parts.append("Enter name or leave empty for Unknown")

    return "\n".join(parts)


async def _run_audio_clip_identification(
    transcript_text: str,
    speaker_labels: List[str],
    audio_path: Path,
    raw_segments: List[dict],
) -> Dict[str, str]:
    """Per-speaker audio clip playback with AI guess hybrid flow."""
    from audio_clips import (
        extract_all_clips, extract_clip, select_ranked_segments,
        play_clip, stop_playback, cleanup_clips,
    )

    print("\nIdentifying speakers with audio clips + AI analysis...")

    # Run AI guessing and clip extraction concurrently
    ai_guesses_task = _get_ai_guesses(transcript_text, speaker_labels)
    clips_task = extract_all_clips(audio_path, raw_segments, speaker_labels)

    ai_guesses, clips = await asyncio.gather(ai_guesses_task, clips_task)

    if not clips:
        logger.warning("No clips extracted, falling back to conversation")
        raise RuntimeError("No audio clips could be extracted")

    # Run voiceprint matching against stored prints (needs clip .wav files)
    voiceprint_matches = await _get_voiceprint_matches(clips)

    # Pre-compute ranked segments and speech stats per speaker
    ranked_segments: Dict[str, List[dict]] = {}
    for speaker in speaker_labels:
        ranked_segments[speaker] = select_ranked_segments(speaker, raw_segments)

    audio_duration = _get_total_audio_duration(raw_segments)

    # Cache of extracted clips: speaker -> {clip_index -> SpeakerClip}
    clip_cache: Dict[str, Dict[int, "SpeakerClip"]] = {}
    clips_dir = next(iter(clips.values())).clip_path.parent
    for speaker, clip in clips.items():
        clip_cache[speaker] = {0: clip}

    confirmed_mappings: Dict[str, str] = {}
    sorted_labels = sorted(speaker_labels)
    total = len(sorted_labels)
    playback_proc = None

    try:
        for i, speaker in enumerate(sorted_labels):
            ai_guess = ai_guesses.get(speaker, "")
            quote = _get_speaker_quote(speaker, raw_segments)
            speech_secs = _get_speaker_total_duration(speaker, raw_segments)
            num_clips = len(ranked_segments.get(speaker, []))

            vp_matches = voiceprint_matches.get(speaker, [])
            vp_best = vp_matches[0] if vp_matches else None

            default_name = vp_best.speaker_name if vp_best else ai_guess

            # Current clip index for this speaker
            cur_idx = 0
            clip = clip_cache.get(speaker, {}).get(0)

            message = _build_speaker_message(
                speaker, i + 1, total, 1, num_clips,
                speech_secs, audio_duration, vp_best, ai_guess, quote,
            )

            if clip:
                playback_proc = await play_clip(clip)

            # Dialog loop — navigate clips with ◀ Prev / Next ▶, confirm to accept
            while True:
                button, text = show_speaker_dialog(
                    message,
                    default_name=default_name,
                    title=f"Speaker {i + 1}/{total}: {speaker}",
                )

                if button in ("◀ Prev", "Next ▶"):
                    await stop_playback(playback_proc)

                    # Calculate new index (clamp to valid range)
                    if button == "Next ▶":
                        new_idx = min(cur_idx + 1, num_clips - 1)
                    else:
                        new_idx = max(cur_idx - 1, 0)

                    if new_idx == cur_idx:
                        # At boundary — replay current clip
                        if clip:
                            playback_proc = await play_clip(clip)
                        continue

                    cur_idx = new_idx

                    # Lazily extract clip if not cached
                    speaker_cache = clip_cache.setdefault(speaker, {})
                    if cur_idx not in speaker_cache:
                        seg = ranked_segments[speaker][cur_idx]
                        new_clip = await extract_clip(
                            audio_path, speaker, seg, clips_dir,
                            clip_index=cur_idx,
                        )
                        if new_clip:
                            speaker_cache[cur_idx] = new_clip
                        else:
                            # Extraction failed — replay current
                            if clip:
                                playback_proc = await play_clip(clip)
                            continue

                    clip = speaker_cache[cur_idx]
                    clips[speaker] = clip  # Keep latest for voiceprint saving
                    playback_proc = await play_clip(clip)

                    # Preserve any name the user typed so far
                    if text.strip():
                        default_name = text.strip()

                    message = _build_speaker_message(
                        speaker, i + 1, total, cur_idx + 1, num_clips,
                        speech_secs, audio_duration, vp_best, ai_guess, quote,
                    )
                    continue

                elif button == "Confirm":
                    await stop_playback(playback_proc)
                    name = text.strip() if text.strip() else "Unknown"
                    confirmed_mappings[speaker] = name
                    break

                else:
                    # Cancel (Escape / window close)
                    await stop_playback(playback_proc)
                    for remaining in sorted_labels[i:]:
                        if remaining not in confirmed_mappings:
                            confirmed_mappings[remaining] = ai_guesses.get(remaining, remaining)
                    return confirmed_mappings

        # Show summary
        summary_lines = ["Speaker Identification Summary:", ""]
        for speaker in sorted_labels:
            name = confirmed_mappings.get(speaker, speaker)
            summary_lines.append(f"  {speaker} → {name}")

        summary_text = "\n".join(summary_lines)
        print("\n" + summary_text)

        edit_input = show_summary_dialog(
            summary_text + "\n\nClick OK to confirm, or Edit to make corrections.\n"
            "Edit format: 00=Name, 01=Name"
        )

        if edit_input:
            _apply_edit_corrections(edit_input, confirmed_mappings, speaker_labels)

        # Save voiceprint embeddings for confirmed speakers (before clip cleanup)
        await _save_voiceprint_embeddings(clips, confirmed_mappings)

    finally:
        await stop_playback(playback_proc)
        cleanup_clips(clips)

    return confirmed_mappings


async def _get_voiceprint_matches(
    clips: Dict[str, "SpeakerClip"],
) -> Dict[str, List]:
    """Run voiceprint matching in a thread executor (torch is blocking)."""
    try:
        from voiceprints import is_available, match_clips

        if not is_available():
            return {}

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, match_clips, clips)
    except ImportError:
        return {}
    except Exception as e:
        logger.warning(f"Voiceprint matching failed: {e}")
        return {}


async def _save_voiceprint_embeddings(
    clips: Dict[str, "SpeakerClip"],
    confirmed_names: Dict[str, str],
) -> None:
    """Save voiceprint embeddings for confirmed speakers in a thread executor."""
    try:
        from voiceprints import is_available, save_confirmed_embeddings

        if not is_available():
            return

        loop = asyncio.get_event_loop()
        saved = await loop.run_in_executor(
            None, save_confirmed_embeddings, clips, confirmed_names
        )
        if saved:
            print(f"  Saved {saved} voiceprint(s) for future recognition")
    except ImportError:
        pass
    except Exception as e:
        logger.warning(f"Failed to save voiceprints: {e}")


async def _get_ai_guesses(
    transcript_text: str,
    speaker_labels: List[str],
) -> Dict[str, str]:
    """Run AI agent to guess speaker names from transcript context."""
    prompt = f"""Here's a meeting transcript with {len(speaker_labels)} speakers.

Speaker labels: {', '.join(sorted(speaker_labels))}

TRANSCRIPT:
{transcript_text}

Guess who each speaker is based on context clues in the transcript."""

    try:
        result = await Runner.run(ai_guess_agent, prompt)
        output: FinalSpeakerMappings = result.final_output
        guesses = {}
        for item in output.mappings:
            if item.identified_name and item.identified_name.lower() != "unknown":
                guesses[item.speaker_label] = item.identified_name
        return guesses
    except Exception as e:
        logger.warning(f"AI guess failed: {e}")
        return {}


def _get_speaker_total_duration(speaker: str, raw_segments: List[dict]) -> float:
    """Get total speech duration for a speaker in seconds."""
    total = 0.0
    for seg in raw_segments:
        if seg["speaker"] == speaker:
            total += seg["end"] - seg["start"]
    return total


def _apply_edit_corrections(
    edit_input: str,
    mappings: Dict[str, str],
    speaker_labels: List[str],
) -> None:
    """Parse edit corrections like '00=Daniel, 01=Neil' and apply to mappings."""
    for part in edit_input.split(","):
        part = part.strip()
        if "=" not in part:
            continue
        label_part, name = part.split("=", 1)
        label_part = label_part.strip()
        name = name.strip()
        if not name:
            continue

        # Match against speaker labels (handle "00" matching "SPEAKER_00")
        matched = None
        for sl in speaker_labels:
            if sl == label_part or sl.endswith(f"_{label_part}"):
                matched = sl
                break

        if matched:
            mappings[matched] = name


# --- Fallback: conversation loop (original implementation) ---

async def _run_conversation_identification(
    transcript_text: str,
    speaker_labels: List[str],
) -> Dict[str, str]:
    """Original conversation-based identification loop (fallback)."""
    initial_prompt = f"""Here's a meeting transcript with {len(speaker_labels)} speakers to identify.

Speaker labels found: {', '.join(sorted(speaker_labels))}

TRANSCRIPT:
{transcript_text}

---

Please analyze this transcript and help me identify who each speaker is. Start by listing key quotes from each speaker that might help identify them, along with your best guesses."""

    confirmed_mappings: Dict[str, str] = {label: label for label in speaker_labels}

    print("\nAnalyzing transcript to identify speakers...")

    result = await Runner.run(speaker_identifier_agent, initial_prompt)
    ai_response = str(result.final_output)
    print(ai_response)

    conversation_history = [
        {"role": "user", "content": initial_prompt},
        {"role": "assistant", "content": ai_response},
    ]

    while True:
        if len(ai_response) > DIALOG_CHAR_LIMIT:
            print(f"WARNING: AI response too long ({len(ai_response)} chars, limit {DIALOG_CHAR_LIMIT}). Will be truncated in dialog.")

        user_input = show_dialog(
            message=ai_response + "\n\nEnter corrections (e.g. '02=Daniel, 03=Neil') or click Done when finished:",
            default_text="",
            title=f"Speaker Identification ({len(speaker_labels)} speakers)"
        )

        if user_input is None:
            print("Cancelled by user")
            break

        is_done = user_input.startswith("DONE:")
        if is_done:
            user_input = user_input[5:]

        if user_input.strip():
            conversation_history.append({"role": "user", "content": user_input})

            if not is_done:
                result = await Runner.run(speaker_identifier_agent, conversation_history)
                ai_response = str(result.final_output)
                print("\n" + ai_response)
                conversation_history.append({"role": "assistant", "content": ai_response})

        if is_done or not user_input.strip():
            extraction_prompt = f"""Based on this conversation about identifying speakers, extract the final mappings.

Speaker labels in transcript: {', '.join(sorted(speaker_labels))}

Conversation:
{format_conversation_for_extraction(conversation_history)}

Extract the confirmed speaker identities."""

            result = await Runner.run(final_mapping_agent, extraction_prompt)
            final_output: FinalSpeakerMappings = result.final_output

            for item in final_output.mappings:
                if item.identified_name and item.identified_name.lower() != 'unknown':
                    confirmed_mappings[item.speaker_label] = item.identified_name

            summary_lines = ["FINAL SPEAKER MAPPINGS:", ""]
            for item in final_output.mappings:
                status = "✓" if item.identified_name.lower() != 'unknown' else "?"
                summary_lines.append(f"  {status} {item.speaker_label} -> {item.identified_name}")
                print(f"  {status} {item.speaker_label} -> {item.identified_name}")

            if final_output.notes:
                summary_lines.append(f"\nNotes: {final_output.notes}")

            import subprocess
            summary_text = "\n".join(summary_lines).replace('"', '\\"').replace("\n", "\\n")
            subprocess.run(["osascript", "-e", f'display dialog "{summary_text}" with title "Speaker Identification Complete" buttons {{"OK"}} default button "OK"'], capture_output=True)
            break

    return confirmed_mappings


def format_conversation_for_extraction(history: List[dict]) -> str:
    """Format conversation history for the extraction agent."""
    lines = []
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        content = msg["content"]
        if len(content) > 2000:
            content = content[:2000] + "..."
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)
