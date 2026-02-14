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
    """Show a per-speaker identification dialog with Play Again/Skip/Next buttons.

    Returns:
        (button, text) where button is "Play Again", "Skip", or "Next",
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
    set dialogResult to display dialog "{message}" default answer "{default_name}" with title "{title}" buttons {{"Skip", "Play Again", "Next"}} default button "Next"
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

    # Pre-compute ranked segments for each speaker (for skip → next clip)
    ranked_segments: Dict[str, List[dict]] = {}
    for speaker in speaker_labels:
        ranked_segments[speaker] = select_ranked_segments(speaker, raw_segments)

    # Track which segment index we're on per speaker (0 = already shown)
    segment_index: Dict[str, int] = {s: 0 for s in speaker_labels}

    # Get clips dir from an existing clip (for extracting additional clips)
    clips_dir = next(iter(clips.values())).clip_path.parent

    confirmed_mappings: Dict[str, str] = {}
    sorted_labels = sorted(speaker_labels)
    total = len(sorted_labels)
    playback_proc = None

    try:
        for i, speaker in enumerate(sorted_labels):
            clip = clips.get(speaker)
            ai_guess = ai_guesses.get(speaker, "")
            quote = _get_speaker_quote(speaker, raw_segments)
            seg_duration = _get_speaker_total_duration(speaker, raw_segments)

            # Get voiceprint match info for this speaker
            vp_matches = voiceprint_matches.get(speaker, [])
            vp_best = vp_matches[0] if vp_matches else None

            # Voiceprint match takes priority over AI guess for default name
            if vp_best:
                default_name = vp_best.speaker_name
            else:
                default_name = ai_guess

            # Build dialog message
            brief_note = ""
            if seg_duration < 1.0:
                brief_note = " (brief interjections only)"

            num_available = len(ranked_segments.get(speaker, []))
            clip_label = f" (clip 1 of {num_available})" if num_available > 1 else ""

            message_parts = [f"Speaker {i + 1} of {total}: {speaker}{brief_note}"]

            # Show voiceprint match info
            if vp_best:
                confidence_pct = int(vp_best.similarity * 100)
                confidence_label = "high" if vp_best.is_strong else "moderate"
                message_parts.append(
                    f"Voice match: {vp_best.speaker_name} ({confidence_pct}% {confidence_label})"
                )

            # Show AI guess if different from voiceprint
            if ai_guess and (not vp_best or ai_guess != vp_best.speaker_name):
                message_parts.append(f"AI guess: {ai_guess}")

            message_parts.append(f'\nSample: "{quote}"')
            message_parts.append(f"Listening to audio clip...{clip_label}")
            message = "\n".join(message_parts)

            # Play clip in background
            if clip:
                playback_proc = await play_clip(clip)

            # Show dialog — loop for "Play Again" and "Skip" (try next clip)
            while True:
                button, text = show_speaker_dialog(
                    message,
                    default_name=default_name,
                    title=f"Speaker {i + 1}/{total}: {speaker}",
                )

                if button == "Play Again":
                    await stop_playback(playback_proc)
                    if clip:
                        playback_proc = await play_clip(clip)
                    continue

                elif button == "Skip":
                    await stop_playback(playback_proc)

                    # Try the next available segment for this speaker
                    segment_index[speaker] += 1
                    seg_idx = segment_index[speaker]
                    available = ranked_segments.get(speaker, [])

                    if seg_idx < len(available):
                        # Extract and play the next clip
                        next_seg = available[seg_idx]
                        new_clip = await extract_clip(
                            audio_path, speaker, next_seg, clips_dir,
                            clip_index=seg_idx,
                        )
                        if new_clip:
                            clip = new_clip
                            clips[speaker] = new_clip  # Update for cleanup + voiceprint
                            playback_proc = await play_clip(clip)

                            # Update message with new clip number
                            clip_num = seg_idx + 1
                            message_parts_updated = [
                                f"Speaker {i + 1} of {total}: {speaker}{brief_note}",
                            ]
                            if vp_best:
                                message_parts_updated.append(
                                    f"Voice match: {vp_best.speaker_name} ({confidence_pct}% {confidence_label})"
                                )
                            if ai_guess and (not vp_best or ai_guess != vp_best.speaker_name):
                                message_parts_updated.append(f"AI guess: {ai_guess}")
                            message_parts_updated.append(f'\nSample: "{quote}"')
                            message_parts_updated.append(
                                f"Listening to audio clip... (clip {clip_num} of {num_available})"
                            )
                            message = "\n".join(message_parts_updated)
                            continue
                        else:
                            # Extraction failed — fall through to "no more clips"
                            pass

                    # No more clips available — ask to keep as Unknown or name
                    no_more_button, no_more_text = show_speaker_dialog(
                        f"No more clips for {speaker}.\n\n"
                        f"Enter a name or leave empty to keep as Unknown.",
                        default_name=default_name,
                        title=f"Speaker {i + 1}/{total}: {speaker} — No more clips",
                    )
                    if no_more_text.strip():
                        confirmed_mappings[speaker] = no_more_text.strip()
                    else:
                        confirmed_mappings[speaker] = "Unknown"
                    break

                elif button == "Next":
                    await stop_playback(playback_proc)
                    name = text.strip() if text.strip() else speaker
                    confirmed_mappings[speaker] = name
                    break
                else:
                    # Cancel
                    await stop_playback(playback_proc)
                    # Fill remaining with original labels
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
