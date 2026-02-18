"""Full processing pipeline: download -> transcribe -> identify -> notes -> post.

Orchestrates the entire audio processing flow and posts results to Slack.
The pipeline splits into two phases when unknown speakers are detected:
  Phase 1: Download, transcribe, diarize, speaker ID, post clips
  Phase 2: Generate notes, upload transcript + notes files
"""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional

import aiohttp
from pydantic import BaseModel, Field
from slack_sdk.web.async_client import AsyncWebClient

from slackbot.config import settings, bootstrap
from slackbot.slack_messages import (
    react, transition_status, upload_file, upload_audio_clip,
    post_notes_inline, post_waiting_for_corrections, post_speaker_summary,
    post_error,
    EMOJI_SEEN, EMOJI_TRANSCRIBING, EMOJI_WAITING,
    EMOJI_GENERATING, EMOJI_DONE, EMOJI_ERROR,
)
from slackbot.task_store import store, ProcessingResult, PendingCorrection

# Ensure bootstrap has run
bootstrap()

from standalone_transcript import (
    process_audio_to_transcript,
    replace_speaker_names,
    TranscriptResult,
)

logger = logging.getLogger(__name__)


# --- AI correction parsing ---


class SpeakerCorrections(BaseModel):
    """Parsed speaker corrections from natural language."""

    is_correction: bool = Field(
        description="True if the message contains speaker name corrections"
    )
    corrections: Dict[str, Optional[str]] = Field(
        default_factory=dict,
        description="Mapping of original speaker labels (e.g. SPEAKER_00) to corrected names. "
        "Use null/empty string for speakers the user says should be ignored or are nobody.",
    )


async def parse_corrections_natural(
    user_text: str,
    current_mappings: Dict[str, str],
    match_info: Dict[str, str],
    user_display_name: str = "",
) -> SpeakerCorrections:
    """Use AI to parse natural language speaker corrections."""
    from agents import Agent, Runner, AgentOutputSchema

    me_instruction = (
        f'- When the user says "me", "I", or "that\'s me", they are "{user_display_name}". '
        f"Use that name for the correction."
        if user_display_name
        else '- When the user says "me" or "I", they\'re likely referring to themselves but you '
        "don't know their name — set is_correction=false since you can't determine the name"
    )

    agent = Agent(
        name="Speaker Correction Parser",
        output_type=AgentOutputSchema(SpeakerCorrections, strict_json_schema=False),
        instructions=f"""You parse speaker name corrections from a user's natural language message.

Given the current speaker identifications and the user's message, determine if the message
contains speaker name corrections, and if so, extract them.

Rules:
- Map corrections to the SPEAKER_XX format labels (e.g. SPEAKER_00, SPEAKER_01)
- The user may reference speakers by number (00, 01), by their current name, or descriptively
  (e.g. "the first speaker", "the unknown one")
- They might also use the old format: "fix: 00=Daniel, 01=Sarah" — parse that too
- Return is_correction=false if the message doesn't contain speaker corrections
  (e.g. it's a comment about the notes, a question, etc.)
- Only include speakers that are being corrected in the corrections dict
- If the user says a speaker is "no one", "nobody", "skip", or "ignore", use an empty string "" for that correction
{me_instruction}""",
        model="gpt-5-mini",
    )

    lines = ["Current speaker identifications:"]
    for label in sorted(current_mappings.keys()):
        name = current_mappings[label]
        info = match_info.get(label, "")
        if name == label:
            lines.append(f"  {label}: UNIDENTIFIED ({info})")
        else:
            lines.append(f"  {label}: {name} ({info})")

    lines.append(f"\nUser's message: {user_text}")
    lines.append("\nExtract any speaker name corrections.")

    prompt = "\n".join(lines)
    result = await Runner.run(agent, prompt)
    parsed: SpeakerCorrections = result.final_output

    # Filter out null/empty corrections (e.g. "Mark is no one" → null)
    parsed.corrections = {
        k: v for k, v in parsed.corrections.items() if v
    }

    return parsed


# --- Meeting type override parsing ---


class TypeOverride(BaseModel):
    """Parsed meeting type override from natural language."""

    is_override: bool = Field(
        description="True if the message is requesting a meeting type change"
    )
    meeting_type_id: str = Field(
        default="",
        description="The meeting type ID to use (e.g. 'interview', 'standup', 'default')",
    )


async def parse_type_override(
    user_text: str,
    available_types: list[dict],
) -> TypeOverride:
    """Use AI to parse a meeting type override request from a thread reply."""
    from agents import Agent, Runner, AgentOutputSchema

    type_descriptions = "\n".join(
        f'- id="{t["id"]}", name="{t["name"]}": {t["detector_hint"]}'
        for t in available_types
    )

    agent = Agent(
        name="Type Override Parser",
        output_type=AgentOutputSchema(TypeOverride, strict_json_schema=False),
        instructions=f"""You determine if a user's message is requesting to change the meeting type
for their notes. Examples: "use interview template", "this was a standup",
"regenerate as an interview", "try the default template".

Available meeting types:
{type_descriptions}

Rules:
- Return is_override=true only if the message clearly requests a type change
- Match the user's request to the closest meeting type ID
- If the message is about speaker corrections, questions, or comments — return is_override=false""",
        model="gpt-5-mini",
    )

    result = await Runner.run(agent, f"User's message: {user_text}")
    return result.final_output


# --- Main pipeline ---


async def run_pipeline(
    client: AsyncWebClient,
    channel_id: str,
    thread_ts: str,
    audio_msg_ts: str,
    file_data: dict,
    user_id: str = "",
) -> None:
    """Full audio processing pipeline.

    Phase 1: Download, transcribe, diarize, speaker ID, post clips.
    If unknowns: pause and wait for corrections.
    If all identified: continue to Phase 2 immediately.
    """
    start_time = time.time()
    file_name = file_data.get("name", "audio")
    current_emoji = None

    try:
        # Step 1: Acknowledge
        await transition_status(client, channel_id, audio_msg_ts, EMOJI_SEEN)
        current_emoji = EMOJI_SEEN

        # Step 2: Download audio from Slack
        audio_path = await _download_slack_file(client, file_data)

        # Step 3: Transcribe + diarize
        await transition_status(client, channel_id, audio_msg_ts, EMOJI_TRANSCRIBING, EMOJI_SEEN)
        current_emoji = EMOJI_TRANSCRIBING

        transcript_result = await process_audio_to_transcript(audio_path)

        # Step 4: Headless speaker identification
        from slackbot.speaker_id import identify_speakers_headless

        speaker_id_result = await identify_speakers_headless(
            transcript_text=transcript_result.merged_text,
            speaker_labels=list(transcript_result.speaker_labels.keys()),
            audio_path=audio_path,
            raw_segments=transcript_result.raw_segments,
        )

        speaker_mappings = speaker_id_result.mappings
        match_info = speaker_id_result.match_info

        # Step 5: Post speaker audio clips to thread
        for label, clip_path in speaker_id_result.clip_paths.items():
            name = speaker_mappings.get(label, label)
            speech_secs = _get_speaker_duration(label, transcript_result.raw_segments)
            speech_info = _format_speech_time(speech_secs)
            confidence = match_info.get(label, "")
            await upload_audio_clip(
                client, channel_id, thread_ts, clip_path, name, speech_info,
                confidence=confidence,
            )

        # Step 6: Check for unknown speakers
        unknown_labels = [
            label for label, name in speaker_mappings.items()
            if name == label  # Still has raw SPEAKER_XX label
        ]

        if unknown_labels:
            # Pause pipeline — wait for user to identify speakers
            await transition_status(
                client, channel_id, audio_msg_ts, EMOJI_WAITING, EMOJI_TRANSCRIBING,
            )
            current_emoji = EMOJI_WAITING

            await post_waiting_for_corrections(
                client, channel_id, thread_ts,
                speaker_mappings, match_info, unknown_labels,
            )

            # Store partial state for resumption
            store.store_pending(PendingCorrection(
                channel_id=channel_id,
                thread_ts=thread_ts,
                audio_msg_ts=audio_msg_ts,
                file_name=file_name,
                transcript_result=transcript_result,
                speaker_id_result=speaker_id_result,
                speaker_mappings=speaker_mappings,
                match_info=match_info,
                user_id=user_id,
                audio_path=audio_path,
                unknown_labels=unknown_labels,
            ))

            logger.info(
                f"Pipeline paused for {file_name} — waiting for speaker corrections "
                f"({len(unknown_labels)} unknown)"
            )
            return  # Pipeline pauses here

        # All speakers identified — continue to Phase 2
        await _complete_pipeline(
            client, channel_id, thread_ts, audio_msg_ts, file_name,
            transcript_result, speaker_id_result, speaker_mappings, match_info,
            user_id=user_id,
            current_emoji=current_emoji, start_time=start_time,
            audio_path=audio_path,
        )

    except Exception as e:
        logger.exception(f"Pipeline failed for {file_name}")
        await transition_status(client, channel_id, audio_msg_ts, EMOJI_ERROR, current_emoji)
        await post_error(client, channel_id, thread_ts, str(e))
        raise


async def continue_after_corrections(
    client: AsyncWebClient,
    channel_id: str,
    thread_ts: str,
    corrections: Dict[str, str],
    reply_ts: str,
) -> None:
    """Resume pipeline after user provides speaker corrections."""
    pending = store.remove_pending(channel_id, thread_ts)
    if not pending:
        logger.warning(f"No pending correction found for {channel_id}:{thread_ts}")
        return

    # Apply corrections
    pending.speaker_mappings.update(corrections)

    # Acknowledge the correction
    await react(client, channel_id, reply_ts, "white_check_mark")

    try:
        await _complete_pipeline(
            client, channel_id, thread_ts, pending.audio_msg_ts, pending.file_name,
            pending.transcript_result, pending.speaker_id_result,
            pending.speaker_mappings, pending.match_info,
            user_id=pending.user_id,
            current_emoji=EMOJI_WAITING, start_time=time.time(),
            audio_path=pending.audio_path,
        )
    except Exception as e:
        logger.exception(f"Pipeline continuation failed for {pending.file_name}")
        await transition_status(
            client, channel_id, pending.audio_msg_ts, EMOJI_ERROR, EMOJI_WAITING,
        )
        await post_error(client, channel_id, thread_ts, str(e))


async def handle_post_correction(
    client: AsyncWebClient,
    channel_id: str,
    thread_ts: str,
    corrections: Dict[str, str],
    reply_ts: str,
) -> None:
    """Handle corrections after the pipeline already completed."""
    result = store.get(channel_id, thread_ts)
    if not result:
        logger.debug(f"No stored result for {channel_id}:{thread_ts}")
        return

    # Apply corrections
    result.speaker_mappings.update(corrections)

    # Acknowledge
    await react(client, channel_id, reply_ts, "white_check_mark")

    # Re-render transcript
    final_transcript = replace_speaker_names(result.transcript_result, result.speaker_mappings)

    # Load user preferences and re-generate meeting notes
    from slackbot.preferences import load_preferences
    from slackbot.notes_generator import generate_meeting_notes

    user_prefs = await load_preferences(result.user_id) if result.user_id else None

    notes_result = await generate_meeting_notes(
        transcript=final_transcript,
        audio_filename="corrected",
        user_prefs=user_prefs,
    )
    result.notes_markdown = notes_result.notes_markdown
    result.meeting_type = notes_result.meeting_type

    # Upload new transcript file
    new_transcript_file_id = await upload_file(
        client, channel_id, thread_ts,
        content=final_transcript,
        filename="corrected_transcript.txt",
        title="Transcript (corrected)",
        initial_comment="\u2705 *Transcript updated with corrected speaker names*",
    )
    result.transcript_file_id = new_transcript_file_id

    # Update inline notes message
    if result.notes_message_ts:
        try:
            await client.chat_update(
                channel=channel_id,
                ts=result.notes_message_ts,
                text=notes_result.notes_markdown,
            )
        except Exception as e:
            logger.warning(f"Failed to update notes message: {e}")
            result.notes_message_ts = await post_notes_inline(
                client, channel_id, thread_ts, notes_result.notes_markdown,
            )

    # Upload new notes file
    new_notes_file_id = await upload_file(
        client, channel_id, thread_ts,
        content=notes_result.notes_markdown,
        filename="corrected_notes.md",
        title="Meeting Notes (corrected)",
    )
    result.notes_file_id = new_notes_file_id

    # Save voiceprints for corrected speakers
    try:
        from slackbot.voiceprint_store import save_voiceprints_for_speakers
        if result.speaker_id_result:
            await save_voiceprints_for_speakers(result.speaker_id_result, corrections)
    except Exception as e:
        logger.warning(f"Failed to save voiceprints: {e}")


async def handle_type_override(
    client: AsyncWebClient,
    channel_id: str,
    thread_ts: str,
    meeting_type_id: str,
    reply_ts: str,
) -> None:
    """Re-generate notes with a different meeting type."""
    result = store.get(channel_id, thread_ts)
    if not result:
        logger.debug(f"No stored result for type override: {channel_id}:{thread_ts}")
        return

    # Acknowledge
    await react(client, channel_id, reply_ts, "white_check_mark")

    # Re-render transcript with current speaker mappings
    final_transcript = replace_speaker_names(result.transcript_result, result.speaker_mappings)

    # Load user preferences and re-generate with forced type
    from slackbot.preferences import load_preferences
    from slackbot.notes_generator import generate_meeting_notes

    user_prefs = await load_preferences(result.user_id) if result.user_id else None

    notes_result = await generate_meeting_notes(
        transcript=final_transcript,
        audio_filename="regenerated",
        user_prefs=user_prefs,
        force_meeting_type=meeting_type_id,
    )
    result.notes_markdown = notes_result.notes_markdown
    result.meeting_type = notes_result.meeting_type

    # Update inline notes message
    if result.notes_message_ts:
        try:
            await client.chat_update(
                channel=channel_id,
                ts=result.notes_message_ts,
                text=notes_result.notes_markdown,
            )
        except Exception as e:
            logger.warning(f"Failed to update notes message: {e}")
            result.notes_message_ts = await post_notes_inline(
                client, channel_id, thread_ts, notes_result.notes_markdown,
            )

    # Upload new notes file
    await upload_file(
        client, channel_id, thread_ts,
        content=notes_result.notes_markdown,
        filename="regenerated_notes.md",
        title=f"Meeting Notes (re-generated as {meeting_type_id})",
    )


# --- Phase 2: Generate notes and post results ---


async def _complete_pipeline(
    client: AsyncWebClient,
    channel_id: str,
    thread_ts: str,
    audio_msg_ts: str,
    file_name: str,
    transcript_result,
    speaker_id_result,
    speaker_mappings: Dict[str, str],
    match_info: Dict[str, str],
    user_id: str = "",
    current_emoji: Optional[str] = None,
    start_time: Optional[float] = None,
    audio_path: Optional[Path] = None,
) -> None:
    """Phase 2: Apply names, generate notes, upload files, post results."""
    if start_time is None:
        start_time = time.time()

    # Apply speaker names to transcript
    final_transcript = replace_speaker_names(transcript_result, speaker_mappings)

    # Load user preferences
    from slackbot.preferences import load_preferences

    user_prefs = await load_preferences(user_id) if user_id else None

    # Generate meeting notes
    await transition_status(client, channel_id, audio_msg_ts, EMOJI_GENERATING, current_emoji)

    from slackbot.notes_generator import generate_meeting_notes

    notes_result = await generate_meeting_notes(
        transcript=final_transcript,
        audio_filename=file_name,
        user_prefs=user_prefs,
    )

    # Upload transcript as .txt file
    transcript_file_id = await upload_file(
        client, channel_id, thread_ts,
        content=final_transcript,
        filename=Path(file_name).stem + "_transcript.txt",
        title="Transcript",
        initial_comment="\U0001f4c4 *Transcript*",
    )

    # Post meeting notes inline + as .md file
    notes_message_ts = await post_notes_inline(
        client, channel_id, thread_ts, notes_result.notes_markdown,
    )

    notes_file_id = await upload_file(
        client, channel_id, thread_ts,
        content=notes_result.notes_markdown,
        filename=Path(file_name).stem + "_notes.md",
        title="Meeting Notes",
    )

    # Brief note about corrections
    await post_speaker_summary(client, channel_id, thread_ts, speaker_mappings, match_info)

    # Done!
    elapsed = time.time() - start_time
    await transition_status(client, channel_id, audio_msg_ts, EMOJI_DONE, EMOJI_GENERATING)

    logger.info(f"Pipeline complete for {file_name} in {elapsed:.1f}s")

    # Save voiceprints for identified speakers (before clip cleanup)
    try:
        from slackbot.voiceprint_store import save_voiceprints_for_speakers
        await save_voiceprints_for_speakers(speaker_id_result, speaker_mappings)
    except Exception as e:
        logger.warning(f"Failed to save voiceprints: {e}")

    # Store result for post-completion corrections and type overrides
    store.store(ProcessingResult(
        channel_id=channel_id,
        thread_ts=thread_ts,
        audio_msg_ts=audio_msg_ts,
        transcript_result=transcript_result,
        speaker_mappings=speaker_mappings,
        match_info=match_info,
        notes_markdown=notes_result.notes_markdown,
        speaker_id_result=speaker_id_result,
        user_id=user_id,
        meeting_type=notes_result.meeting_type,
        transcript_file_id=transcript_file_id,
        notes_file_id=notes_file_id,
        notes_message_ts=notes_message_ts,
    ))

    # Cleanup temp audio file
    if audio_path and audio_path.exists():
        audio_path.unlink(missing_ok=True)


# --- Helpers ---


async def _download_slack_file(client: AsyncWebClient, file_data: dict) -> Path:
    """Download a file from Slack to a temp path."""
    url = file_data.get("url_private_download") or file_data.get("url_private")
    if not url:
        raise RuntimeError("No download URL available for file")

    name = file_data.get("name", "audio.m4a")
    suffix = Path(name).suffix or ".m4a"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, prefix="slackbot_", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()

    async with aiohttp.ClientSession() as session:
        headers = {"Authorization": f"Bearer {settings.slack_bot_token}"}
        async with session.get(url, headers=headers) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Failed to download file: HTTP {resp.status}")
            with open(tmp_path, "wb") as f:
                async for chunk in resp.content.iter_chunked(8192):
                    f.write(chunk)

    logger.info(f"Downloaded {name} to {tmp_path} ({tmp_path.stat().st_size} bytes)")
    return tmp_path


def _get_speaker_duration(speaker: str, raw_segments: list[dict]) -> float:
    """Get total speech duration for a speaker in seconds."""
    total = 0.0
    for seg in raw_segments:
        if seg["speaker"] == speaker:
            total += seg["end"] - seg["start"]
    return total


def _format_speech_time(seconds: float) -> str:
    """Format seconds as a human-readable duration."""
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s:02d}s"
