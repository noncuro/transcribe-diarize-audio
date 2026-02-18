"""Slack message formatting and helpers.

Handles emoji reactions for status, file uploads, and message posting.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

from slack_sdk.web.async_client import AsyncWebClient

logger = logging.getLogger(__name__)


# Status emoji progression
EMOJI_SEEN = "eyes"
EMOJI_TRANSCRIBING = "headphones"
EMOJI_WAITING = "speech_balloon"
EMOJI_GENERATING = "memo"
EMOJI_DONE = "white_check_mark"
EMOJI_ERROR = "x"


async def react(
    client: AsyncWebClient,
    channel: str,
    timestamp: str,
    emoji: str,
) -> None:
    """Add an emoji reaction to a message."""
    try:
        await client.reactions_add(channel=channel, name=emoji, timestamp=timestamp)
    except Exception as e:
        # Already reacted or other non-critical error
        logger.debug(f"Could not add reaction {emoji}: {e}")


async def unreact(
    client: AsyncWebClient,
    channel: str,
    timestamp: str,
    emoji: str,
) -> None:
    """Remove an emoji reaction from a message."""
    try:
        await client.reactions_remove(channel=channel, name=emoji, timestamp=timestamp)
    except Exception as e:
        logger.debug(f"Could not remove reaction {emoji}: {e}")


async def transition_status(
    client: AsyncWebClient,
    channel: str,
    timestamp: str,
    new_emoji: str,
    old_emoji: Optional[str] = None,
) -> None:
    """Transition from one status emoji to another."""
    if old_emoji:
        await unreact(client, channel, timestamp, old_emoji)
    await react(client, channel, timestamp, new_emoji)


async def upload_file(
    client: AsyncWebClient,
    channel: str,
    thread_ts: str,
    content: str,
    filename: str,
    title: str,
    initial_comment: Optional[str] = None,
) -> Optional[str]:
    """Upload a text file to a Slack thread. Returns the file ID."""
    logger.info(f"Uploading file {filename} to channel={channel} thread_ts={thread_ts}")
    try:
        result = await client.files_upload_v2(
            channel=channel,
            thread_ts=thread_ts,
            content=content,
            filename=filename,
            title=title,
            initial_comment=initial_comment or "",
        )
        # files_upload_v2 returns file info
        file_obj = result.get("file") or {}
        return file_obj.get("id")
    except Exception as e:
        logger.error(f"Failed to upload file {filename}: {e}")
        return None


async def upload_audio_clip(
    client: AsyncWebClient,
    channel: str,
    thread_ts: str,
    clip_path: Path,
    speaker_name: str,
    speech_info: str,
    confidence: str = "",
) -> None:
    """Upload a speaker audio clip to the thread."""
    logger.info(f"Uploading clip for {speaker_name} to channel={channel} thread_ts={thread_ts}")
    try:
        # Build comment: "🔊 *Name* — 2m 30s (voiceprint 85%)"
        comment = f"\U0001f50a *{speaker_name}* \u2014 {speech_info}"
        if confidence:
            comment += f" ({confidence})"

        await client.files_upload_v2(
            channel=channel,
            thread_ts=thread_ts,
            file=str(clip_path),
            filename=f"{speaker_name}.wav",
            title=f"{speaker_name}",
            initial_comment=comment,
        )
    except Exception as e:
        logger.error(f"Failed to upload audio clip for {speaker_name}: {e}")


async def post_notes_inline(
    client: AsyncWebClient,
    channel: str,
    thread_ts: str,
    notes_markdown: str,
) -> Optional[str]:
    """Post meeting notes as an inline message. Returns message timestamp."""
    logger.info(f"Posting notes to channel={channel} thread_ts={thread_ts}")
    try:
        result = await client.chat_postMessage(
            channel=channel,
            thread_ts=thread_ts,
            text=notes_markdown,
            unfurl_links=False,
            unfurl_media=False,
        )
        return result.get("ts")
    except Exception as e:
        logger.error(f"Failed to post notes inline: {e}")
        return None


async def post_waiting_for_corrections(
    client: AsyncWebClient,
    channel: str,
    thread_ts: str,
    mappings: Dict[str, str],
    match_info: Optional[Dict[str, str]] = None,
    unknown_labels: Optional[List[str]] = None,
) -> None:
    """Post a message asking the user to identify unknown speakers."""
    lines = []

    # Show what we identified
    identified = {k: v for k, v in mappings.items() if v != k}
    if identified:
        for label in sorted(identified.keys()):
            name = identified[label]
            info = match_info.get(label, "") if match_info else ""
            if info:
                info = f" ({info})"
            lines.append(f"\u2022 *{name}*{info}")
        lines.append("")

    # Show unknowns
    unknowns = unknown_labels or [k for k, v in mappings.items() if v == k]
    if unknowns:
        if len(unknowns) == 1:
            lines.append(
                f"I couldn't identify *{unknowns[0]}*. "
                "Could you listen to the clip above and let me know who they are?"
            )
        else:
            labels_str = ", ".join(f"*{u}*" for u in unknowns)
            lines.append(
                f"I couldn't identify {labels_str}. "
                "Could you listen to the clips above and let me know who each speaker is?"
            )

    await client.chat_postMessage(
        channel=channel,
        thread_ts=thread_ts,
        text="\n".join(lines),
        unfurl_links=False,
    )


async def post_speaker_summary(
    client: AsyncWebClient,
    channel: str,
    thread_ts: str,
    mappings: Dict[str, str],
    match_info: Optional[Dict[str, str]] = None,
) -> None:
    """Post a brief speaker summary after pipeline completes (all identified)."""
    lines = ["*Speakers identified:*"]
    for label in sorted(mappings.keys()):
        name = mappings[label]
        info = match_info.get(label, "") if match_info else ""
        if name == label:
            lines.append(f"\u2022 {label} \u2014 _unidentified_ ({info})")
        elif info:
            lines.append(f"\u2022 *{name}* ({info})")
        else:
            lines.append(f"\u2022 *{name}*")

    lines.append("\nIf any speaker names are wrong, just reply in this thread with corrections.")

    await client.chat_postMessage(
        channel=channel,
        thread_ts=thread_ts,
        text="\n".join(lines),
        unfurl_links=False,
    )


async def post_error(
    client: AsyncWebClient,
    channel: str,
    thread_ts: str,
    error_message: str,
) -> None:
    """Post an error message to the thread."""
    await client.chat_postMessage(
        channel=channel,
        thread_ts=thread_ts,
        text=f"\u274c *Processing failed*\n```{error_message[:500]}```",
    )
