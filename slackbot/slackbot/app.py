"""FastAPI + Slack Bolt async app.

Event handlers for reaction_added, app_mention, and message.
Slash command for /transcribe-settings.
Background task dispatch for the transcription pipeline.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from fastapi import FastAPI, Request
from slack_bolt.async_app import AsyncApp
from slack_bolt.adapter.fastapi.async_handler import AsyncSlackRequestHandler

from slackbot.config import settings, is_audio_file, bootstrap

# Bootstrap env vars and sys.path BEFORE any parent imports
bootstrap()

logger = logging.getLogger(__name__)

# Hold references to background tasks to prevent garbage collection
_background_tasks: set = set()

# Slack Bolt async app
slack_app = AsyncApp(
    token=settings.slack_bot_token,
    signing_secret=settings.slack_signing_secret,
)

# FastAPI app for HTTP mode
fastapi_app = FastAPI(title="Transcribe Slackbot")
slack_handler = AsyncSlackRequestHandler(slack_app)


@fastapi_app.post("/slack/events")
async def slack_events(req: Request):
    return await slack_handler.handle(req)


@fastapi_app.get("/health")
async def health():
    return {"status": "ok"}


# --- Register settings modal handlers ---

from slackbot.settings_modal import register_handlers
register_handlers(slack_app)


# --- Event handlers ---


@slack_app.event("reaction_added")
async def handle_reaction_added(event, client):
    """Trigger pipeline when someone reacts with the trigger emoji on an audio file."""
    if event.get("reaction") != settings.trigger_emoji:
        return

    channel = event["item"]["channel"]
    message_ts = event["item"]["ts"]
    user_id = event.get("user", "")

    await _process_message_if_audio(client, channel, message_ts, user_id=user_id)


@slack_app.event("app_mention")
async def handle_app_mention(event, client):
    """Trigger pipeline when someone @mentions the bot in a thread with an audio file."""
    channel = event["channel"]
    user_id = event.get("user", "")

    # Check if the mention is in a thread — look at the parent message
    thread_ts = event.get("thread_ts")
    message_ts = thread_ts or event["ts"]

    await _process_message_if_audio(client, channel, message_ts, user_id=user_id)


@slack_app.event({"type": "message", "subtype": "file_share"})
async def handle_file_share(event, client):
    """Auto-process audio files sent as DMs to the bot."""
    if event.get("bot_id"):
        return

    channel_type = event.get("channel_type", "")
    if channel_type != "im":
        return  # Only auto-process in DMs; channels use emoji/mention triggers

    # Check if any attached files are audio
    files = event.get("files", [])
    has_audio = any(is_audio_file(f) for f in files)
    if not has_audio:
        return

    user_id = event.get("user", "")
    await _process_message_if_audio(client, event["channel"], event["ts"], user_id=user_id)


@slack_app.event("message")
async def handle_message(event, client):
    """Handle thread replies for speaker corrections, type overrides, and DM audio files."""
    # Ignore bot's own messages and subtype events (file_share handled above)
    if event.get("bot_id"):
        return
    if event.get("subtype"):
        return

    channel = event["channel"]
    text = event.get("text", "")
    thread_ts = event.get("thread_ts")
    user_id = event.get("user", "")

    # Thread reply: check for pending corrections, type overrides, or completed results
    if thread_ts and text.strip():
        from slackbot.task_store import store

        # Check for pending correction first (pipeline paused for unknown speakers)
        pending = store.get_pending(channel, thread_ts)
        if pending:
            task = asyncio.create_task(
                _handle_pending_correction(
                    client, channel, thread_ts, text, event["ts"], user_id,
                )
            )
            _background_tasks.add(task)
            task.add_done_callback(_background_tasks.discard)
            return

        # Check for post-completion corrections or type overrides
        result = store.get(channel, thread_ts)
        if result:
            task = asyncio.create_task(
                _handle_thread_reply(
                    client, channel, thread_ts, text, event["ts"], user_id,
                )
            )
            _background_tasks.add(task)
            task.add_done_callback(_background_tasks.discard)
            return

    # Auto-process audio files in DMs (no emoji/mention trigger needed)
    channel_type = event.get("channel_type", "")
    if channel_type == "im":
        files = event.get("files", [])
        has_audio = any(is_audio_file(f) for f in files)
        if has_audio:
            await _process_message_if_audio(client, channel, event["ts"], user_id=user_id)


# --- Correction and override handlers ---


async def _handle_pending_correction(client, channel, thread_ts, text, reply_ts, user_id):
    """Parse natural language corrections and resume the pipeline."""
    from slackbot.task_store import store
    from slackbot.pipeline import parse_corrections_natural, continue_after_corrections
    from slackbot.slack_messages import post_error
    from slackbot.slack_users import resolve_display_name, resolve_mentions

    pending = store.get_pending(channel, thread_ts)
    if not pending:
        return

    try:
        # Resolve <@U12345> mentions to display names and the corrector's own name
        resolved_text = await resolve_mentions(client, text)
        display_name = await resolve_display_name(client, user_id) if user_id else ""

        parsed = await parse_corrections_natural(
            resolved_text, pending.speaker_mappings, pending.match_info,
            user_display_name=display_name or "",
        )

        if not parsed.is_correction or not parsed.corrections:
            logger.debug(f"Message not recognized as correction: {text[:100]}")
            return

        logger.info(f"Parsed corrections: {parsed.corrections}")
        await continue_after_corrections(
            client, channel, thread_ts, parsed.corrections, reply_ts,
        )

    except Exception as e:
        logger.exception(f"Failed to handle pending correction: {e}")
        await post_error(client, channel, thread_ts, str(e))


async def _handle_thread_reply(client, channel, thread_ts, text, reply_ts, user_id):
    """Handle a thread reply on a completed result — could be correction or type override."""
    from slackbot.task_store import store
    from slackbot.pipeline import (
        parse_corrections_natural, parse_type_override,
        handle_post_correction, handle_type_override,
    )
    from slackbot.preferences import load_preferences
    from slackbot.slack_messages import post_error
    from slackbot.slack_users import resolve_display_name, resolve_mentions

    result = store.get(channel, thread_ts)
    if not result:
        return

    try:
        # Resolve <@U12345> mentions to display names and the corrector's own name
        resolved_text = await resolve_mentions(client, text)
        display_name = await resolve_display_name(client, user_id) if user_id else ""

        # Try parsing as speaker correction first
        parsed = await parse_corrections_natural(
            resolved_text, result.speaker_mappings, result.match_info,
            user_display_name=display_name or "",
        )

        if parsed.is_correction and parsed.corrections:
            logger.info(f"Post-completion corrections: {parsed.corrections}")
            await handle_post_correction(
                client, channel, thread_ts, parsed.corrections, reply_ts,
            )
            return

        # Try parsing as meeting type override
        effective_user = result.user_id or user_id
        prefs = await load_preferences(effective_user) if effective_user else None
        if prefs and prefs.meeting_types:
            available_types = [
                {"id": mt.id, "name": mt.name, "detector_hint": mt.detector_hint}
                for mt in prefs.meeting_types
            ]
            override = await parse_type_override(resolved_text, available_types)

            if override.is_override and override.meeting_type_id:
                logger.info(f"Type override: {override.meeting_type_id}")
                await handle_type_override(
                    client, channel, thread_ts,
                    override.meeting_type_id, reply_ts,
                )
                return

        logger.debug(f"Thread reply not recognized as correction or override: {text[:100]}")

    except Exception as e:
        logger.exception(f"Failed to handle thread reply: {e}")
        await post_error(client, channel, thread_ts, str(e))


# --- Helpers ---


async def _process_message_if_audio(
    client, channel: str, message_ts: str, user_id: str = "",
):
    """Check if a message has an audio file and dispatch the pipeline."""
    from slackbot.task_store import store

    # Fetch the message to get file info
    try:
        result = await client.conversations_replies(
            channel=channel,
            ts=message_ts,
            limit=1,
            inclusive=True,
        )
    except Exception as e:
        logger.error(f"Failed to fetch message {message_ts}: {e}")
        return

    messages = result.get("messages", [])
    if not messages:
        return

    message = messages[0]
    files = message.get("files", [])

    # Find the first audio file
    audio_file = None
    for f in files:
        if is_audio_file(f):
            audio_file = f
            break

    if not audio_file:
        # Check if this is a thread — look at parent message's files
        thread_ts = message.get("thread_ts")
        if thread_ts and thread_ts != message_ts:
            return await _process_message_if_audio(client, channel, thread_ts, user_id=user_id)
        logger.debug(f"No audio file found in message {message_ts}")
        return

    file_id = audio_file["id"]

    # Dedup check
    if store.is_file_processed(file_id):
        logger.info(f"File {file_id} already processed, skipping")
        return
    store.mark_file_processed(file_id)

    # Use the message with the audio file as the thread parent
    thread_ts = message.get("thread_ts") or message_ts

    logger.info(
        f"Dispatching pipeline: channel={channel} thread_ts={thread_ts} "
        f"audio_msg_ts={message_ts} user_id={user_id}"
    )

    # Dispatch pipeline as background task (hold reference to prevent GC)
    from slackbot.pipeline import run_pipeline
    task = asyncio.create_task(
        _run_pipeline_safe(client, channel, thread_ts, message_ts, audio_file, user_id)
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


async def _run_pipeline_safe(client, channel, thread_ts, audio_msg_ts, file_data, user_id):
    """Wrapper with error handling for background pipeline task."""
    from slackbot.slack_messages import (
        transition_status, post_error,
        EMOJI_SEEN, EMOJI_ERROR,
    )
    from slackbot.pipeline import run_pipeline

    try:
        await run_pipeline(
            client, channel, thread_ts, audio_msg_ts, file_data, user_id=user_id,
        )
    except Exception as e:
        logger.exception(f"Pipeline failed for file {file_data.get('id')}")
        await transition_status(client, channel, audio_msg_ts, EMOJI_ERROR, EMOJI_SEEN)
        await post_error(client, channel, thread_ts, str(e))
