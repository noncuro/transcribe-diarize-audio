"""/transcribe-settings slash command and multi-view modal flow.

Main view: shows personal context summary + meeting types list.
Edit Personal Context view: textarea for editing.
Add/Edit Meeting Type view: name, detection hint, prompt template.
"""

from __future__ import annotations

import logging
import re

from slack_bolt.async_app import AsyncApp

from slackbot.preferences import (
    load_preferences, save_preferences, MeetingType, UserPreferences,
)

logger = logging.getLogger(__name__)

# View callback IDs
VIEW_EDIT_CONTEXT = "settings_edit_context_view"
VIEW_EDIT_TYPE = "settings_edit_type_view"

# Action IDs
ACTION_EDIT_CONTEXT = "settings_edit_context"
ACTION_ADD_TYPE = "settings_add_type"


def register_handlers(app: AsyncApp) -> None:
    """Register all slash command, action, and view handlers."""

    # --- Slash command ---

    @app.command("/transcribe-settings")
    async def handle_settings_command(ack, command, client):
        await ack()
        user_id = command["user_id"]
        prefs = await load_preferences(user_id)
        await client.views_open(
            trigger_id=command["trigger_id"],
            view=_build_main_view(prefs),
        )

    # --- Button actions ---

    @app.action(ACTION_EDIT_CONTEXT)
    async def handle_edit_context(ack, body, client):
        await ack()
        user_id = body["user"]["id"]
        prefs = await load_preferences(user_id)
        await client.views_push(
            trigger_id=body["trigger_id"],
            view=_build_edit_context_view(prefs),
        )

    @app.action(ACTION_ADD_TYPE)
    async def handle_add_type(ack, body, client):
        await ack()
        await client.views_push(
            trigger_id=body["trigger_id"],
            view=_build_edit_type_view(meeting_type=None),
        )

    # --- Overflow menu (edit/delete meeting type) ---

    @app.action(re.compile(r"^settings_overflow_"))
    async def handle_type_overflow(ack, body, client):
        await ack()
        user_id = body["user"]["id"]
        action = body["actions"][0]
        selected = action.get("selected_option", {}).get("value", "")

        if not selected:
            return

        if selected.startswith("edit:"):
            type_id = selected[5:]
            prefs = await load_preferences(user_id)
            mt = next((t for t in prefs.meeting_types if t.id == type_id), None)
            if mt:
                await client.views_push(
                    trigger_id=body["trigger_id"],
                    view=_build_edit_type_view(meeting_type=mt),
                )

        elif selected.startswith("delete:"):
            type_id = selected[7:]
            prefs = await load_preferences(user_id)
            prefs.meeting_types = [t for t in prefs.meeting_types if t.id != type_id]
            await save_preferences(prefs)

            root_view_id = body["view"].get("root_view_id") or body["view"]["id"]
            await client.views_update(
                view_id=root_view_id,
                view=_build_main_view(prefs),
            )

    # --- View submissions ---

    @app.view(VIEW_EDIT_CONTEXT)
    async def handle_edit_context_submit(ack, body, view, client):
        user_id = body["user"]["id"]
        values = view["state"]["values"]
        personal_context = values["context_block"]["context_input"]["value"] or ""

        prefs = await load_preferences(user_id)
        prefs.personal_context = personal_context
        await save_preferences(prefs)

        await ack(response_action="clear")

        try:
            root_id = view.get("root_view_id") or body["view"].get("root_view_id")
            if root_id:
                await client.views_update(
                    view_id=root_id,
                    view=_build_main_view(prefs),
                )
        except Exception:
            pass  # Root view may have been closed

    @app.view(VIEW_EDIT_TYPE)
    async def handle_edit_type_submit(ack, body, view, client):
        user_id = body["user"]["id"]
        values = view["state"]["values"]

        type_name = values["type_name_block"]["type_name_input"]["value"] or ""
        detector_hint = values["type_hint_block"]["type_hint_input"]["value"] or ""
        prompt = values["type_prompt_block"]["type_prompt_input"]["value"] or ""

        existing_id = view.get("private_metadata", "")

        if not type_name.strip():
            await ack(response_action="errors", errors={
                "type_name_block": "Name is required",
            })
            return

        prefs = await load_preferences(user_id)

        if existing_id:
            for mt in prefs.meeting_types:
                if mt.id == existing_id:
                    mt.name = type_name.strip()
                    mt.detector_hint = detector_hint.strip()
                    mt.prompt = prompt.strip()
                    break
        else:
            type_id = type_name.strip().lower().replace(" ", "_")
            existing_ids = {t.id for t in prefs.meeting_types}
            base_id = type_id
            counter = 2
            while type_id in existing_ids:
                type_id = f"{base_id}_{counter}"
                counter += 1

            prefs.meeting_types.append(MeetingType(
                id=type_id,
                name=type_name.strip(),
                detector_hint=detector_hint.strip(),
                prompt=prompt.strip(),
            ))

        await save_preferences(prefs)
        await ack(response_action="clear")

        try:
            root_id = view.get("root_view_id") or body["view"].get("root_view_id")
            if root_id:
                await client.views_update(
                    view_id=root_id,
                    view=_build_main_view(prefs),
                )
        except Exception:
            pass


# --- View builders ---


def _build_main_view(prefs: UserPreferences) -> dict:
    """Build the main settings modal view."""
    blocks = []

    # Header
    blocks.append({
        "type": "header",
        "text": {"type": "plain_text", "text": "Transcription Settings"},
    })

    # Personal context section
    context_preview = prefs.personal_context[:150] if prefs.personal_context else "(not set)"
    if prefs.personal_context and len(prefs.personal_context) > 150:
        context_preview += "..."

    blocks.append({
        "type": "section",
        "text": {
            "type": "mrkdwn",
            "text": f"*Personal Context*\n{context_preview}",
        },
        "accessory": {
            "type": "button",
            "text": {"type": "plain_text", "text": "Edit"},
            "action_id": ACTION_EDIT_CONTEXT,
        },
    })

    blocks.append({"type": "divider"})

    # Meeting types section
    blocks.append({
        "type": "section",
        "text": {
            "type": "mrkdwn",
            "text": "*Meeting Types*\nThe bot auto-detects which type best matches your meeting.",
        },
        "accessory": {
            "type": "button",
            "text": {"type": "plain_text", "text": "Add Type"},
            "action_id": ACTION_ADD_TYPE,
        },
    })

    for mt in prefs.meeting_types:
        blocks.append({
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*{mt.name}* (`{mt.id}`)\n_{mt.detector_hint}_",
            },
            "accessory": {
                "type": "overflow",
                "options": [
                    {
                        "text": {"type": "plain_text", "text": "Edit"},
                        "value": f"edit:{mt.id}",
                    },
                    {
                        "text": {"type": "plain_text", "text": "Delete"},
                        "value": f"delete:{mt.id}",
                    },
                ],
                "action_id": f"settings_overflow_{mt.id}",
            },
        })

    if not prefs.meeting_types:
        blocks.append({
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": "_No meeting types configured. Add one to get started._",
            },
        })

    return {
        "type": "modal",
        "title": {"type": "plain_text", "text": "Transcribe Settings"},
        "close": {"type": "plain_text", "text": "Close"},
        "blocks": blocks,
    }


def _build_edit_context_view(prefs: UserPreferences) -> dict:
    """Build the edit personal context view."""
    return {
        "type": "modal",
        "callback_id": VIEW_EDIT_CONTEXT,
        "title": {"type": "plain_text", "text": "Personal Context"},
        "submit": {"type": "plain_text", "text": "Save"},
        "close": {"type": "plain_text", "text": "Cancel"},
        "blocks": [
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        "This context helps the bot understand your role and generate "
                        "better meeting notes. It's included in the AI prompt but not "
                        "in the output notes."
                    ),
                },
            },
            {
                "type": "input",
                "block_id": "context_block",
                "label": {"type": "plain_text", "text": "About you"},
                "element": {
                    "type": "plain_text_input",
                    "action_id": "context_input",
                    "multiline": True,
                    "initial_value": prefs.personal_context or "",
                    "placeholder": {
                        "type": "plain_text",
                        "text": "e.g., I'm the VP of Engineering at Acme Corp. Focus on technical decisions and action items.",
                    },
                },
                "optional": True,
            },
        ],
    }


def _build_edit_type_view(meeting_type: MeetingType | None) -> dict:
    """Build the add/edit meeting type view."""
    is_edit = meeting_type is not None
    title = "Edit Meeting Type" if is_edit else "Add Meeting Type"

    return {
        "type": "modal",
        "callback_id": VIEW_EDIT_TYPE,
        "private_metadata": meeting_type.id if is_edit else "",
        "title": {"type": "plain_text", "text": title},
        "submit": {"type": "plain_text", "text": "Save"},
        "close": {"type": "plain_text", "text": "Cancel"},
        "blocks": [
            {
                "type": "input",
                "block_id": "type_name_block",
                "label": {"type": "plain_text", "text": "Name"},
                "element": {
                    "type": "plain_text_input",
                    "action_id": "type_name_input",
                    "initial_value": meeting_type.name if is_edit else "",
                    "placeholder": {
                        "type": "plain_text",
                        "text": "e.g., Interview, Standup, 1:1",
                    },
                },
            },
            {
                "type": "input",
                "block_id": "type_hint_block",
                "label": {"type": "plain_text", "text": "Detection Hint"},
                "element": {
                    "type": "plain_text_input",
                    "action_id": "type_hint_input",
                    "initial_value": meeting_type.detector_hint if is_edit else "",
                    "placeholder": {
                        "type": "plain_text",
                        "text": "e.g., Job interview with a candidate for a position",
                    },
                },
                "hint": {
                    "type": "plain_text",
                    "text": "Short description to help the bot auto-detect this meeting type.",
                },
            },
            {
                "type": "input",
                "block_id": "type_prompt_block",
                "label": {"type": "plain_text", "text": "Prompt Template"},
                "element": {
                    "type": "plain_text_input",
                    "action_id": "type_prompt_input",
                    "multiline": True,
                    "initial_value": meeting_type.prompt if is_edit else "",
                    "placeholder": {
                        "type": "plain_text",
                        "text": "Instructions for how the AI should format the meeting notes...",
                    },
                },
                "hint": {
                    "type": "plain_text",
                    "text": "The full prompt sent to the AI when this meeting type is detected.",
                },
            },
        ],
    }
