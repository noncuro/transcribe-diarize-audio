"""Meeting notes generation using AI agents.

Dynamically generates notes based on per-user preferences:
- Classifies meeting type against the user's configured types
- Uses the matched type's prompt template
- Injects user's personal context into the agent
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pydantic import BaseModel
from agents import Agent, Runner, AgentOutputSchema, set_tracing_disabled

from slackbot.preferences import UserPreferences, get_default_preferences

set_tracing_disabled(True)

logger = logging.getLogger(__name__)


# --- Meeting type detection ---


class MeetingTypeClassification(BaseModel):
    """Result of classifying a meeting against user-configured types."""

    meeting_type_id: str
    confidence: float


async def _classify_meeting_type(
    transcript_preview: str,
    audio_filename: str,
    prefs: UserPreferences,
) -> str:
    """Classify meeting type against the user's configured types.

    Returns the meeting_type id. Falls back to "default" on error.
    """
    if not prefs.meeting_types:
        return "default"

    # If only one type configured, use it
    if len(prefs.meeting_types) == 1:
        return prefs.meeting_types[0].id

    # Build type descriptions for the classifier
    type_descriptions = "\n".join(
        f'- id="{mt.id}", name="{mt.name}": {mt.detector_hint}'
        for mt in prefs.meeting_types
    )

    classifier = Agent(
        name="Meeting Type Classifier",
        output_type=AgentOutputSchema(MeetingTypeClassification, strict_json_schema=False),
        instructions=f"""You classify meetings into one of the following types based on the transcript.

Available meeting types:
{type_descriptions}

Analyze the transcript and determine which type best matches. Return the meeting_type_id and your confidence (0.0-1.0).
If unsure, choose "default" (or the closest general-purpose type).""",
        model="gpt-5-mini",
    )

    prompt = "\n\n".join([
        "Classify this meeting:",
        f"AUDIO FILE: {audio_filename}",
        f"TRANSCRIPT PREVIEW:\n{transcript_preview}",
    ])

    try:
        result = await Runner.run(classifier, prompt)
        classification = result.final_output
        # Validate the returned id exists
        valid_ids = {mt.id for mt in prefs.meeting_types}
        if classification.meeting_type_id in valid_ids:
            return classification.meeting_type_id
        logger.warning(
            f"Classifier returned unknown type '{classification.meeting_type_id}', "
            f"falling back to default"
        )
    except Exception as e:
        logger.warning(f"Meeting type classification failed: {e}")

    # Fall back to "default" or the first type
    for mt in prefs.meeting_types:
        if mt.id == "default":
            return mt.id
    return prefs.meeting_types[0].id


# --- Notes generation ---


@dataclass
class MeetingNotesResult:
    """Result of meeting notes generation."""

    meeting_type: str
    notes_markdown: str


async def generate_meeting_notes(
    transcript: str,
    audio_filename: str,
    user_prefs: UserPreferences | None = None,
    force_meeting_type: str | None = None,
) -> MeetingNotesResult:
    """Generate meeting notes from a speaker-attributed transcript.

    1. Classify meeting type against the user's configured types (or use force_meeting_type)
    2. Select the matching prompt template
    3. Build agent with user's personal context
    4. Generate notes via Claude Opus 4.6
    """
    if user_prefs is None:
        user_prefs = get_default_preferences("unknown")

    logger.info(f"Generating meeting notes for {audio_filename} (user={user_prefs.user_id})...")

    # Step 1: Determine meeting type
    if force_meeting_type:
        meeting_type_id = force_meeting_type
    else:
        meeting_type_id = await _classify_meeting_type(
            transcript[:3000], audio_filename, user_prefs,
        )

    logger.info(f"Meeting type: {meeting_type_id}")

    # Step 2: Find the matching prompt template
    meeting_type_obj = None
    for mt in user_prefs.meeting_types:
        if mt.id == meeting_type_id:
            meeting_type_obj = mt
            break

    if meeting_type_obj is None:
        # Fall back to first type
        meeting_type_obj = user_prefs.meeting_types[0] if user_prefs.meeting_types else None

    specific_prompt = meeting_type_obj.prompt if meeting_type_obj else (
        "Please help me write detailed meeting notes for this meeting."
    )

    # Step 3: Build the agent with user's personal context
    context_section = ""
    if user_prefs.personal_context:
        context_section = (
            f"\n\nHere is context about the user requesting these notes. "
            f"Use this to understand the transcript but don't include this "
            f"background information verbatim in your notes:\n\n"
            f"{user_prefs.personal_context}"
        )

    notes_agent = Agent(
        name="Meeting Notes Agent",
        instructions=(
            f"You are a helpful assistant that prepares meeting notes."
            f"{context_section}\n\n"
            f"You will receive specific instructions for the type of meeting notes to generate."
        ),
        model="litellm/anthropic/claude-opus-4-6",
    )

    # Step 4: Generate notes
    notes_input = "\n\n".join([
        specific_prompt,
        f"AUDIO FILE: {audio_filename}",
        f"TRANSCRIPT:\n{transcript}",
    ])

    notes_result = await Runner.run(notes_agent, notes_input)
    notes_markdown = str(notes_result.final_output)

    logger.info(f"Generated {len(notes_markdown)} chars of meeting notes")

    return MeetingNotesResult(
        meeting_type=meeting_type_id,
        notes_markdown=notes_markdown,
    )
