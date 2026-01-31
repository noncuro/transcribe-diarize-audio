"""Interactive speaker identification through conversation.

Provides a chat-based interface for identifying speakers in a transcript.
"""

from __future__ import annotations

import asyncio
from typing import Dict, List, Optional

from pydantic import BaseModel, Field
from agents import Agent, Runner, set_tracing_disabled

# Disable OpenAI Agents SDK tracing
set_tracing_disabled(True)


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

# Separate agent for extracting final structured mappings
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


# AppleScript dialog character limit (with buffer for safety)
DIALOG_CHAR_LIMIT = 2000
DIALOG_CHAR_LIMIT_WITH_BUFFER = 1800  # Leave room for prompt text we add


def show_dialog(message: str, default_text: str = "", title: str = "Speaker Identification") -> Optional[str]:
    """Show an AppleScript dialog and return user input, or None if cancelled."""
    import subprocess
    import logging

    # Check and warn if message is too long
    if len(message) > DIALOG_CHAR_LIMIT:
        logging.warning(f"Dialog message too long ({len(message)} chars, limit {DIALOG_CHAR_LIMIT}). Truncating.")
        message = message[:DIALOG_CHAR_LIMIT_WITH_BUFFER] + "\n\n[TRUNCATED - response too long]"

    # Escape for AppleScript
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


async def run_interactive_identification(
    transcript_text: str,
    speaker_labels: List[str],
) -> Dict[str, str]:
    """Run an interactive conversation to identify speakers using GUI dialogs.

    Args:
        transcript_text: The merged transcript with speaker labels
        speaker_labels: List of unique speaker labels found

    Returns:
        Mapping of speaker labels to identified names
    """
    # Build initial context
    initial_prompt = f"""Here's a meeting transcript with {len(speaker_labels)} speakers to identify.

Speaker labels found: {', '.join(sorted(speaker_labels))}

TRANSCRIPT:
{transcript_text}

---

Please analyze this transcript and help me identify who each speaker is. Start by listing key quotes from each speaker that might help identify them, along with your best guesses."""

    # Track confirmed mappings
    confirmed_mappings: Dict[str, str] = {label: label for label in speaker_labels}

    print("\nAnalyzing transcript to identify speakers...")

    # Get initial analysis
    result = await Runner.run(speaker_identifier_agent, initial_prompt)
    ai_response = str(result.final_output)
    print(ai_response)

    # Interactive loop with dialogs
    conversation_history = [
        {"role": "user", "content": initial_prompt},
        {"role": "assistant", "content": ai_response},
    ]

    while True:
        # Check response length and warn
        if len(ai_response) > DIALOG_CHAR_LIMIT:
            print(f"WARNING: AI response too long ({len(ai_response)} chars, limit {DIALOG_CHAR_LIMIT}). Will be truncated in dialog.")

        # show_dialog will handle truncation internally
        user_input = show_dialog(
            message=ai_response + "\n\nEnter corrections (e.g. '02=Daniel, 03=Neil') or click Done when finished:",
            default_text="",
            title=f"Speaker Identification ({len(speaker_labels)} speakers)"
        )

        if user_input is None:
            # Cancelled - use original labels
            print("Cancelled by user")
            break

        is_done = user_input.startswith("DONE:")
        if is_done:
            user_input = user_input[5:]  # Remove "DONE:" prefix

        # If user provided input, process it
        if user_input.strip():
            conversation_history.append({"role": "user", "content": user_input})

            if not is_done:
                # Continue conversation
                result = await Runner.run(speaker_identifier_agent, conversation_history)
                ai_response = str(result.final_output)
                print("\n" + ai_response)
                conversation_history.append({"role": "assistant", "content": ai_response})

        if is_done or not user_input.strip():
            # Extract final mappings using structured output
            extraction_prompt = f"""Based on this conversation about identifying speakers, extract the final mappings.

Speaker labels in transcript: {', '.join(sorted(speaker_labels))}

Conversation:
{format_conversation_for_extraction(conversation_history)}

Extract the confirmed speaker identities."""

            result = await Runner.run(final_mapping_agent, extraction_prompt)
            final_output: FinalSpeakerMappings = result.final_output

            # Convert to dict
            for item in final_output.mappings:
                if item.identified_name and item.identified_name.lower() != 'unknown':
                    confirmed_mappings[item.speaker_label] = item.identified_name

            # Show final summary
            summary_lines = ["FINAL SPEAKER MAPPINGS:", ""]
            for item in final_output.mappings:
                status = "✓" if item.identified_name.lower() != 'unknown' else "?"
                summary_lines.append(f"  {status} {item.speaker_label} -> {item.identified_name}")
                print(f"  {status} {item.speaker_label} -> {item.identified_name}")

            if final_output.notes:
                summary_lines.append(f"\nNotes: {final_output.notes}")

            # Show completion dialog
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
        # Truncate very long messages
        if len(content) > 2000:
            content = content[:2000] + "..."
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


