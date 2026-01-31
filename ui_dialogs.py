"""UI dialogs for macOS using AppleScript.

Works from both Raycast and Finder Quick Actions.
"""

from __future__ import annotations

import subprocess


def _run_applescript(script: str) -> str:
    """Run an AppleScript and return the output."""
    result = subprocess.run(
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _escape_for_applescript(text: str) -> str:
    """Escape text for use in AppleScript strings."""
    # Escape backslashes first, then quotes
    return text.replace("\\", "\\\\").replace('"', '\\"')


def show_progress_notification(title: str, message: str) -> None:
    """Show a macOS notification."""
    title = _escape_for_applescript(title)
    message = _escape_for_applescript(message)
    script = f'display notification "{message}" with title "{title}"'
    _run_applescript(script)


def show_error_dialog(message: str) -> None:
    """Show an error dialog."""
    message = _escape_for_applescript(message)
    script = f'display alert "Error" message "{message}" as critical'
    _run_applescript(script)


def show_completion_dialog(message: str, with_save_option: bool = False) -> bool:
    """Show a completion dialog.

    Args:
        message: Message to display
        with_save_option: If True, show Save button and return True if clicked

    Returns:
        True if Save was clicked (when with_save_option=True), False otherwise
    """
    message = _escape_for_applescript(message)

    if with_save_option:
        script = f'''
        set dialogResult to display dialog "{message}" buttons {{"Done", "Save to File"}} default button "Done"
        return button returned of dialogResult
        '''
        result = _run_applescript(script)
        return result == "Save to File"
    else:
        script = f'display dialog "{message}" buttons {{"OK"}} default button "OK"'
        _run_applescript(script)
        return False


