#!/usr/bin/env python3
"""Simple menu bar status indicator for transcription progress.

Usage:
    # Start with a message
    python menubar_status.py "Processing audio..."

    # Update message (from another process)
    python menubar_status.py --update "Transcribing..."

    # Stop/quit
    python menubar_status.py --quit
"""

import sys
import os
import rumps
import signal

# File to communicate between processes
STATUS_FILE = "/tmp/transcribe_status.txt"
QUIT_FILE = "/tmp/transcribe_quit"


class StatusBarApp(rumps.App):
    def __init__(self, initial_message="Processing..."):
        super().__init__("🎙️", quit_button=None)
        self.message = initial_message
        self.spinner_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        self.spinner_index = 0
        self.menu = [initial_message, None, "Cancel"]

        # Timer for spinner animation and status updates
        self.timer = rumps.Timer(self.update_status, 0.2)
        self.timer.start()

    def update_status(self, _):
        # Check for quit signal
        if os.path.exists(QUIT_FILE):
            os.remove(QUIT_FILE)
            rumps.quit_application()
            return

        # Check for status update
        if os.path.exists(STATUS_FILE):
            try:
                with open(STATUS_FILE, "r") as f:
                    new_message = f.read().strip()
                if new_message and new_message != self.message:
                    self.message = new_message
                    self.menu.clear()
                    self.menu = [self.message, None, "Cancel"]
            except:
                pass

        # Update spinner (just the icon, no text)
        frame = self.spinner_frames[self.spinner_index]
        self.title = frame
        self.spinner_index = (self.spinner_index + 1) % len(self.spinner_frames)

    @rumps.clicked("Cancel")
    def cancel(self, _):
        # Write cancel signal
        with open("/tmp/transcribe_cancel", "w") as f:
            f.write("cancel")
        rumps.quit_application()


def update_status(message: str):
    """Update the status message (called from main process)."""
    with open(STATUS_FILE, "w") as f:
        f.write(message)


def quit_status():
    """Signal the status bar to quit."""
    with open(QUIT_FILE, "w") as f:
        f.write("quit")
    # Clean up status file
    if os.path.exists(STATUS_FILE):
        os.remove(STATUS_FILE)


def main():
    if len(sys.argv) > 1:
        if sys.argv[1] == "--quit":
            quit_status()
            return
        elif sys.argv[1] == "--update" and len(sys.argv) > 2:
            update_status(sys.argv[2])
            return
        else:
            initial_message = sys.argv[1]
    else:
        initial_message = "Processing..."

    # Clean up any old files
    for f in [STATUS_FILE, QUIT_FILE, "/tmp/transcribe_cancel"]:
        if os.path.exists(f):
            os.remove(f)

    app = StatusBarApp(initial_message)
    app.run()


if __name__ == "__main__":
    main()
