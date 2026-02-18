"""CLI entry point for the transcription Slack bot.

Usage:
    uv run python -m slackbot.main dev     # Socket Mode for local development
    uv run python -m slackbot.main serve   # HTTP mode for Railway production
"""

from __future__ import annotations

import asyncio
import logging
import sys

import typer

cli = typer.Typer(help="Audio transcription Slack bot")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)


@cli.command()
def dev():
    """Run in Socket Mode for local development (no public URL needed)."""
    from slackbot.config import settings

    _check_required_settings(settings)

    if not settings.slack_app_token:
        typer.echo("Error: SLACK_APP_TOKEN is required for Socket Mode", err=True)
        typer.echo("Get it from https://api.slack.com/apps → your app → Basic Information → App-Level Tokens")
        raise typer.Exit(1)

    from slackbot.app import slack_app
    from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler

    typer.echo(f"Starting Slack bot in Socket Mode (dev)...")
    typer.echo(f"Trigger: react with :{settings.trigger_emoji}: or @mention the bot")

    async def _run_socket_mode():
        handler = AsyncSocketModeHandler(slack_app, settings.slack_app_token)
        await handler.start_async()

    asyncio.run(_run_socket_mode())


@cli.command()
def serve(
    port: int = typer.Option(None, help="Port to listen on (default: $PORT or 3000)"),
    host: str = typer.Option("0.0.0.0", help="Host to bind to"),
):
    """Run HTTP server for production deployment (Railway)."""
    import os
    from slackbot.config import settings

    _check_required_settings(settings)

    # Railway injects PORT env var — use it if --port not explicitly passed
    if port is None:
        port = int(os.environ.get("PORT", "3000"))

    import uvicorn

    from slackbot.app import fastapi_app  # noqa: F401

    typer.echo(f"Starting Slack bot HTTP server on {host}:{port}...")
    uvicorn.run(fastapi_app, host=host, port=port)


def _check_required_settings(settings) -> None:
    """Validate that required settings are present."""
    missing = []
    if not settings.slack_bot_token:
        missing.append("SLACK_BOT_TOKEN")
    if not settings.slack_signing_secret:
        missing.append("SLACK_SIGNING_SECRET")
    if not settings.assemblyai_api_key:
        missing.append("ASSEMBLYAI_API_KEY")
    if not settings.pyannote_api_key:
        missing.append("PYANNOTE_API_KEY")
    if not settings.gcs_bucket:
        missing.append("GCS_BUCKET")
    if not settings.openai_api_key:
        missing.append("OPENAI_API_KEY")
    if not settings.anthropic_api_key:
        missing.append("ANTHROPIC_API_KEY")

    if missing:
        typer.echo(f"Error: Missing required environment variables: {', '.join(missing)}", err=True)
        typer.echo("See .env.example for required configuration", err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    cli()
