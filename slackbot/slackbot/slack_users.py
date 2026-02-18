"""Slack user ID → display name resolver with in-memory cache.

Resolves Slack user IDs to human-readable display names via the Slack API.
Results are cached in memory to avoid repeated API calls.

Also provides `resolve_mentions()` to replace <@U12345> mentions in message
text with display names before passing to the AI parser.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from slack_sdk.web.async_client import AsyncWebClient

logger = logging.getLogger(__name__)

# In-memory cache: user_id -> display_name
_user_cache: dict[str, str] = {}

# Regex for Slack user mentions: <@U12345> or <@U12345|display_name>
_MENTION_RE = re.compile(r"<@(U[A-Z0-9]+)(?:\|([^>]+))?>")


async def resolve_display_name(client: AsyncWebClient, user_id: str) -> Optional[str]:
    """Resolve a Slack user ID to their display name.

    Checks in-memory cache first, then calls Slack API.
    Returns the display name, real name, or None if not found.
    """
    if user_id in _user_cache:
        return _user_cache[user_id]

    try:
        result = await client.users_info(user=user_id)
        user = result.get("user", {})
        profile = user.get("profile", {})

        # Prefer display_name, fall back to real_name
        name = (
            profile.get("display_name")
            or profile.get("real_name")
            or user.get("real_name")
            or user.get("name")
        )

        if name:
            _user_cache[user_id] = name
            logger.debug(f"Resolved {user_id} -> {name}")
            return name

    except Exception as e:
        logger.warning(f"Failed to resolve Slack user {user_id}: {e}")

    return None


async def resolve_mentions(client: AsyncWebClient, text: str) -> str:
    """Replace <@U12345> mentions in text with display names.

    e.g., "Speaker 01 is <@U12345>" → "Speaker 01 is Daniel"

    Resolves each unique user ID via the Slack API (cached).
    """
    mentions = _MENTION_RE.findall(text)
    if not mentions:
        return text

    resolved_text = text
    for user_id, fallback_name in mentions:
        name = await resolve_display_name(client, user_id)
        if not name:
            name = fallback_name or user_id

        # Replace the full mention tag with just the name
        resolved_text = re.sub(
            rf"<@{re.escape(user_id)}(?:\|[^>]*)?>",
            name,
            resolved_text,
        )

    return resolved_text


def get_cached_name(user_id: str) -> Optional[str]:
    """Get a cached display name without making an API call."""
    return _user_cache.get(user_id)


def cache_name(user_id: str, name: str) -> None:
    """Manually cache a user ID → name mapping."""
    _user_cache[user_id] = name
