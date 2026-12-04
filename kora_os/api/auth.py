"""The token an external agent presents to attach to Kora.

Generated locally on first run, stored in a file Ella owns, and never
committed or transmitted anywhere. This is what "attach yourself to it
using an API token" means in practice: an external agent reads this
token from her machine and calls the local API with it.

It is not a substitute for the permission gate. A token holder still has
to clear every CONFIRM-tier action through Ella, exactly like the GUI
does - the token authenticates *who is asking*, not *what is allowed*.
"""

from __future__ import annotations

import secrets

from kora_os.settings import AGENT_TOKEN_FILE


def load_or_create_token() -> str:
    """Read the agent token, generating one the first time."""

    AGENT_TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)

    if AGENT_TOKEN_FILE.exists():
        existing = AGENT_TOKEN_FILE.read_text(encoding="utf-8").strip()

        if existing:
            return existing

    token = f"kora_{secrets.token_urlsafe(32)}"
    AGENT_TOKEN_FILE.write_text(token, encoding="utf-8")

    return token


def rotate_token() -> str:
    """Replace the token, immediately invalidating anything holding the old one."""

    token = f"kora_{secrets.token_urlsafe(32)}"
    AGENT_TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    AGENT_TOKEN_FILE.write_text(token, encoding="utf-8")

    return token


def verify(presented: str | None) -> bool:
    """Constant-time comparison against the stored token."""

    if not presented:
        return False

    expected = load_or_create_token()

    # compare_digest rather than == so a wrong token cannot be recovered
    # by timing the failure.
    return secrets.compare_digest(presented.strip(), expected)
