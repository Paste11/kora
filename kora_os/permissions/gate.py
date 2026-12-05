"""Tiered permission gate for everything Kora can do to this machine.

The posture Ella chose is "read freely, confirm actions": Kora may read
and search any file on any attached drive and report system state
without asking, but writing, deleting, running, installing, or reaching
the network requires an explicit OK each time.

Three tiers
-----------
``AUTO``    - runs immediately. Reads, searches, listings, system state.
``CONFIRM`` - blocks until Ella approves *this specific call*. Approval
              is never remembered; the next call asks again.
``NEVER``   - refused, with no way to approve it from chat. Credential
              stores and OS security settings live here.

Argument-based escalation
-------------------------
A capability's declared tier is a floor, not the final answer. ``read_file``
is ``AUTO``, but reading ``~/.ssh/id_rsa`` is not the same act as reading
a project README, so the gate inspects arguments and may raise the tier -
never lower it. Two bands:

- **Escalated to NEVER**: OS credential stores and private key material
  (the SAM/SECURITY hives, browser password databases, ``id_rsa`` and
  friends, ``.pfx``/``.p12`` bundles). There is no benign assistant
  reason to read these, so there is no prompt to click through.
- **Escalated to CONFIRM**: secrets a developer genuinely does need read
  sometimes (``.env``, ``.aws/credentials``, ``.git-credentials``,
  files named like tokens). Kora asks rather than refuses.

This is stricter than "read freely" read literally, and deliberately so:
the tier Ella picked says NEVER for credentials, and a blanket read
permission would otherwise make that line unenforceable.

URLs escalate too
-----------------
A URL is a path in disguise, so ``fetch_url`` gets the same treatment
from the other direction. ``file:///C:/Users/.../.ssh/id_rsa`` is a read
of a private key wearing a scheme, and it would sail past every pattern
above because none of them are looking at an argument named ``url``.
Anything that is not plain ``http``/``https`` is therefore refused, as
is Kora's own control API - a model that can drive her permission
server through her own web capability has escaped the gate that
authorizes it. Private and loopback addresses are labelled rather than
refused, because a developer fetching ``localhost:3000`` is a normal
Tuesday; Ella just gets told that is where the request is going.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from core.audit_log import AuditLog

from enum import Enum


class Tier(str, Enum):
    """How much friction a capability call has to clear."""

    AUTO = "auto"
    CONFIRM = "confirm"
    NEVER = "never"


#: Ordering used when escalating. A gate never returns a tier lower than
#: the capability declared for itself.
_TIER_RANK: dict[Tier, int] = {Tier.AUTO: 0, Tier.CONFIRM: 1, Tier.NEVER: 2}


class PermissionDenied(RuntimeError):
    """Raised when a capability call is refused or Ella declines it."""

    def __init__(self, request: "PermissionRequest", reason: str) -> None:
        super().__init__(reason)
        self.request = request
        self.reason = reason


@dataclass(frozen=True)
class PermissionRequest:
    """One capability call, awaiting a decision."""

    capability: str
    tier: Tier
    summary: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def as_prompt(self) -> dict[str, Any]:
        """The shape the GUI renders in its approval card."""

        return {
            "capability": self.capability,
            "tier": self.tier.value,
            "summary": self.summary,
            "arguments": self.arguments,
        }


@dataclass(frozen=True)
class Decision:
    """The outcome of evaluating a ``PermissionRequest``."""

    allowed: bool
    tier: Tier
    reason: str
    asked_user: bool = False


#: Called when a CONFIRM-tier request needs Ella's answer. Returns True
#: to allow. Async because the real implementation round-trips through a
#: websocket to the GUI and waits for a click.
#: ``None`` means the request reached no one - no window was open to ask
#: in. That is not a refusal, and must not be recorded as one.
ConfirmCallback = Callable[[PermissionRequest], Awaitable[bool | None]]


# Private key material and OS/browser credential stores. Matched against
# the whole path, case-insensitively, with separators normalized to "/".
_NEVER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"/\.ssh/(id_[a-z0-9]+|identity)$", re.I), "SSH private key"),
    (re.compile(r"\.(pfx|p12|jks|keystore)$", re.I), "private key bundle"),
    (re.compile(r"/(sam|security|ntds\.dit)$", re.I), "Windows security hive"),
    (re.compile(r"/login data( for account)?$", re.I), "browser password database"),
    (re.compile(r"/key[0-9]*\.db$", re.I), "browser key database"),
    (re.compile(r"/logins\.json$", re.I), "Firefox saved logins"),
    (re.compile(r"/microsoft/(vault|credentials)/", re.I), "Windows Credential Vault"),
    (re.compile(r"/keychains?/", re.I), "keychain"),
)

# Secrets with legitimate day-to-day reasons to be opened. Ella is asked.
_CONFIRM_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"/\.env(\.[a-z0-9_]+)?$", re.I), "environment file"),
    (re.compile(r"/\.aws/credentials$", re.I), "AWS credentials"),
    (re.compile(r"/\.git-credentials$", re.I), "stored git credentials"),
    (re.compile(r"/\.npmrc$", re.I), "npm auth config"),
    (re.compile(r"/\.netrc$", re.I), "netrc credentials"),
    # The secret-ish word must be its own path component, bounded by a
    # separator or dot. A loose substring match would flag ordinary files
    # like tokenizer/kora_tokenizer.json and make Kora ask permission to
    # read her own project.
    (
        re.compile(
            r"(^|[/_.\-])(secrets?|tokens?|apikeys?|api_keys?|passwords?|credentials?)([/_.\-]|$)",
            re.I,
        ),
        "possible secret",
    ),
)


def _normalize(path_value: Any) -> str:
    """Lowercase a path with forward slashes so one regex set matches both."""

    return str(path_value).replace("\\", "/").lower()


#: The only two schemes Kora will fetch. Everything else - file://,
#: data:, ftp://, and the rest - is a way to read something local or
#: unbounded through an argument the path patterns never inspect.
_FETCHABLE_SCHEMES: frozenset[str] = frozenset({"http", "https"})

#: Query/userinfo fragments that mean the URL itself carries a secret.
_URL_SECRET_PATTERN = re.compile(
    r"[?&](access_token|api_key|apikey|auth|key|password|secret|signature|token)=",
    re.I,
)


def _host_label(host: str) -> str:
    """Describe a host that is not on the public internet, or ``""``."""

    import ipaddress

    if host == "localhost" or host.endswith(".localhost"):
        return "loopback address"

    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        # Not a literal IP. mDNS/intranet suffixes are the common way to
        # name a machine on the local network without one.
        if host.endswith((".local", ".internal", ".lan", ".home")):
            return "local network name"
        return ""

    if address.is_loopback:
        return "loopback address"

    if address.is_link_local:
        # Includes 169.254.169.254, the cloud metadata endpoint.
        return "link-local address"

    if address.is_private:
        return "private network address"

    if address.is_reserved or address.is_multicast or address.is_unspecified:
        return "reserved address"

    return ""


def classify_url(raw_url: Any) -> tuple[Tier, str]:
    """Inspect a URL for anything that should raise the tier.

    Mirrors :func:`classify_arguments` for network arguments, and is
    called by it. Returns ``(Tier.AUTO, "")`` when the URL is an
    ordinary public web address, leaving the capability's declared tier
    to stand.
    """

    from urllib.parse import urlsplit

    text = str(raw_url).strip()

    try:
        parts = urlsplit(text)
    except ValueError:
        return Tier.NEVER, "unparseable URL"

    scheme = parts.scheme.lower()

    if scheme not in _FETCHABLE_SCHEMES:
        # Named explicitly in the refusal so the reason Ella sees says
        # "file URL", not a generic "off limits".
        return Tier.NEVER, f"{scheme or 'scheme-less'} URL"

    try:
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return Tier.NEVER, "malformed URL host"

    if not host:
        return Tier.NEVER, "URL with no host"

    label = _host_label(host)

    if label:
        from kora_os.settings import PORT as KORA_PORT

        effective_port = port or (443 if scheme == "https" else 80)

        # Kora's own API. Reaching it from inside a capability would let
        # the model approve, enumerate, or drive the very gate that is
        # meant to be authorizing this call.
        if effective_port == KORA_PORT and "loopback" in label:
            return Tier.NEVER, "Kora's own control API"

        return Tier.CONFIRM, label

    if parts.username or parts.password:
        return Tier.CONFIRM, "URL containing credentials"

    if _URL_SECRET_PATTERN.search(text):
        return Tier.CONFIRM, "URL containing a token"

    return Tier.AUTO, ""


def classify_arguments(arguments: dict[str, Any]) -> tuple[Tier, str]:
    """Inspect call arguments for anything that should raise the tier.

    Returns ``(Tier.AUTO, "")`` when nothing in the arguments warrants
    escalation, so the caller can fall back to the declared tier.

    Every argument is inspected and the strongest escalation wins. A call
    carrying both a harmless-looking ``.env`` path and a private key path
    must be judged by the private key, regardless of which one ``dict``
    iteration happens to reach first.
    """

    strongest = Tier.AUTO
    strongest_label = ""

    def _consider(tier: Tier, label: str) -> None:
        nonlocal strongest, strongest_label

        if _TIER_RANK[tier] > _TIER_RANK[strongest]:
            strongest = tier
            strongest_label = label

    for key, value in arguments.items():
        lowered = str(key).lower()

        if "url" in lowered or lowered in {"link", "endpoint"}:
            _consider(*classify_url(value))
            continue

        if "path" not in lowered and lowered not in {"file", "directory", "target"}:
            continue

        candidate = _normalize(value)

        for pattern, label in _NEVER_PATTERNS:
            if pattern.search(candidate):
                _consider(Tier.NEVER, label)
                break
        else:
            for pattern, label in _CONFIRM_PATTERNS:
                if pattern.search(candidate):
                    _consider(Tier.CONFIRM, label)
                    break

    return strongest, strongest_label


#: Capabilities whose effects Kora can undo. Under the ``trusted``
#: autonomy level these stop asking, because the safety net is the
#: reversibility, not the prompt: writes leave a .kora-backup, deletes go
#: to quarantine, relocations are recorded in a manifest that
#: undo_relocation replays, and pairing is revoked by unpairing.
REVERSIBLE_CAPABILITIES: frozenset[str] = frozenset({
    "write_file",
    "delete_path",
    "relocate_to_storage_drive",
    "archive_stale_files",
    "undo_relocation",
    "pair_device",
    "unpair_device",
})

#: Never promoted to automatic below the ``full`` level. A shell string
#: can do anything and undo nothing, and a small local model will
#: sometimes get its arguments wrong.
UNBOUNDED_CAPABILITIES: frozenset[str] = frozenset({"run_command"})


class PermissionGate:
    """Classifies, gates, and records every capability call."""

    def __init__(
        self,
        audit: AuditLog | None = None,
        confirm: ConfirmCallback | None = None,
        autonomy: str | None = None,
    ) -> None:
        self.audit = audit or AuditLog()
        self._confirm = confirm

        if autonomy is None:
            from kora_os.settings import AUTONOMY

            autonomy = AUTONOMY

        self.autonomy = autonomy if autonomy in {"guarded", "trusted", "full"} else "trusted"

    def apply_autonomy(self, capability: str, declared: Tier) -> Tier:
        """Lower a declared tier according to the autonomy level.

        Only ever relaxes CONFIRM to AUTO. NEVER is untouched at every
        level - argument-based escalation still runs afterwards, so a
        write aimed at a credential store is refused no matter how much
        autonomy is granted.
        """

        if declared is not Tier.CONFIRM or self.autonomy == "guarded":
            return declared

        if capability in UNBOUNDED_CAPABILITIES:
            return Tier.AUTO if self.autonomy == "full" else Tier.CONFIRM

        if capability in REVERSIBLE_CAPABILITIES:
            return Tier.AUTO

        # An unrecognised CONFIRM capability keeps asking. New powers
        # must be classified deliberately rather than inheriting
        # autonomy by default.
        return Tier.CONFIRM

    def set_confirm_callback(self, confirm: ConfirmCallback | None) -> None:
        """Attach the GUI's approval channel once the server is running.

        The gate is constructed before any websocket exists, so this is
        how the live approval path gets wired in. With no callback set,
        CONFIRM-tier calls are denied rather than silently allowed -
        failing closed is the only safe default for a missing approver.
        """

        self._confirm = confirm

    def resolve_tier(
        self,
        declared: Tier,
        arguments: dict[str, Any],
        capability: str = "",
    ) -> tuple[Tier, str]:
        """Combine autonomy, the declared tier, and argument escalation.

        Order matters: autonomy relaxes first, escalation tightens second.
        Doing it the other way round would let a high autonomy level
        override an escalation and hand out automatic access to a
        credential store.
        """

        relaxed = self.apply_autonomy(capability, declared) if capability else declared

        escalated, label = classify_arguments(arguments)

        if _TIER_RANK[escalated] > _TIER_RANK[relaxed]:
            return escalated, label

        return relaxed, ""

    async def evaluate(
        self,
        capability: str,
        declared_tier: Tier,
        summary: str,
        arguments: dict[str, Any] | None = None,
    ) -> Decision:
        """Decide whether ``capability`` may run, asking Ella if required."""

        arguments = arguments or {}
        tier, escalation_label = self.resolve_tier(
            declared_tier, arguments, capability=capability
        )

        request = PermissionRequest(
            capability=capability,
            tier=tier,
            summary=summary,
            arguments=arguments,
        )

        if tier is Tier.NEVER:
            reason = (
                f"Refused: {escalation_label or capability} is off limits. "
                "Credential stores and security settings are never readable "
                "or changeable from chat."
            )
            self._record(request, "denied", reason, risk="high")
            return Decision(allowed=False, tier=tier, reason=reason)

        if tier is Tier.AUTO:
            self._record(request, "allowed", "auto-approved", risk="low")
            return Decision(allowed=True, tier=tier, reason="auto-approved")

        # CONFIRM: nothing runs until Ella says so.
        if self._confirm is None:
            reason = (
                "Refused: this needs approval but no approval channel is "
                "connected. Open the Kora OS window and try again."
            )
            self._record(request, "denied", reason, risk="medium")
            return Decision(allowed=False, tier=tier, reason=reason, asked_user=False)

        if escalation_label:
            request = PermissionRequest(
                capability=capability,
                tier=tier,
                summary=f"{summary} (escalated: {escalation_label})",
                arguments=arguments,
            )

        approved = await self._confirm(request)

        if approved is None:
            reason = (
                "Refused: this needs approval but no window is open to ask "
                "in. Open the Kora OS window and try again."
            )
            self._record(request, "denied", reason, risk="medium")
            return Decision(allowed=False, tier=tier, reason=reason, asked_user=False)

        if approved:
            self._record(request, "allowed", "approved by Ella", risk="medium")
            return Decision(
                allowed=True,
                tier=tier,
                reason="approved by Ella",
                asked_user=True,
            )

        reason = "Ella declined this action."
        self._record(request, "denied", reason, risk="medium")
        return Decision(allowed=False, tier=tier, reason=reason, asked_user=True)

    def _record(
        self,
        request: PermissionRequest,
        status: str,
        reason: str,
        risk: str,
    ) -> None:
        self.audit.record(
            action=request.capability,
            status=status,
            module="kora_os.permissions",
            risk=risk,
            requires_approval=request.tier is Tier.CONFIRM,
            details={
                "tier": request.tier.value,
                "summary": request.summary,
                "reason": reason,
                "arguments": {
                    key: str(value)[:200] for key, value in request.arguments.items()
                },
            },
        )
