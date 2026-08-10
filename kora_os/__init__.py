"""Kora OS - the always-on assistant layer that sits on top of Kora's brain.

Where ``core.kora`` is a chat CLI, ``kora_os`` is the whole assistant:
a GUI, a voice, access to the machine's files and drives, the ability to
run tasks, and a token-authenticated API so an external agent (Claude
Code) can attach and keep building her.

Layout
------
``settings``      - paths, ports, model choice, and the D:-drive rules.
``permissions``   - the tiered gate every capability call passes through.
``capabilities``  - what Kora can actually *do*, as Claude tool schemas.
``brains``        - swappable reasoning engines (Claude now, local later).
``api``           - one FastAPI app: GUI backend + agent API.
``gui``           - the front-end served by that app.
``voice``         - offline speech-to-text and text-to-speech.

Design rule
-----------
Nothing in ``capabilities`` is ever called directly. Every call goes
through ``permissions.gate.PermissionGate``, which classifies it, asks
Ella when the tier requires it, and writes the outcome to the existing
``core.audit_log.AuditLog``. That is what makes "she can read anything
but asks before acting" an enforced property rather than a promise.
"""
