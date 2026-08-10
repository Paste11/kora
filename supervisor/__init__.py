"""Supervisor package: coordinates health, crash detection, recovery, and
candidate evaluation lifecycle for Project Kora.

Purpose
-------
This package is the top-level safety coordinator sitting above
``self_development`` (which builds candidates) and below ``evaluation``/
``promotion`` (which judge and deploy them). It never contains business
logic itself — it wires together focused, independently testable
services: ``SupervisorState`` (persisted state machine), ``HealthCheck``
framework, ``CrashDetector``, ``ProcessManager``, and
``RecoveryManager``.

Responsibilities
-----------------
- Own the supervisor's own lifecycle (start/stop/maintenance/emergency
  stop).
- Coordinate — never implement — health checking, crash detection, and
  recovery.
- Provide the single entry point (``Supervisor``) that
  ``evaluation``/``promotion`` packages call into for state transitions.

Inputs
------
Dependency-injected service instances (state, health runner, crash
detector, process manager, recovery manager).

Outputs
-------
State transitions, health reports, and structured audit log entries.

Dependencies
------------
``supervisor.supervisor_state``, ``supervisor.health_check``,
``supervisor.crash_detector``, ``supervisor.process_manager``,
``supervisor.recovery_manager``, ``core.audit_log``.

Failure Modes
--------------
See individual submodules; this package-level docstring intentionally
does not duplicate them.

Future Expansion
-----------------
- Remote/networked supervisor status reporting.
"""
