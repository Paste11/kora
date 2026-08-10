"""Evaluation package: deterministic judgment of a candidate's fitness.

Purpose
-------
Once ``self_development`` has produced a frozen candidate, something
has to decide — deterministically, never by asking a language model —
whether it is safe to promote. This package runs the candidate's test
suite, a fixed regression scenario list, lightweight chat behavior
benchmarks, and performance benchmarks, then combines all of that into
one ``EvaluationReport`` and a PROMOTE/REJECT/MANUAL_REVIEW/PROBATION
verdict.

Responsibilities
-----------------
- Run pytest inside an isolated candidate workspace
  (``test_runner.py``).
- Run a fixed set of behavioral regression scenarios
  (``regression_suite.py``).
- Run lightweight, deterministic chat output benchmarks
  (``chat_benchmarks.py``).
- Run timing/resource benchmarks and compare against a baseline
  (``benchmark_runner.py``).
- Persist a durable, re-loadable evaluation record
  (``evaluation_report.py``).
- Combine all of the above into one deterministic verdict
  (``evaluator.py``).

Inputs
------
A candidate id/directory plus the collaborating services above.

Outputs
-------
An ``EvaluationReport`` and an ``EvaluationVerdict``.

Dependencies
------------
``supervisor.process_manager``, ``supervisor.protected_paths``,
``self_development.candidate_manager``, ``core.audit_log``.

Failure Modes
--------------
See individual submodules.

Future Expansion
-----------------
- Historical trend analysis across many evaluations of the same
  candidate lineage.
"""
