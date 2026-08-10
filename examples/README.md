# Examples

These scripts are runnable demonstrations of Kora's subsystems. They are
**not** part of the automated test suite. They print output to the console
and, in some cases, mutate real project databases (`memory/kora_memory.db`,
`knowledge/kora_knowledge.db`) or require a trained checkpoint.

Run them individually when you want to see a subsystem in action, e.g.:

    python -m examples.example_memory
    python -m examples.example_knowledge_graph
    python -m examples.example_mission_control

Automated, isolated unit and integration tests live in `tests/` and run with:

    python -m pytest
