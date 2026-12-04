from __future__ import annotations

from core.kora import Kora


HELP_TEXT = """
Commands:

/help
    Show commands.

/status
    Show Kora's status.

/remember subject | information
    Save a persistent memory.

/recall search words
    Search persistent memory.

/correct situation | wrong answer | correct answer | lesson
    Teach Kora a correction with full detail.

/teach trigger | response
    Quickly teach Kora to answer "trigger" with exactly "response".
    Shorthand for /correct with an auto-generated lesson.

/debug on
/debug off
    Show (or hide) routing details after each chat reply: which
    intent was matched, which source produced the response
    (correction / intent handler / memory / knowledge / model
    fallback), the correction match score, and whether the local
    model was used. Off by default.

/quit
    Save and close Kora.

Anything else is treated as a chat message. Chat replies are produced
by Kora's deterministic-first router: taught corrections and intent
handlers (greetings, identity, memory recall, thanks, farewells) are
tried before the local model is ever asked to generate anything. The
model is a fallback, not the whole assistant.
""".strip()

_CORRECT_USAGE = (
    "Usage:\n"
    "/correct situation | wrong answer | correct answer | lesson\n"
    "Example:\n"
    "/correct hello | hi | Hi Ella. How are you today? | "
    "Respond warmly to hello."
)

_TEACH_USAGE = (
    "Usage:\n"
    "/teach trigger | response\n"
    "Example:\n"
    "/teach hello | Hi Ella. How are you today?"
)


def handle_remember(
    kora: Kora,
    command: str,
) -> None:
    value = command.removeprefix(
        "/remember"
    ).strip()

    parts = [
        part.strip()
        for part in value.split(
            "|",
            maxsplit=1,
        )
    ]

    if len(parts) != 2:
        print(
            "Usage: /remember subject | information"
        )
        return

    existing = kora.memory.find_duplicate(
        subject=parts[0],
        content=parts[1],
    )

    if existing is not None:
        print(
            f"Kora: Already knew that (memory #{existing['id']})."
        )
        return

    memory = kora.remember(
        subject=parts[0],
        content=parts[1],
        memory_type="fact",
        importance=7,
    )

    print(
        f"Kora: Saved memory #{memory['id']}."
    )


def handle_recall(
    kora: Kora,
    command: str,
) -> None:
    query = command.removeprefix(
        "/recall"
    ).strip()

    if not query:
        print(
            "Usage: /recall search words"
        )
        return

    results = kora.recall(
        query=query,
        limit=10,
    )

    if not results:
        print(
            "Kora: I found no matching memories."
        )
        return

    print("Kora: I found:")

    for memory in results:
        print(
            f"  #{memory['id']} "
            f"[{memory['memory_type']}] "
            f"{memory['content']}"
        )


def handle_correction(
    kora: Kora,
    command: str,
) -> None:
    value = command.removeprefix("/correct").strip()
    parts = [part.strip() for part in value.split("|")]

    if len(parts) != 4:
        print(
            f"{_CORRECT_USAGE}\n"
            f"(Received {len(parts)} field(s), need 4.)"
        )
        return

    situation, incorrect_response, corrected_response, lesson = parts

    if not situation or not incorrect_response or not corrected_response:
        print(
            f"{_CORRECT_USAGE}\n"
            "(Situation, wrong answer and correct answer cannot be empty.)"
        )
        return

    kora.learn_correction(
        situation=situation,
        incorrect_response=incorrect_response,
        corrected_response=corrected_response,
        lesson=lesson,
    )

    print(
        "Kora: Correction saved. "
        "I will use it immediately and include "
        "it in my future training corpus."
    )


def handle_teach(
    kora: Kora,
    command: str,
) -> None:
    value = command.removeprefix("/teach").strip()
    parts = [part.strip() for part in value.split("|", maxsplit=1)]

    if len(parts) != 2 or not parts[0] or not parts[1]:
        print(
            f"{_TEACH_USAGE}\n"
            f"(Received {len(parts)} field(s), need 2, both non-empty.)"
        )
        return

    trigger, response = parts

    kora.learn_correction(
        situation=trigger,
        corrected_response=response,
    )

    print(
        "Kora: Got it. "
        f'I\'ll answer "{trigger}" with that from now on.'
    )


def handle_debug_toggle(
    kora: Kora,
    command: str,
) -> None:
    value = command.removeprefix("/debug").strip().lower()

    if value == "on":
        kora.set_debug_mode(True)
        print("Kora: Debug mode on.")
    elif value == "off":
        kora.set_debug_mode(False)
        print("Kora: Debug mode off.")
    else:
        print("Usage: /debug on | /debug off")


def print_debug_info(kora: Kora) -> None:
    result = kora.last_chat_result

    if result is None:
        return

    print(
        "  [debug] "
        f"intent={result.intent.value} "
        f"source={result.source.value} "
        f"confidence={result.confidence:.2f} "
        f"correction_used={result.correction_used} "
        f"model_used={result.model_used}"
    )


def main() -> int:
    print("Booting Kora...")

    try:
        kora = Kora()
    except FileNotFoundError as error:
        # Overwhelmingly this is a fresh checkout with no tokenizer yet.
        # That is a setup step, not a crash, so it gets instructions
        # rather than a traceback.
        print(f"\nKora can't start yet: {error}\n")
        print("This usually means the tokenizer has not been built. Run:")
        print("    python -m tokenizer.train_tokenizer")
        print("    python -m training.trainer")
        return 1
    except Exception as error:
        print(f"\nKora failed to start: {type(error).__name__}: {error}\n")
        print(
            "This is unexpected. The full details are in logs/, and\n"
            "`python -m pytest` will usually say what is broken."
        )
        return 1

    kora.print_status()

    print(
        "\nKora: Hey Ella. I'm online."
    )

    print(
        "Type /help for commands.\n"
    )

    try:
        while True:
            user_message = input(
                "Ella: "
            ).strip()

            if not user_message:
                continue

            if user_message == "/quit":
                print(
                    "Kora: Later, Ella. "
                    "Everything important is saved."
                )
                break

            if user_message == "/help":
                print(HELP_TEXT)
                continue

            if user_message == "/status":
                kora.print_status()
                continue

            if user_message.startswith("/debug"):
                handle_debug_toggle(kora, user_message)
                continue

            if user_message.startswith(
                "/remember"
            ):
                handle_remember(
                    kora,
                    user_message,
                )
                continue

            if user_message.startswith(
                "/recall"
            ):
                handle_recall(
                    kora,
                    user_message,
                )
                continue

            if user_message.startswith("/teach"):
                handle_teach(kora, user_message)
                continue

            if user_message.startswith(
                "/correct"
            ):
                handle_correction(
                    kora,
                    user_message,
                )
                continue

            response = kora.chat(
                user_message
            )

            print(
                f"Kora: {response}\n"
            )

            if kora.debug_mode:
                print_debug_info(kora)

    except KeyboardInterrupt:
        print(
            "\nKora: Emergency stop received."
        )

    finally:
        kora.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
