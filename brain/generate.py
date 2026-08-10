from pathlib import Path

import torch
from tokenizers import Tokenizer

from brain.architecture import Kora


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_FILE = PROJECT_ROOT / "tokenizer" / "kora_tokenizer.json"
CHECKPOINT_FILE = PROJECT_ROOT / "checkpoints" / "kora_0001.pt"

VOCAB_SIZE = 259
CONTEXT_LENGTH = 32
MAX_NEW_TOKENS = 40
TEMPERATURE = 0.8


def load_model() -> Kora:
    model = Kora(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
    )

    state_dict = torch.load(
        CHECKPOINT_FILE,
        map_location="cpu",
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def generate_text(
    model: Kora,
    tokenizer: Tokenizer,
    prompt: str,
) -> str:
    token_ids = tokenizer.encode(prompt).ids

    if not token_ids:
        raise ValueError("Prompt produced no tokens.")

    generated = torch.tensor(
        [token_ids],
        dtype=torch.long,
    )

    with torch.no_grad():
        for _ in range(MAX_NEW_TOKENS):
            model_input = generated[:, -CONTEXT_LENGTH:]

            logits = model(model_input)
            next_token_logits = logits[:, -1, :]

            next_token_logits = next_token_logits / TEMPERATURE

            probabilities = torch.softmax(
                next_token_logits,
                dim=-1,
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1,
            )

            generated = torch.cat(
                [generated, next_token],
                dim=1,
            )

    return tokenizer.decode(generated[0].tolist())


def main() -> None:
    if not TOKENIZER_FILE.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_FILE}"
        )

    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_FILE}"
        )

    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_FILE)
    )

    model = load_model()

    prompt = input("Ella: ")

    result = generate_text(
        model,
        tokenizer,
        prompt,
    )

    print(f"\nKora: {result}")


if __name__ == "__main__":
    main()
