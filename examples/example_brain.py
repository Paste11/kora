import torch

from brain.architecture import Kora


VOCAB_SIZE = 259
CONTEXT_LENGTH = 32


model = Kora(
    vocab_size=VOCAB_SIZE,
    context_length=CONTEXT_LENGTH,
)

test_tokens = torch.tensor(
    [[10, 20, 30, 40]],
    dtype=torch.long,
)

output = model(test_tokens)

print(output.shape)
print(output[0, -1, :10])
