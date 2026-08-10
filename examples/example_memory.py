from core.kora import Kora


kora = Kora()

saved = kora.remember(
    subject="Ella",
    content="Ella wants Kora to call her Ella.",
    memory_type="preference",
    importance=10,
)

print("Saved memory:")
print(saved)

results = kora.recall("Ella")

print("\nRecalled memories:")

for memory in results:
    print(
        f"{memory['id']} | "
        f"{memory['memory_type']} | "
        f"{memory['subject']} | "
        f"{memory['content']}"
    )