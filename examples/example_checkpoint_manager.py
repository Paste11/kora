from brain.checkpoint_manager import CheckpointManager


manager = CheckpointManager()

checkpoints = manager.list_checkpoints()

print("Checkpoints found:")

for checkpoint in checkpoints:
    print(f"  - {checkpoint.name}")

print("Latest:", manager.latest_checkpoint().name)
print("Next version:", manager.next_version())

model_state, metadata = manager.load_model_state()

print("Stored tensors:", len(model_state))
print("Metadata:", metadata)