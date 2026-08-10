from training.dataset import KoraTextDataset


dataset = KoraTextDataset(context_length=32)

inputs, targets = dataset[0]

print("Dataset samples:", len(dataset))
print("Input shape:", inputs.shape)
print("Target shape:", targets.shape)
print("Inputs:", inputs)
print("Targets:", targets)
