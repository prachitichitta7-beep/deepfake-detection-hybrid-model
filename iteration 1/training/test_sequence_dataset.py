from sequence_dataset import DeepfakeSequenceDataset


dataset = DeepfakeSequenceDataset(
    "datasets/Celeb-DF/processed/train",
    sequence_length=10,
)

print("\nNumber of video samples:", len(dataset))

frames, label = dataset[0]

label_name = (
    "FAKE"
    if label.item() == 1
    else "REAL"
)

print("Sequence shape:", frames.shape)
print("Numeric label:", label.item())
print("Class:", label_name)