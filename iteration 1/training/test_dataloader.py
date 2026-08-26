from torch.utils.data import DataLoader
from dataset import DeepfakeDataset

dataset = DeepfakeDataset("datasets/Celeb-DF/processed/train")

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True
)

images, labels = next(iter(loader))

print("Batch image shape:", images.shape)
print("Batch label shape:", labels.shape)
print("Labels:", labels)