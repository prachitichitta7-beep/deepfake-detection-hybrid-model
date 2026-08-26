from dataset import DeepfakeDataset

dataset = DeepfakeDataset("datasets/Celeb-DF/processed/train")

print("Number of images:",len(dataset))

image,label = dataset[0]

print(image.shape)

print(label)