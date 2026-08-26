import torch

from src.models import FrameClassifier

model = FrameClassifier(pretrained=True)
model.eval()

dummy = torch.randn(4, 3, 224, 224)  # pretend batch of 4 images

with torch.no_grad():
    logits = model(dummy)
    feats = model.extract_features(dummy)

print("logits shape:", logits.shape)     # expect torch.Size([4])
print("logits:", logits)
print("features shape:", feats.shape)    # expect torch.Size([4, 1280])