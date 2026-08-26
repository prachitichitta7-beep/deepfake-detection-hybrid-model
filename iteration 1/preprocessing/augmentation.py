from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm
import random

INPUT_DIR = Path("datasets/Celeb-DF/faces/id0_id16_0000")
OUTPUT_DIR = Path("datasets/Celeb-DF/augmented/id0_id16_0000")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image_files = list(INPUT_DIR.glob("*.jpg"))

for img_path in tqdm(image_files, desc="Augmenting faces"):
    img = Image.open(img_path).convert("RGB")

    # save original
    img.save(OUTPUT_DIR / f"{img_path.stem}_original.jpg")

    # horizontal flip
    img.transpose(Image.FLIP_LEFT_RIGHT).save(
        OUTPUT_DIR / f"{img_path.stem}_flip.jpg"
    )

    # brightness variation
    brightness = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.25))
    brightness.save(OUTPUT_DIR / f"{img_path.stem}_brightness.jpg")

    # slight blur/noise simulation
    blur = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    blur.save(OUTPUT_DIR / f"{img_path.stem}_blur.jpg")

print("Augmentation complete.")
print(f"Original faces: {len(image_files)}")
print(f"Augmented images created: {len(list(OUTPUT_DIR.glob('*.jpg')))}")
print(f"Saved to: {OUTPUT_DIR}")