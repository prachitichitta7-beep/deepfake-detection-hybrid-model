from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

FRAME_DIR = Path("datasets/Celeb-DF/frames/id0_id16_0000")
FACE_DIR = Path("datasets/Celeb-DF/faces/id0_id16_0000")
OUT_DIR = Path("results/images")
OUT_DIR.mkdir(parents=True, exist_ok=True)

frame_path = sorted(FRAME_DIR.glob("*.jpg"))[0]
face_path = FACE_DIR / frame_path.name

frame = Image.open(frame_path).convert("RGB").resize((399, 299))
face = Image.open(face_path).convert("RGB").resize((299, 299))

canvas = Image.new("RGB", (760, 380), "white")
draw = ImageDraw.Draw(canvas)

canvas.paste(frame, (40, 60))
canvas.paste(face, (430, 60))

draw.text((40, 25), "Original Extracted Frame", fill="black")
draw.text((430, 25), "Detected & Aligned Face (MTCNN)", fill="black")
draw.text((345, 185), "→", fill="black")

out_path = OUT_DIR / "frame_to_face_sample.png"
canvas.save(out_path)

print(f"Saved visual sample to: {out_path}")