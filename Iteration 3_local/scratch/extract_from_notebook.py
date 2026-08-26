import json
import os

NOTEBOOK_PATH = r"C:\Users\Prachiti\Downloads\notebook05d7e5cf58.ipynb"

with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
print(f"Total code cells: {len(code_cells)}")

written = []

for cell in code_cells:
    raw_source = cell.get("source", "")

    # source can be either a single string or a list of lines - normalize to one string
    if isinstance(raw_source, list):
        text = "".join(raw_source)
    else:
        text = raw_source

    if "%%writefile" not in text:
        continue

    lines = text.splitlines(keepends=True)

    # find the line that has the %%writefile magic (should be the first non-blank line)
    magic_idx = None
    for i, line in enumerate(lines):
        if line.strip().startswith("%%writefile"):
            magic_idx = i
            break

    if magic_idx is None:
        continue

    rel_path = lines[magic_idx].strip().split(None, 1)[1].strip()
    file_content = "".join(lines[magic_idx + 1:])

    local_path = os.path.join(".", rel_path.replace("/", os.sep))
    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)

    with open(local_path, "w", encoding="utf-8") as out:
        out.write(file_content)

    written.append(rel_path)

print(f"Wrote {len(written)} files:")
for p in written:
    print(" -", p)