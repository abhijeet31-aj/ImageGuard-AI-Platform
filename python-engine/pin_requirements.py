"""Pin torch/torchvision/transformers in python-engine/requirements.txt (keeps its encoding)."""
from pathlib import Path

PINS = {"torch": "2.13.0", "torchvision": "0.28.0", "transformers": "5.15.0"}
path = Path(__file__).resolve().parent / "requirements.txt"

data = path.read_bytes()
enc = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig" if data[:3] == b"\xef\xbb\xbf" else "utf-8")
text = data.decode(enc)
crlf = "\r\n" in text
lines = text.replace("\r\n", "\n").split("\n")

done = set()
out = []
for line in lines:
    name = line.strip().split("==")[0].strip().lower()
    if name in PINS:
        out.append(f"{name}=={PINS[name]}")
        done.add(name)
    else:
        out.append(line)
for name in PINS:               # add any that were missing
    if name not in done:
        out.append(f"{name}=={PINS[name]}")

text = "\n".join(out)
if not text.endswith("\n"):
    text += "\n"
if crlf:
    text = text.replace("\n", "\r\n")
path.with_name("requirements.txt.bak").write_bytes(data)
path.write_bytes(text.encode(enc))
print(f"Pinned {sorted(done) or 'added'} in {path.name} (encoding {enc}, backup requirements.txt.bak)")