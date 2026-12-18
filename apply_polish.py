#!/usr/bin/env python3
"""
ImageGuard polish (2 small things on the Result page):
  1. "The two cards below..." -> "The cards below..." (there are 3 cards now)
  2. Image preview panel stays visible (sticky) while scrolling on desktop,
     so the left column is not an empty white area. Mobile stays unchanged.

Run from repo root:  python apply_polish.py --check   then   python apply_polish.py
CRLF-safe, idempotent, all-or-nothing, does not run git.
"""
import argparse, sys
from pathlib import Path
BOM = b"\xef\xbb\xbf"
def rd(p):
    raw = p.read_bytes(); bom = raw.startswith(BOM)
    if bom: raw = raw[3:]
    return raw.decode("utf-8").replace("\r\n", "\n"), b"\r\n" in raw, bom
def wr(p, t, crlf, bom):
    if crlf: t = t.replace("\n", "\r\n")
    d = t.encode("utf-8"); p.write_bytes((BOM + d) if bom else d)

PLAN = {
 "client/src/pages/Result.jsx": [
  ("text: two cards -> cards",
   "The two cards below show individual\n", "The cards below show individual\n"),
 ],
 "client/src/pages/Result.css": [
  ("sticky image panel (desktop)",
   ".ig-image-panel {\n    height: clamp(310px, 56vh, 510px);\n",
   ".ig-image-panel {\n    position: sticky;\n    top: 16px;\n    height: clamp(310px, 56vh, 510px);\n"),
  ("image panel not sticky on mobile",
   "    .ig-image-panel {\n        height: 330px;\n",
   "    .ig-image-panel {\n        position: static;\n        height: 330px;\n"),
 ],
}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); ap.add_argument("--root", default=".")
    a = ap.parse_args(); root = Path(a.root).resolve()
    if not (root / "client").is_dir(): print("ERROR: run from repo root (client/ not found)."); return 2
    out, bad = [], False
    for rel, edits in PLAN.items():
        p = root / rel
        if not p.exists(): print(f"{rel}\n  [FAIL ] not found"); bad = True; continue
        t, crlf, bom = rd(p); print(rel); changed = False
        for label, old, new in edits:
            if t.count(old) == 1: t = t.replace(old, new); changed = True; print(f"  [apply] {label}")
            elif t.count(old) == 0 and t.count(new) == 1: print(f"  [skip ] {label} (already applied)")
            else: print(f"  [FAIL ] {label}: matched {t.count(old)} places (expected 1)"); bad = True; break
        if changed and not bad: out.append((p, t, crlf, bom))
    if bad: print("\nSTOPPED. Nothing was written."); return 1
    if a.check: print(f"\nCheck OK. {len(out)} file(s) would be written."); return 0
    for p, t, crlf, bom in out: wr(p, t, crlf, bom)
    print(f"\nDone. {len(out)} file(s) written.\nStage ONLY these (not 'git add .'):")
    for p, *_ in out: print("  git add", p.relative_to(root).as_posix())
    return 0
if __name__ == "__main__": sys.exit(main())