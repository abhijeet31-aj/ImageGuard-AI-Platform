#!/usr/bin/env python3
"""
ImageGuard: add a third signal card "Metadata check" to the Result page, so a
Needs Review verdict shows ALL available evidence (ViT, classic-edit, metadata).

Run from the repo root:
    python apply_metadata_card.py --check
    python apply_metadata_card.py

CRLF-safe, idempotent, all-or-nothing. Does not run git.
Touches only: client/src/pages/Result.jsx, client/src/pages/Result.css
"""
import argparse, sys
from pathlib import Path

BOM = b"\xef\xbb\xbf"

def read_text(p):
    raw = p.read_bytes(); bom = raw.startswith(BOM)
    if bom: raw = raw[3:]
    return raw.decode("utf-8").replace("\r\n", "\n"), b"\r\n" in raw, bom

def write_text(p, t, crlf, bom):
    if crlf: t = t.replace("\n", "\r\n")
    d = t.encode("utf-8")
    p.write_bytes((BOM + d) if bom else d)

FUNC_ANCHOR = "function getManipulationContent(manipulationLikelihood) {\n"
FUNC_NEW = '''\
// Metadata is supporting context only. integrityScore: 60 = neutral (no camera
// info, which is normal for screenshots / messaging apps), up to 100 = full
// camera details, minus 30 when editing software is listed. It never decides
// the verdict on its own.
function getMetadataContent(metadataAnalysis) {
    const score = Number(metadataAnalysis?.integrityScore);

    if (
        !metadataAnalysis ||
        metadataAnalysis.integrityScore === null ||
        metadataAnalysis.integrityScore === undefined ||
        !Number.isFinite(score)
    ) {
        return {
            value: "Not available",
            description: "Metadata could not be read for this image.",
        };
    }

    const findings = Array.isArray(metadataAnalysis.findings)
        ? metadataAnalysis.findings.slice(0, 3).join(" ")
        : "";

    const caution =
        "Metadata can be missing or edited, so it is only supporting context.";

    if (score < 50) {
        return {
            value: "Editing software noted",
            description: `${findings} ${caution}`.trim(),
        };
    }

    if (score >= 80) {
        return {
            value: "Camera details present",
            description: `${findings} ${caution}`.trim(),
        };
    }

    return {
        value: "No camera details",
        description: (
            `${findings} Missing camera details are normal for screenshots ` +
            `and shared images. ${caution}`
        ).trim(),
    };
}

'''

CALL_OLD = '''\
    const manipulationContent =
        getManipulationContent(manipulationLikelihood);
'''
CALL_NEW = CALL_OLD + '''
    const metadataContent = getMetadataContent(report.metadataAnalysis);
'''

CARD_OLD = '''\
                                    <p>
                                        {manipulationContent.description}
                                    </p>

                                </div>
'''
CARD_NEW = CARD_OLD + '''
                                {/* METADATA */}
                                <div className="ig-simple-card ig-simple-card-wide">

                                    <span>
                                        Metadata check
                                    </span>

                                    <strong>
                                        {metadataContent.value}
                                    </strong>

                                    <p>
                                        {metadataContent.description}
                                    </p>

                                </div>
'''

CSS_OLD = '''\
.ig-simple-card p {
    margin: 0;
    color: #698177;
    font-size: 0.82rem;
    line-height: 1.55;
}
'''
CSS_NEW = CSS_OLD + '''
.ig-simple-card-wide {
    grid-column: 1 / -1;
}
'''

PLAN = {
    "client/src/pages/Result.jsx": [
        ("helper getMetadataContent", FUNC_ANCHOR, FUNC_NEW + FUNC_ANCHOR, "function getMetadataContent("),
        ("compute metadataContent", CALL_OLD, CALL_NEW, "const metadataContent ="),
        ("render metadata card", CARD_OLD, CARD_NEW, "ig-simple-card-wide"),
    ],
    "client/src/pages/Result.css": [
        ("wide card css", CSS_OLD, CSS_NEW, ".ig-simple-card-wide"),
    ],
}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); ap.add_argument("--root", default=".")
    a = ap.parse_args(); root = Path(a.root).resolve()
    if not (root / "client").is_dir():
        print("ERROR: run from the repo root (client/ not found)."); return 2
    out, bad = [], False
    for rel, edits in PLAN.items():
        p = root / rel
        if not p.exists(): print(f"{rel}\n  [FAIL ] not found"); bad = True; continue
        t, crlf, bom = read_text(p); print(rel); changed = False
        for label, old, new, marker in edits:
            if marker in t and old != FUNC_ANCHOR and t.count(old) != 1:
                print(f"  [skip ] {label} (already applied)"); continue
            if label == "helper getMetadataContent" and marker in t:
                print(f"  [skip ] {label} (already applied)"); continue
            if label == "render metadata card" and marker in t:
                print(f"  [skip ] {label} (already applied)"); continue
            if label == "compute metadataContent" and marker in t:
                print(f"  [skip ] {label} (already applied)"); continue
            if label == "wide card css" and marker in t:
                print(f"  [skip ] {label} (already applied)"); continue
            n = t.count(old)
            if n != 1:
                print(f"  [FAIL ] {label}: matched {n} places (expected 1). File differs from the audited version."); bad = True; break
            t = t.replace(old, new); changed = True; print(f"  [apply] {label}")
        if changed and not bad: out.append((p, t, crlf, bom))
    if bad:
        print("\nSTOPPED. Nothing was written (all-or-nothing)."); return 1
    if a.check:
        print(f"\nCheck OK. {len(out)} file(s) would be written."); return 0
    for p, t, crlf, bom in out: write_text(p, t, crlf, bom)
    print(f"\nDone. {len(out)} file(s) written.\nStage ONLY these (not 'git add .'):")
    for p, *_ in out: print("  git add", p.relative_to(root).as_posix())
    return 0

if __name__ == "__main__":
    sys.exit(main())