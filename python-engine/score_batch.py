"""
score_batch.py  --  ImageGuard real-world scoring (READ-ONLY).

batch_analyze.py ka output (batch_output/batch_results.csv) ko aapke labels
(real_world_labels.csv) se milata hai aur batata hai:
  - final model kitna sahi hai (accuracy, confusion matrix, per-class)
  - asli photos ko galat "edited/AI" bolne ki dar (false alarm) + 95% confidence interval
  - AI-vs-not-AI par raw ViT, binary fusion aur final model ka seedha muqabla
  - subgroup-wise result (phone_camera, global_adjust, ai_generated ...)
  - kitne verdict apne hi detector evidence se SUPPORTED nahi hain (diagnostic)

Chalane ka tareeka (python-engine folder mein):
    python score_batch.py --init-labels     # sirf pehli baar: labels file banata hai
    python batch_analyze.py                 # pipeline chalao (ViT ke saath)
    python score_batch.py                   # score dekho

Ye kuch bhi overwrite nahi karta. Sirf batch_output/score_details.csv likhta hai.
"""
import argparse
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CLASSES = ["Authentic", "AI Generated", "Manipulated", "Partially AI-Edited"]
NR = "Needs Review"
EDIT_VERDICTS = ["AI Generated", "Manipulated", "Partially AI-Edited"]

# Diagnostic (NOT decision) thresholds used only to ask: "does the verdict have any
# support in the detector cards shown on the page?"
VIT_AI_FLAG = 0.35        # same threshold the ViT itself uses (detector.py)
FUSION_AI_FLAG = 0.5      # binary fusion threshold (fusion.py)

DEFAULT_LABELS = """filename,true_label,subgroup,edit_type_or_source,notes
AI1.PNG,AI Generated,ai_generated,,
AI2.png,AI Generated,ai_generated,,
AI3.png,AI Generated,ai_generated,,
AI4.png,AI Generated,ai_generated,,
AI5.PNG,AI Generated,ai_generated,,
original1.jpg,Authentic,phone_camera,OPPO Reno8 5G camera (EXIF),
original2.jpg,Authentic,phone_camera,OPPO Reno8 5G camera (EXIF),
original3.jpg,Authentic,phone_camera,OPPO Reno8 5G camera (EXIF),
original4.jpg,Authentic,phone_camera,OPPO Reno8 5G camera (EXIF),
original5.jpg,Authentic,phone_camera,OPPO Reno8 5G camera (EXIF),
edited1.jpg,Authentic,global_adjust,color/brightness/contrast only,
edited2.jpg,Authentic,global_adjust,color/brightness/contrast only,
edited3.jpg,Authentic,global_adjust,color/brightness/contrast only,
edited4.jpg,Authentic,global_adjust,color/brightness/contrast only,
edited5.jpg,Authentic,global_adjust,color/brightness/contrast only,
E-commerce1.jpg,Unknown,unknown,,
E-commerce2.jpg,Unknown,unknown,,
E-commerce3.jpg,Unknown,unknown,,
E-commerce4.jpg,Unknown,unknown,,
E-commerce5.jpg,Unknown,unknown,,
prashant.jpeg,Unknown,unknown,,
"""


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def pct(k, n):
    if n == 0:
        return "n/a"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.0f}%  (95% CI {max(0, 100 * lo):.0f}-{min(100, 100 * hi):.0f}%)"


def need_cols(df, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: {name} mein ye columns nahi mile: {missing}")


def verdict_supported(row):
    """Diagnostic: is the final verdict backed by at least one detector card?"""
    v = row["pred"]
    ai = float(row["ai_probability"])
    if v == "AI Generated":
        return ai >= 0.5
    if v == "Authentic":
        return ai < 0.7
    if v == "Manipulated":
        return str(row.get("manip_prediction", "")) != "Authentic"
    if v == "Partially AI-Edited":
        return (
            float(row.get("ai_regional_std", 0) or 0) >= 0.3
            or ai >= VIT_AI_FLAG
            or str(row.get("manip_prediction", "")) != "Authentic"
        )
    return None  # Needs Review: nothing claimed


def main():
    ap = argparse.ArgumentParser(description="Score batch_analyze output against labels.")
    ap.add_argument("--results", default=str(HERE / "batch_output" / "batch_results.csv"))
    ap.add_argument("--labels", default=str(HERE / "real_world_labels.csv"))
    ap.add_argument("--init-labels", action="store_true", help="create the default labels file")
    args = ap.parse_args()

    labels_path = Path(args.labels)
    if args.init_labels:
        if labels_path.exists():
            sys.exit(f"{labels_path} pehle se hai, overwrite nahi kiya.")
        labels_path.write_text(DEFAULT_LABELS, encoding="utf-8")
        print(f"Bana diya: {labels_path}\nAb isse kholkar Unknown wale rows bharo (E-commerce, prashant).")
        return

    if not labels_path.exists():
        sys.exit(f"Labels file nahi mili: {labels_path}\nPehle chalao:  python score_batch.py --init-labels")
    if not Path(args.results).exists():
        sys.exit(f"Results file nahi mili: {args.results}\nPehle chalao:  python batch_analyze.py")

    res = pd.read_csv(args.results)
    lab = pd.read_csv(labels_path)
    need_cols(res, ["filename", "ai_probability", "fusion_probability", "FINAL_prediction"], "batch_results.csv")
    need_cols(lab, ["filename", "true_label"], "real_world_labels.csv")
    if "subgroup" not in lab.columns:
        lab["subgroup"] = "all"

    res["_key"] = res["filename"].str.lower()
    lab["_key"] = lab["filename"].str.lower()
    df = lab.merge(res, on="_key", how="left", suffixes=("", "_res"))
    unmatched = df[df["FINAL_prediction"].isna()]["filename"].tolist()
    if unmatched:
        print(f"[note] results mein nahi mili (skip): {unmatched}")
    df = df[df["FINAL_prediction"].notna()].copy()
    df["true_label"] = df["true_label"].fillna("Unknown").astype(str).str.strip()
    df["pred"] = df["FINAL_prediction"].astype(str).str.strip()

    bad = sorted(set(df["true_label"]) - set(CLASSES) - {"Unknown"})
    if bad:
        sys.exit(f"ERROR: true_label mein galat naam: {bad}\nSirf ye allowed hain: {CLASSES + ['Unknown']}")

    n_unknown = int((df["true_label"] == "Unknown").sum())
    d = df[df["true_label"] != "Unknown"].copy()
    if d.empty:
        sys.exit("Koi labeled image nahi mili (sab Unknown).")

    d["correct"] = d["pred"] == d["true_label"]
    d["abstain"] = d["pred"] == NR
    d["wrong"] = ~d["correct"] & ~d["abstain"]
    n = len(d)

    print("=" * 78)
    print(f"IMAGEGUARD REAL-WORLD SCORE   ({n} labeled images, {n_unknown} Unknown skipped)")
    print("=" * 78)
    print("\n[1] FINAL MODEL (jo page par verdict dikhta hai)")
    print(f"  Sahi verdict            : {pct(int(d.correct.sum()), n)}")
    print(f"  Galat verdict (answered): {pct(int(d.wrong.sum()), n)}")
    print(f"  Needs Review            : {pct(int(d.abstain.sum()), n)}")
    ans = n - int(d.abstain.sum())
    if ans:
        print(f"  Sahi, jahan jawab diya  : {pct(int(d.correct.sum()), ans)}")

    print("\n  Confusion matrix (rows = sach, columns = system ne kya bola):")
    cols = CLASSES + [NR]
    cm = pd.crosstab(d["true_label"], d["pred"]).reindex(index=CLASSES, columns=cols, fill_value=0)
    cm = cm.loc[[c for c in CLASSES if (d["true_label"] == c).any()]]
    print("    " + cm.to_string().replace("\n", "\n    "))

    print("\n  Class-wise:")
    for c in CLASSES:
        g = d[d.true_label == c]
        if len(g):
            print(f"    {c:<20} n={len(g):<3} sahi={int(g.correct.sum()):<3} galat={int(g.wrong.sum()):<3} "
                  f"NeedsReview={int(g.abstain.sum())}")

    print("\n[2] SABSE ZAROORI ERROR RATES")
    a = d[d.true_label == "Authentic"]
    if len(a):
        fa = int(a.pred.isin(EDIT_VERDICTS).sum())
        print(f"  Asli photo ko 'edited/AI' bolna (false alarm): {pct(fa, len(a))}")
        print(f"  Asli photo par Needs Review                  : {pct(int(a.abstain.sum()), len(a))}")
        print(f"  Asli photo ko 'Authentic' kehna              : {pct(int(a.correct.sum()), len(a))}")
    g = d[d.true_label == "AI Generated"]
    if len(g):
        print(f"  AI image ko 'AI Generated' kehna             : {pct(int(g.correct.sum()), len(g))}")

    print("\n[3] AI-vs-NOT-AI muqabla (teen systems, same images)")
    is_ai = d.true_label == "AI Generated"
    systems = {
        "raw ViT (>= %.2f)" % VIT_AI_FLAG: d["ai_probability"].astype(float) >= VIT_AI_FLAG,
        "binary fusion (>= %.2f)" % FUSION_AI_FLAG: d["fusion_probability"].astype(float) >= FUSION_AI_FLAG,
        "final model ('AI Generated')": d["pred"] == "AI Generated",
    }
    n_ai, n_not = int(is_ai.sum()), int((~is_ai).sum())
    for name, flag in systems.items():
        tp = int((flag & is_ai).sum())
        fp = int((flag & ~is_ai).sum())
        print(f"  {name:<30} AI pakda: {tp}/{n_ai}   non-AI ko AI bola: {fp}/{n_not}")

    print("\n[4] SUBGROUP-WISE (final model)")
    print(f"  {'subgroup':<16}{'n':>3}{'sahi':>6}{'galat':>7}{'NR':>5}")
    for sg, g in d.groupby("subgroup"):
        print(f"  {sg:<16}{len(g):>3}{int(g.correct.sum()):>6}{int(g.wrong.sum()):>7}{int(g.abstain.sum()):>5}")

    print("\n[5] DIAGNOSTIC: kya verdict ko detector cards ka support hai?")
    print("    (ye decision rule nahi, sirf ye napne ke liye ki final model apne hi evidence se kitna mel khata hai)")
    ansd = df[df["pred"].isin(CLASSES)].copy()
    ansd["supported"] = ansd.apply(verdict_supported, axis=1)
    uns = ansd[~ansd["supported"].astype(bool)]
    print(f"  Verdict jise koi detector support nahi karta: {pct(len(uns), len(ansd))}")
    for _, r in uns.iterrows():
        print(f"    - {r['filename']}: verdict '{r['pred']}' | ViT={float(r['ai_probability']):.2f} "
              f"classic-edit='{r.get('manip_prediction', '?')}' regional_std={r.get('ai_regional_std', '?')}")

    out = HERE / "batch_output"
    out.mkdir(exist_ok=True)
    det = df[["filename", "true_label", "subgroup", "pred", "ai_probability", "fusion_probability"]].copy()
    det["outcome"] = det.apply(
        lambda r: "unknown_label" if r.true_label == "Unknown"
        else "correct" if r.pred == r.true_label
        else "needs_review" if r.pred == NR else "wrong", axis=1)
    det.to_csv(out / "score_details.csv", index=False)
    print(f"\nDetail per image: {out / 'score_details.csv'}")
    print("Note: chhote sample mein confidence interval bahut chaude hote hain, isliye numbers ko pakka saboot mat maano.")


if __name__ == "__main__":
    main()