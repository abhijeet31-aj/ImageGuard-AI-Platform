"""
apply_demo_safe.py -- Temporary, honest, CRLF-safe demo guardrail patch for ImageGuard.
Usage (from repo root on Windows PowerShell):
    python apply_demo_safe.py
Rollback:
    Each modified file is backed up to <filename>.bak_demo_safe on first run,
    or restore via: git checkout -- <file>
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def read_text_preserve_eol(path: Path):
    raw = path.read_bytes()
    eol = "\r\n" if b"\r\n" in raw else "\n"
    return raw.decode("utf-8").replace("\r\n", "\n"), eol, raw


def write_text_preserve_eol(path: Path, text: str, eol: str, original_raw: bytes):
    backup = path.with_name(path.name + ".bak_demo_safe")
    if not backup.exists():
        backup.write_bytes(original_raw)
    path.write_bytes(text.replace("\n", eol).encode("utf-8"))


def patch_file(rel_path: str, marker: str, transform_fn):
    path = ROOT / rel_path
    if not path.exists():
        print(f"[SKIP] Missing file: {rel_path}")
        return False
    text, eol, raw = read_text_preserve_eol(path)
    if marker in text:
        print(f"[OK]   Already applied: {rel_path}")
        return True
    new_text = transform_fn(text)
    if new_text == text:
        print(f"[WARN] No change made: {rel_path}")
        return False
    write_text_preserve_eol(path, new_text, eol, raw)
    print(f"[DONE] Patched: {rel_path} (EOL={'CRLF' if eol == chr(13)+chr(10) else 'LF'})")
    return True


def patch_final_fusion(text: str) -> str:
    old_imp = "import json\nfrom pathlib import Path\n"
    new_imp = "import json\nimport os\nfrom pathlib import Path\n"
    if old_imp not in text:
        raise RuntimeError("Could not find import block in final_fusion.py")
    text = text.replace(old_imp, new_imp, 1)

    anchor = (
        "# ============================================================\n"
        "# PUBLIC ENTRY POINT — unchanged signature since Phase 2\n"
        "# ============================================================\n"
        "\n"
        "def combine_final_analysis(fusion_analysis, manipulation_analysis):\n"
        "\n"
        "    if _TRAINED_MODEL is not None:\n"
        "\n"
        "        try:\n"
        "\n"
        "            return _combine_with_trained_model(\n"
        "                fusion_analysis,\n"
        "                manipulation_analysis\n"
        "            )\n"
        "\n"
        "        except Exception as error:\n"
        "\n"
        "            print(\n"
        '                "WARNING: trained final-fusion model failed "\n'
        '                f"({error}) — falling back to rule-based logic."\n'
        "            )\n"
        "\n"
        "    return _combine_rule_based(fusion_analysis, manipulation_analysis)"
    )
    if anchor not in text:
        raise RuntimeError("Could not find combine_final_analysis block in final_fusion.py")

    replacement = '''# ============================================================
# DEMO GUARDRAIL — EVIDENCE-ONLY MODE (temporary)
# ============================================================
_FUSION_MODE = os.environ.get("IMAGEGUARD_FUSION_MODE", "evidence_only").strip().lower()

_EVIDENCE_AI_HIGH = 0.70
_EVIDENCE_AI_LOW = 0.30
_EVIDENCE_MANIP_HIGH = 0.55
_EVIDENCE_MANIP_LOW = 0.45


def _combine_evidence_only(fusion_analysis, manipulation_analysis):
    ai_probability = float(
        fusion_analysis.get(
            "ai_probability",
            fusion_analysis.get("fusion_probability", 0.0),
        )
    )
    manipulation_probability = float(
        manipulation_analysis.get("manipulationProbability", 0.0)
    )
    evidence = []

    if ai_probability >= _EVIDENCE_AI_HIGH and manipulation_probability < _EVIDENCE_MANIP_HIGH:
        prediction = "AI Generated"
        confidence = round(ai_probability, 4)
        reliability = "High" if ai_probability >= 0.85 else "Medium"
        evidence.append(
            f"Evidence-only mode: AI detector scored {ai_probability * 100:.1f}% "
            f"(high), while classical manipulation scored "
            f"{manipulation_probability * 100:.1f}%."
        )
        if manipulation_probability > _EVIDENCE_MANIP_LOW:
            evidence.append(
                "Classical manipulation score was in the uncertain middle band; "
                "not strong enough to override the high AI detector score."
            )
    elif ai_probability >= _EVIDENCE_AI_HIGH and manipulation_probability >= _EVIDENCE_MANIP_HIGH:
        prediction = "Needs Review"
        confidence = 0.0
        reliability = None
        evidence.append(
            f"Both AI detector ({ai_probability * 100:.1f}%) and classical "
            f"manipulation ({manipulation_probability * 100:.1f}%) fired strongly "
            f"— run Deep Scan to check for localized/partial editing."
        )
    elif ai_probability <= _EVIDENCE_AI_LOW and manipulation_probability >= _EVIDENCE_MANIP_HIGH:
        prediction = "Manipulated"
        confidence = round(manipulation_probability, 4)
        reliability = "Medium"
        evidence.extend(manipulation_analysis.get("evidence", []))
        evidence.append(
            "Note: classical manipulation detector is heuristic and uncalibrated "
            "(treat as editing-consistent signal, not certainty)."
        )
    elif ai_probability <= _EVIDENCE_AI_LOW and manipulation_probability <= _EVIDENCE_MANIP_LOW:
        prediction = "Authentic"
        confidence = round(
            min(1.0 - ai_probability, 1.0 - manipulation_probability), 4
        )
        reliability = (
            "High"
            if (ai_probability <= 0.15 and manipulation_probability <= 0.35)
            else "Medium"
        )
        evidence.append(
            f"Evidence-only mode: neither detector found strong editing signals "
            f"(AI: {ai_probability * 100:.1f}%, manipulation: "
            f"{manipulation_probability * 100:.1f}%). This is not proof of authenticity."
        )
    else:
        prediction = "Needs Review"
        confidence = 0.0
        reliability = None
        evidence.append(
            f"Evidence-only mode: detector signals were inconclusive "
            f"(AI: {ai_probability * 100:.1f}%, manipulation: "
            f"{manipulation_probability * 100:.1f}%)."
        )

    recommendation = _RECOMMENDATIONS.get(prediction, "Needs Review")

    return {
        "prediction": prediction,
        "confidence": confidence,
        "reliability": reliability,
        "aiLikelihood": round(ai_probability, 4),
        "manipulationLikelihood": round(manipulation_probability, 4),
        "evidence": evidence,
        "recommendation": recommendation,
        "modelType": "evidence_only",
    }


# ============================================================
# PUBLIC ENTRY POINT — unchanged signature since Phase 2
# ============================================================

def combine_final_analysis(fusion_analysis, manipulation_analysis):

    mode = os.environ.get("IMAGEGUARD_FUSION_MODE", _FUSION_MODE).strip().lower()

    if mode == "evidence_only":
        return _combine_evidence_only(fusion_analysis, manipulation_analysis)

    if mode == "rule_based":
        return _combine_rule_based(fusion_analysis, manipulation_analysis)

    if _TRAINED_MODEL is not None:

        try:

            return _combine_with_trained_model(
                fusion_analysis,
                manipulation_analysis
            )

        except Exception as error:

            print(
                "WARNING: trained final-fusion model failed "
                f"({error}) — falling back to rule-based logic."
            )

    return _combine_rule_based(fusion_analysis, manipulation_analysis)'''

    return text.replace(anchor, replacement, 1)


def patch_diagnose(text: str) -> str:
    old_imp = "from ai.detector import detect_ai_image\n"
    new_imp = "from ai.detector import detect_ai_image, detect_ai_coarse_regions\n"
    if old_imp not in text:
        raise RuntimeError("Could not find detector import in diagnose_prediction.py")
    text = text.replace(old_imp, new_imp, 1)

    old_call = (
        "    try:\n"
        "        ai_detection = detect_ai_image(temp_path)\n"
        "    finally:\n"
    )
    new_call = (
        "    try:\n"
        "        ai_detection = detect_ai_image(temp_path)\n"
        "        coarse_regions = detect_ai_coarse_regions(temp_path)\n"
        "    finally:\n"
    )
    if old_call not in text:
        raise RuntimeError("Could not find detect_ai_image call in diagnose_prediction.py")
    text = text.replace(old_call, new_call, 1)

    old_vec = (
        '    ai_probability = ai_detection["ai_probability"]\n'
        '    manipulation_probability = manipulation_analysis["manipulationProbability"]\n'
        "\n"
        "    # --------------------------------------------------------\n"
        "    # Build the exact feature vector the model sees\n"
        "    # --------------------------------------------------------\n"
        "\n"
        '    feature_names = ["ai_log_odds", "manipulation_log_odds", *_FORENSIC_FEATURE_NAMES]\n'
        "\n"
        "    feature_values = [\n"
        "        _probability_to_log_odds(ai_probability),\n"
        "        _probability_to_log_odds(manipulation_probability),\n"
        "        *[forensic[name] for name in _FORENSIC_FEATURE_NAMES],\n"
        "    ]"
    )
    new_vec = (
        '    ai_probability = ai_detection["ai_probability"]\n'
        '    manipulation_probability = manipulation_analysis["manipulationProbability"]\n'
        '    ai_regional_std = float(coarse_regions.get("regionalStd") or 0.0)\n'
        "\n"
        "    # --------------------------------------------------------\n"
        "    # Build the exact 13-feature vector the model sees\n"
        "    # --------------------------------------------------------\n"
        "\n"
        "    feature_names = [\n"
        '        "ai_log_odds",\n'
        '        "manipulation_log_odds",\n'
        '        "ai_regional_std",\n'
        "        *_FORENSIC_FEATURE_NAMES,\n"
        "    ]\n"
        "\n"
        "    feature_values = [\n"
        "        _probability_to_log_odds(ai_probability),\n"
        "        _probability_to_log_odds(manipulation_probability),\n"
        "        ai_regional_std,\n"
        "        *[forensic[name] for name in _FORENSIC_FEATURE_NAMES],\n"
        "    ]"
    )
    if old_vec not in text:
        raise RuntimeError("Could not find feature vector block in diagnose_prediction.py")
    text = text.replace(old_vec, new_vec, 1)

    old_print = '    print(f"  manipulationProbability   = {manipulation_probability}")\n'
    new_print = (
        '    print(f"  manipulationProbability   = {manipulation_probability}")\n'
        '    print(f"  ai_regional_std           = {ai_regional_std}")\n'
    )
    if old_print not in text:
        raise RuntimeError("Could not find raw signals print in diagnose_prediction.py")
    text = text.replace(old_print, new_print, 1)

    old_probs = (
        "    for name, prob in sorted(zip(class_names, probabilities.tolist()), key=lambda p: -p[1]):\n"
        '        print(f"  {name:<22s} {prob * 100:.2f}%")\n'
    )
    new_probs = (
        "    ranked = sorted(enumerate(probabilities.tolist()), key=lambda p: -p[1])\n"
        "    for idx, prob in ranked:\n"
        '        print(f"  {class_names[idx]:<22s} {prob * 100:.2f}%")\n'
        "\n"
        "    top_i, sec_i = ranked[0][0], ranked[1][0]\n"
        '    print(f"\\nLogit gap ({class_names[top_i]} - {class_names[sec_i]}): bias={bias[top_i] - bias[sec_i]:+.3f}")\n'
        "    contribs = [\n"
        "        (name, float(z * (weights[i, top_i] - weights[i, sec_i])))\n"
        "        for i, (name, z) in enumerate(zip(feature_names, z_scores))\n"
        "    ]\n"
        "    for name, c in sorted(contribs, key=lambda kv: -abs(kv[1]))[:6]:\n"
        '        print(f"  {name:<24s} {c:+.3f}")\n'
    )
    if old_probs not in text:
        raise RuntimeError("Could not find predicted class print in diagnose_prediction.py")
    text = text.replace(old_probs, new_probs, 1)
    return text


def patch_app_jsx(text: str) -> str:
    dead_block = (
        "\n"
        "  return <Dashboard onLogout={handleLogout} onNavigate={setView} />;\n"
        "\n"
        "  useEffect(() => {\n"
        "    return () => {\n"
        '      if (latestPreview?.startsWith("blob:")) {\n'
        "        URL.revokeObjectURL(latestPreview);\n"
        "      }\n"
        "    };\n"
        "  }, [latestPreview]);\n"
    )
    hook_anchor = '  const [authScreen, setAuthScreen] = useState("login");\n'
    if dead_block not in text or hook_anchor not in text:
        raise RuntimeError("Could not find expected hook/return blocks in client/src/App.jsx")
    text = text.replace(
        dead_block,
        "\n  return <Dashboard onLogout={handleLogout} onNavigate={setView} />;\n",
        1,
    )
    text = text.replace(
        hook_anchor,
        hook_anchor
        + "\n  // Revoke previous blob preview URLs to avoid leaking browser memory.\n"
        + "  useEffect(() => {\n"
        + "    return () => {\n"
        + '      if (latestPreview?.startsWith("blob:")) {\n'
        + "        URL.revokeObjectURL(latestPreview);\n"
        + "      }\n"
        + "    };\n"
        + "  }, [latestPreview]);\n",
        1,
    )
    return text


def main():
    print("Applying ImageGuard demo-safe guardrail patches...\n")
    ok1 = patch_file("python-engine/services/final_fusion.py", "def _combine_evidence_only(", patch_final_fusion)
    ok2 = patch_file("python-engine/diagnose_prediction.py", "detect_ai_coarse_regions", patch_diagnose)
    ok3 = patch_file("client/src/App.jsx", "// Revoke previous blob preview URLs", patch_app_jsx)
    print("\nSummary:", "ALL OK" if (ok1 and ok2 and ok3) else "CHECK WARNINGS ABOVE")
    if not (ok1 and ok2 and ok3):
        sys.exit(1)


if __name__ == "__main__":
    main()