#!/usr/bin/env python3
"""
ImageGuard integration fixes (blank / wrong values on Result + History).

Run from the repo root (the folder that contains client/ and server/):

    python apply_integration_fixes.py --check     # dry run, changes nothing
    python apply_integration_fixes.py             # apply

Safe by design:
  * Works with LF and CRLF files (Windows). The file's own line ending is kept.
  * Every edit must match EXACTLY ONCE, otherwise the script stops and writes
    nothing for that file (it will tell you which edit failed).
  * Idempotent: running it twice does not double-apply.
  * It does NOT run git. You add the files yourself (list printed at the end).
"""

import argparse
import hashlib
import sys
from pathlib import Path

# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

BOM = b"\xef\xbb\xbf"


def read_text(path):
    raw = path.read_bytes()
    has_bom = raw.startswith(BOM)
    if has_bom:
        raw = raw[len(BOM):]
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8").replace("\r\n", "\n")
    return text, crlf, has_bom


def write_text(path, text, crlf, has_bom):
    if crlf:
        text = text.replace("\n", "\r\n")
    data = text.encode("utf-8")
    if has_bom:
        data = BOM + data
    path.write_bytes(data)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Failure(Exception):
    pass


# ----------------------------------------------------------------------
# NEW FILE 1: client/src/utils/format.js
# ----------------------------------------------------------------------

FORMAT_JS = '''\
// Shared display helpers for Result.jsx and History.jsx.

// For PROBABILITIES (0..1 from the engine). null / undefined / "" -> null,
// never 0: Number(null) is 0, which used to show as a real "0%".
export function toPercent(value, decimals = 0) {
    if (value === null || value === undefined || value === "") return null;

    const number = Number(value);

    if (!Number.isFinite(number)) return null;

    const percentage = number <= 1 ? number * 100 : number;

    return Number(percentage.toFixed(decimals));
}

// For the TRUST SCORE, which is already on a 0..100 scale.
// It must NOT go through toPercent(): toPercent treats 1 as "100%", so a
// Trust Score of 1 (a confident Manipulated verdict) was shown as 100/100.
export function toTrustScore(value) {
    if (value === null || value === undefined || value === "") return null;

    const number = Number(value);

    if (!Number.isFinite(number)) return null;

    return Math.round(Math.min(100, Math.max(0, number)));
}

// Old records only have the binary fusion result, whose labels are
// "AI Generated" / "Real". Map "Real" to the current 5-outcome wording.
export function legacyLabel(label) {
    if (label === "Real") return "Authentic";

    return label || null;
}
'''

# ----------------------------------------------------------------------
# NEW FILE 2: client/src/utils/format.test.js  (run: node --test client/src/utils)
# ----------------------------------------------------------------------

FORMAT_TEST_JS = '''\
import test from "node:test";
import assert from "node:assert/strict";
import { toPercent, toTrustScore, legacyLabel } from "./format.js";

test("trust score 1 stays 1 (was shown as 100)", () => {
    assert.equal(toTrustScore(1), 1);
});

test("trust score edge values", () => {
    assert.equal(toTrustScore(0), 0);
    assert.equal(toTrustScore(39), 39);
    assert.equal(toTrustScore(100), 100);
    assert.equal(toTrustScore(93.4), 93);
    assert.equal(toTrustScore(150), 100);
    assert.equal(toTrustScore(-5), 0);
});

test("missing trust score is null, not 0", () => {
    assert.equal(toTrustScore(null), null);
    assert.equal(toTrustScore(undefined), null);
    assert.equal(toTrustScore(""), null);
    assert.equal(toTrustScore("abc"), null);
});

test("toPercent: probabilities", () => {
    assert.equal(toPercent(0.9286, 1), 92.9);
    assert.equal(toPercent(1, 1), 100);
    assert.equal(toPercent(0, 1), 0);
});

test("toPercent: null / undefined are null, not 0%", () => {
    assert.equal(toPercent(null, 1), null);
    assert.equal(toPercent(undefined, 1), null);
    assert.equal(toPercent("", 1), null);
});

test("legacyLabel maps the old binary label", () => {
    assert.equal(legacyLabel("Real"), "Authentic");
    assert.equal(legacyLabel("AI Generated"), "AI Generated");
    assert.equal(legacyLabel(undefined), null);
});
'''

# ----------------------------------------------------------------------
# WHOLE-FILE REPLACEMENT: server/services/pythonService.js
# ----------------------------------------------------------------------

PYTHON_SERVICE_OLD_SHA = (
    "c702631cf70a56ffe70c91f7499fc0eb5270edef7c688179ffb93bf7096da117"
)

PYTHON_SERVICE_JS = '''\
import axios from "axios";
import FormData from "form-data";
import fs from "fs";



const PYTHON_API = "http://127.0.0.1:8000";

export const checkPythonEngine = async () => {
    try {

        const response = await axios.get(
            `${PYTHON_API}/health`
        );

        return response.data;

    } catch (error) {

        throw new Error("Python Engine Not Running");

    }
};


// Turn low-level axios errors into messages that are useful on screen.
const toEngineError = (error) => {

    if (error.response) {

        const detail =
            error.response.data?.message ??
            error.response.data?.detail;

        const text =
            typeof detail === "string"
                ? detail
                : detail
                    ? JSON.stringify(detail)
                    : "";

        return new Error(
            `Analysis engine error (${error.response.status})` +
            (text ? `: ${text}` : "")
        );
    }

    if (
        error.code === "ECONNREFUSED" ||
        error.code === "ECONNRESET"
    ) {

        return new Error(
            "Analysis engine is not running. Start the Python engine " +
            "on port 8000 and try again."
        );
    }

    if (
        error.code === "ECONNABORTED" ||
        error.code === "ETIMEDOUT"
    ) {

        return new Error(
            "Analysis engine timed out. Please try again."
        );
    }

    return error;
};


// The Python engine can answer HTTP 200 with {success:false, message}
// (unreadable / invalid image). Without this check Node saved an empty
// report and the Result page showed blank values with a Trust Score of 85.
const postToEngine = async (endpoint, formData, timeout) => {

    let response;

    try {

        response = await axios.post(
            `${PYTHON_API}${endpoint}`,
            formData,
            {
                headers: formData.getHeaders(),
                timeout,
            }
        );

    } catch (error) {

        throw toEngineError(error);
    }

    if (!response.data || response.data.success !== true) {

        throw new Error(
            response.data?.message ||
            "Analysis engine returned an invalid response."
        );
    }

    return response.data;
};


export const sendImageToPython = async (imagePath, category) => {

    const formData = new FormData();

    formData.append(
        "image",
        fs.createReadStream(imagePath)
    );

    formData.append(
        "category",
        category
    );

    return postToEngine("/analyze-image", formData, 120000);

};


export const sendImageForDeepScan = async (imagePath, finalAnalysis) => {

    const formData = new FormData();

    formData.append(
        "image",
        fs.createReadStream(imagePath)
    );

    if (finalAnalysis) {

        formData.append(
            "final_analysis",
            JSON.stringify(finalAnalysis)
        );
    }

    return postToEngine("/deep-scan", formData, 300000);

};
'''

# ----------------------------------------------------------------------
# ANCHORED EDITS  (old -> new), each old must match exactly once
# ----------------------------------------------------------------------

AUTH_OLD = '''\
        req.user = await User.findById(decoded.id).select("-password");

        next();
'''

AUTH_NEW = '''\
        req.user = await User.findById(decoded.id).select("-password");

        // Token is valid but the user no longer exists (for example the
        // database was reset): answer 401, do not crash later on req.user._id.
        if (!req.user) {
            return res.status(401).json({
                success: false,
                message: "Token Invalid",
            });
        }

        next();
'''

# ---- Result.jsx -------------------------------------------------------

RESULT_IMPORT_OLD = '''\
import api from "../services/api";
import "./Result.css";

function toPercent(value, decimals = 0) {
    const number = Number(value);

    if (Number.isNaN(number)) return null;

    const percentage = number <= 1 ? number * 100 : number;

    return Number(percentage.toFixed(decimals));
}
'''

RESULT_IMPORT_NEW = '''\
import api from "../services/api";
import { toPercent, toTrustScore, legacyLabel } from "../utils/format";
import "./Result.css";
'''

RESULT_CLASS_OLD = '''\
    const classification =
        finalAnalysis.prediction ||
        fusionAnalysis.prediction ||
        "Needs Review";
'''

RESULT_CLASS_NEW = '''\
    const classification =
        finalAnalysis.prediction ||
        legacyLabel(fusionAnalysis.prediction) ||
        "Needs Review";
'''

RESULT_TRUST_OLD = '''\
    const trustScore = toPercent(
        report.trustScore ??
        analysis?.trustScore,
        0
    );
'''

RESULT_TRUST_NEW = '''\
    // Trust Score is already 0-100: do not pass it through toPercent().
    const trustScore = toTrustScore(
        report.trustScore ??
        analysis?.trustScore
    );
'''

# ---- History.jsx ------------------------------------------------------

HISTORY_IMPORT_OLD = '''\
import api from "../services/api";
import "./History.css";

function toPercent(value) {
    const number = Number(value);

    if (Number.isNaN(number)) return null;

    return Math.round(
        (number <= 1 ? number * 100 : number) * 10
    ) / 10;
}
'''

HISTORY_IMPORT_NEW = '''\
import api from "../services/api";
import { toPercent, toTrustScore, legacyLabel } from "../utils/format";
import "./History.css";
'''

HISTORY_CLASS_OLD = '''\
                                const rawClassification =
                                    finalAnalysis.prediction ||
                                    fusionAnalysis.prediction ||
                                    "Needs Review";
'''

HISTORY_CLASS_NEW = '''\
                                const rawClassification =
                                    finalAnalysis.prediction ||
                                    legacyLabel(fusionAnalysis.prediction) ||
                                    "Needs Review";
'''

HISTORY_CONF_OLD = '''\
                                /* Confidence */
                                const confidence = toPercent(
                                    finalAnalysis.confidence ??
                                    fusionAnalysis.confidence
                                );
'''

HISTORY_CONF_NEW = '''\
                                /* Confidence: same rules as Result.jsx.
                                 * Only the final model's confidence is used.
                                 * Needs Review and Deep Scan overrides have
                                 * no meaningful confidence, and a number from
                                 * another model is never substituted. */
                                const isNeedsReview =
                                    rawClassification === "Needs Review";

                                const isDeepScanOverride =
                                    finalAnalysis.confidenceBasis ===
                                    "deep_scan_override";

                                const confidence =
                                    isNeedsReview || isDeepScanOverride
                                        ? null
                                        : toPercent(
                                            finalAnalysis.confidence,
                                            1
                                        );

                                const confidenceText = isNeedsReview
                                    ? "Not enough evidence"
                                    : isDeepScanOverride
                                    ? "Deep Scan (region evidence)"
                                    : confidence === null
                                    ? "Not available"
                                    : `${confidence}%`;
'''

HISTORY_AI_OLD = '''\
                                        report.aiDetection
                                            ?.aiProbability ??
                                        report.aiDetection
                                            ?.ai_probability
                                    );
'''

HISTORY_AI_NEW = '''\
                                        report.aiDetection
                                            ?.aiProbability ??
                                        report.aiDetection
                                            ?.ai_probability,
                                        1
                                    );
'''

HISTORY_TRUST_OLD = '''\
                                const trustScore = toPercent(
                                    report.trustScore ??
                                    analysis.trustScore
                                );
'''

HISTORY_TRUST_NEW = '''\
                                const trustScore = toTrustScore(
                                    report.trustScore ??
                                    analysis.trustScore
                                );
'''

HISTORY_SHOW_OLD = '''\
                                                    {confidence === null
                                                        ? "Not available"
                                                        : `${confidence}%`}
'''

HISTORY_SHOW_NEW = '''\
                                                    {confidenceText}
'''

# ----------------------------------------------------------------------
# PLAN
# ----------------------------------------------------------------------

NEW_FILES = [
    ("client/src/utils/format.js", FORMAT_JS),
    ("client/src/utils/format.test.js", FORMAT_TEST_JS),
]

WHOLE_FILE = [
    ("server/services/pythonService.js", PYTHON_SERVICE_OLD_SHA, PYTHON_SERVICE_JS),
]

EDITS = {
    "server/middleware/authMiddleware.js": [
        ("auth: reject token whose user no longer exists", AUTH_OLD, AUTH_NEW),
    ],
    "client/src/pages/Result.jsx": [
        ("Result: shared helpers import", RESULT_IMPORT_OLD, RESULT_IMPORT_NEW),
        ("Result: legacy label fallback", RESULT_CLASS_OLD, RESULT_CLASS_NEW),
        ("Result: trust score not via toPercent", RESULT_TRUST_OLD, RESULT_TRUST_NEW),
    ],
    "client/src/pages/History.jsx": [
        ("History: shared helpers import", HISTORY_IMPORT_OLD, HISTORY_IMPORT_NEW),
        ("History: legacy label fallback", HISTORY_CLASS_OLD, HISTORY_CLASS_NEW),
        ("History: confidence rules same as Result", HISTORY_CONF_OLD, HISTORY_CONF_NEW),
        ("History: AI likelihood 1 decimal", HISTORY_AI_OLD, HISTORY_AI_NEW),
        ("History: trust score not via toPercent", HISTORY_TRUST_OLD, HISTORY_TRUST_NEW),
        ("History: show confidenceText", HISTORY_SHOW_OLD, HISTORY_SHOW_NEW),
    ],
}


# ----------------------------------------------------------------------
# RUNNER
# ----------------------------------------------------------------------

def plan_edit_file(root, rel, edits):
    path = root / rel
    if not path.exists():
        raise Failure(f"{rel}: file not found")

    text, crlf, bom = read_text(path)
    notes = []

    for label, old, new in edits:
        count = text.count(old)
        if count == 1:
            text = text.replace(old, new)
            notes.append(f"  [apply] {label}")
        elif count == 0 and text.count(new) == 1:
            notes.append(f"  [skip ] {label} (already applied)")
        elif count == 0:
            raise Failure(
                f"{rel}: could not find the text for '{label}'.\n"
                f"        The file differs from the version this patch was "
                f"written for (uncommitted edits?). Nothing was written for "
                f"this file."
            )
        else:
            raise Failure(
                f"{rel}: '{label}' matched {count} places (expected 1). "
                f"Nothing was written for this file."
            )

    return path, text, crlf, bom, notes


def plan_whole_file(root, rel, old_sha, new_text):
    path = root / rel
    if not path.exists():
        raise Failure(f"{rel}: file not found")

    text, crlf, bom = read_text(path)

    if sha(text) == sha(new_text):
        return path, text, crlf, bom, [f"  [skip ] {rel} (already applied)"]

    if sha(text) != old_sha:
        raise Failure(
            f"{rel}: current content is not the audited version "
            f"(sha {sha(text)[:12]}... expected {old_sha[:12]}...). "
            f"Commit or stash your local edits first, or send me the file."
        )

    return path, new_text, crlf, bom, [f"  [apply] replace {rel}"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="dry run")
    parser.add_argument("--root", default=".", help="repo root")
    args = parser.parse_args()

    root = Path(args.root).resolve()

    if not (root / "client").is_dir() or not (root / "server").is_dir():
        print(f"ERROR: {root} does not look like the repo root "
              f"(client/ and server/ not found).")
        return 2

    planned = []   # (path, text, crlf, bom)
    failures = []

    print(f"Repo root: {root}")
    print("Mode:", "CHECK (no files written)" if args.check else "APPLY")
    print()

    for rel, content in NEW_FILES:
        path = root / rel
        if path.exists():
            existing, _, _ = read_text(path)
            if existing == content:
                print(f"{rel}\n  [skip ] already present")
                continue
            print(f"{rel}\n  [skip ] exists with different content, not overwritten")
            continue
        print(f"{rel}\n  [new  ] create")
        planned.append((path, content, False, False))

    for rel, old_sha, new_text in WHOLE_FILE:
        print(rel)
        try:
            path, text, crlf, bom, notes = plan_whole_file(root, rel, old_sha, new_text)
            print("\n".join(notes))
            if notes[0].startswith("  [apply]"):
                planned.append((path, text, crlf, bom))
        except Failure as error:
            print(f"  [FAIL ] {error}")
            failures.append(rel)

    for rel, edits in EDITS.items():
        print(rel)
        try:
            path, text, crlf, bom, notes = plan_edit_file(root, rel, edits)
            print("\n".join(notes))
            if any(n.startswith("  [apply]") for n in notes):
                planned.append((path, text, crlf, bom))
        except Failure as error:
            print(f"  [FAIL ] {error}")
            failures.append(rel)

    print()

    if failures:
        print("STOPPED: some files could not be patched safely:")
        for rel in failures:
            print("  -", rel)
        print("No file was written (all-or-nothing).")
        return 1

    if args.check:
        print(f"Check OK. {len(planned)} file(s) would be written.")
        return 0

    for path, text, crlf, bom in planned:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text(path, text, crlf, bom)

    print(f"Done. {len(planned)} file(s) written.")
    print()
    print("Stage ONLY these files (do not use 'git add .'):")
    for path, _, _, _ in planned:
        print("  git add", path.relative_to(root).as_posix())

    return 0


if __name__ == "__main__":
    sys.exit(main())