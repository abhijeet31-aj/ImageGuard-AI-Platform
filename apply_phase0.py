"""
apply_phase0.py  --  ImageGuard Phase 0 (safe fixes), CRLF-safe & anchor based.

Chalane ka tareeka (ImageGuard root folder se; PEHLE `git checkout -b phase0-fixes`):
    python apply_phase0.py

Har file ka <file>.bak backup banta hai. Jis file mein expected text nahi milta
use BINA badle chhod deta hai aur batata hai. Dobara chalane par jo lag chuka hai skip.

Kya lagta hai (har ek chhota aur alag hai):
  1  Deep Scan: verdict badalne par purani confidence/probabilities hata di jaati hain
  2  Trust Score: edit/AI verdict ke saath Trust kabhi 40+ nahi
  3  Result page: sirf final model ki confidence dikhti hai (doosre detector ki nahi)
  4  Model path ab env variable IMAGEGUARD_MODEL_DIR se (default pehle jaisa)
  5  app.py: har request par ela_output.jpg aur CSV logging ab OFF (opt-in)
  6  requirements.txt: torch, torchvision, transformers add
  7  Upload: file size limit (default 25 MB) + debug logs hataye
  8  /api/python/test-upload ab login maangta hai
  9  Python calls par timeout
 10  Login: "user not found" / "invalid password" ek hi message; register par password length check
 11  Server: CORS origin env se (CLIENT_ORIGIN), upload errors JSON mein
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class Skip(Exception):
    pass


def read(path):
    """Return (text with LF endings, had_crlf, encoding). Handles UTF-8, UTF-8 BOM
    and UTF-16 (PowerShell `pip freeze > requirements.txt` writes UTF-16)."""
    data = path.read_bytes()
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        encoding = "utf-16"
    elif data.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8-sig"
    else:
        encoding = "utf-8"
    raw = data.decode(encoding)
    crlf = "\r\n" in raw
    return raw.replace("\r\n", "\n"), crlf, encoding


def write(path, text, crlf, encoding):
    shutil.copyfile(path, str(path) + ".bak")
    out = text.replace("\n", "\r\n") if crlf else text
    path.write_bytes(out.encode(encoding))


def once(text, old, new, label):
    n = text.count(old)
    if n != 1:
        raise Skip(f"anchor '{label}': {n} baar mila (local code alag hai)")
    return text.replace(old, new)


def after_marker(text, marker, target, replacement, label):
    """Replace the first `target` that appears after `marker`."""
    i = text.find(marker)
    if i < 0:
        raise Skip(f"marker '{label}' nahi mila")
    j = text.find(target, i)
    if j < 0:
        raise Skip(f"target '{label}' nahi mila")
    return text[:j] + replacement + text[j + len(target):]


# ------------------------------------------------------------------ 1 final_fusion.py
def fix_final_fusion(t):
    if "deep_scan_override" in t:
        raise Skip("pehle se lagaa hua hai")
    return once(t,
'''        refined["recommendation"] = "AI Edited"

    else:''',
'''        refined["recommendation"] = "AI Edited"

        # The whole-image model's confidence, class probabilities and
        # reliability described the ORIGINAL verdict. They no longer describe
        # this one, so drop them instead of showing stale numbers (for example
        # "92.9% confidence" that was really the Authentic probability) next to
        # the new verdict. Deep Scan gives no calibrated probability.
        if final_analysis.get("prediction") != "Partially AI-Edited":
            refined["originalPrediction"] = final_analysis.get("prediction")
            refined["confidence"] = None
            refined["confidenceBasis"] = "deep_scan_override"
            refined["reliability"] = "Medium"
            refined.pop("classProbabilities", None)

    else:''', "deep scan override")


# ------------------------------------------------------------------ 2 trustScoreService.js
def fix_trust(t):
    if "Verdict/Trust consistency" in t:
        raise Skip("pehle se lagaa hua hai")
    return once(t,
'''    // --------------------------------------------------
    // RISK LEVEL''',
'''    // Verdict/Trust consistency: an "edited / AI" verdict can never come with
    // a trust score in the Medium or High band, whatever the source numbers
    // say (for example a Deep Scan override that has no class probabilities).
    if (
        ["AI Generated", "Manipulated", "Partially AI-Edited"].includes(
            finalAnalysis?.prediction
        )
    ) {
        trustScore = Math.min(trustScore, 39);
    }


    // --------------------------------------------------
    // RISK LEVEL''', "risk level marker")


# ------------------------------------------------------------------ 3 Result.jsx
def fix_result(t):
    if "isDeepScanOverride" in t:
        raise Skip("pehle se lagaa hua hai")
    t = once(t,
'''    const confidence = toPercent(
        finalAnalysis.confidence ??
        finalAnalysis.confidenceScore ??
        fusionAnalysis.confidence,
        1
    );''',
'''    // Use ONLY the final model's confidence. Never fall back to another
    // detector's confidence: that would mix numbers from different models.
    const rawConfidence =
        finalAnalysis.confidence ?? finalAnalysis.confidenceScore;

    const confidence =
        rawConfidence === null || rawConfidence === undefined
            ? null
            : toPercent(rawConfidence, 1);''', "confidence derivation")
    t = once(t,
'''    const shownConfidence = isNeedsReview ? null : confidence;''',
'''    // After a Deep Scan changes the verdict there is no calibrated confidence.
    const isDeepScanOverride =
        finalAnalysis.confidenceBasis === "deep_scan_override";
    const shownConfidence =
        isNeedsReview || isDeepScanOverride ? null : confidence;''', "shownConfidence")
    t = once(t,
'''                                    {isNeedsReview
                                        ? "Not enough evidence"
                                        : confidence === null''',
'''                                    {isNeedsReview
                                        ? "Not enough evidence"
                                        : isDeepScanOverride
                                        ? "Deep Scan (region evidence)"
                                        : confidence === null''', "confidence row")
    return t


# ------------------------------------------------------------------ 4 detector.py
def fix_detector(t):
    if "IMAGEGUARD_MODEL_DIR" in t:
        raise Skip("pehle se lagaa hua hai")
    t = once(t, "from pathlib import Path\n", "import os\nfrom pathlib import Path\n", "import os")
    t = once(t,
'MODEL_DIR = Path(r"D:\\ImageGuardML\\trained_model")',
'''# Folder containing the trained ViT (Community Forensics) weights.
# Override with the IMAGEGUARD_MODEL_DIR environment variable on other machines.
MODEL_DIR = Path(
    os.environ.get(
        "IMAGEGUARD_MODEL_DIR",
        r"D:\\ImageGuardML\\trained_model"
    )
)''', "MODEL_DIR")
    return t


# ------------------------------------------------------------------ 5 app.py
def fix_app(t):
    if "DEBUG_OUTPUT" in t:
        raise Skip("pehle se lagaa hua hai")
    t = once(t, "from pathlib import Path\nimport tempfile\nimport json\n",
                "import os\nfrom pathlib import Path\nimport tempfile\nimport json\n", "imports")
    t = once(t, "from utils.forgery_csv_logger import save_forgery_metrics\n",
'''from utils.forgery_csv_logger import save_forgery_metrics

# Per-request debug side effects (writing ela_output.jpg and appending to the
# training CSV logs). OFF by default: a shared output file races between
# concurrent users and live uploads should not leak into training CSVs.
# Set IMAGEGUARD_DEBUG_OUTPUT=1 to turn them back on.
DEBUG_OUTPUT = os.environ.get("IMAGEGUARD_DEBUG_OUTPUT", "0") == "1"
''', "debug flag")
    t = once(t,
'''    ela_preview = create_ela_preview(
        difference_image
    )

    ela_preview.save(
        "ela_output.jpg"
    )


    save_ela_metrics(
        filename=image.filename,
        category=category,
        mean_difference=ela_metrics["meanDifference"],
        max_difference=ela_metrics["maxDifference"],
        standard_deviation=ela_metrics["standardDeviation"]
    )
''',
'''    if DEBUG_OUTPUT:

        create_ela_preview(
            difference_image
        ).save(
            "ela_output.jpg"
        )

        save_ela_metrics(
            filename=image.filename,
            category=category,
            mean_difference=ela_metrics["meanDifference"],
            max_difference=ela_metrics["maxDifference"],
            standard_deviation=ela_metrics["standardDeviation"]
        )
''', "ela block")
    t = once(t,
'''    save_forgery_metrics(
        filename=image.filename,
        category=category,
        edge_density=forgery_analysis["edgeDensity"],
        noise_mean=forgery_analysis["noiseMean"],
        noise_std=forgery_analysis["noiseStd"],
        blur_score=forgery_analysis["blurScore"],
        sharpness_score=forgery_analysis["sharpnessScore"],
        block_average=forgery_analysis["blockSharpnessAverage"],
        block_std=forgery_analysis["blockSharpnessStd"]
    )
''',
'''    if DEBUG_OUTPUT:

        save_forgery_metrics(
            filename=image.filename,
            category=category,
            edge_density=forgery_analysis["edgeDensity"],
            noise_mean=forgery_analysis["noiseMean"],
            noise_std=forgery_analysis["noiseStd"],
            blur_score=forgery_analysis["blurScore"],
            sharpness_score=forgery_analysis["sharpnessScore"],
            block_average=forgery_analysis["blockSharpnessAverage"],
            block_std=forgery_analysis["blockSharpnessStd"]
        )
''', "forgery block")
    return t


# ------------------------------------------------------------------ 6 requirements.txt
def fix_requirements(t):
    if "torch" in t:
        raise Skip("pehle se lagaa hua hai")
    return t.rstrip("\n") + '''
# ViT detector dependencies (ai/detector.py). Pin exact versions from your
# working environment:  pip freeze | findstr /i "torch transformers"
torch
torchvision
transformers
'''


# ------------------------------------------------------------------ 7 uploadMiddleware.js
def fix_upload(t):
    if "MAX_UPLOAD_MB" in t:
        raise Skip("pehle se lagaa hua hai")
    i = t.find("const fileFilter = (req, file, cb) => {")
    if i < 0:
        raise Skip("fileFilter nahi mila")
    return t[:i] + '''// Maximum upload size in MB (override with the MAX_UPLOAD_MB env variable).
const MAX_UPLOAD_MB = Number(process.env.MAX_UPLOAD_MB) || 25;

const allowedExtensions = [
    ".jpg",
    ".jpeg",
    ".png",
];

const allowedMimeTypes = [
    "image/jpeg",
    "image/jpg",
    "image/png",
    "application/octet-stream",
];

const fileFilter = (req, file, cb) => {

    const extension = path.extname(file.originalname).toLowerCase();

    const extensionValid = allowedExtensions.includes(extension);
    const mimeValid = allowedMimeTypes.includes(file.mimetype);

    if (extensionValid && mimeValid) {
        cb(null, true);
    } else {
        cb(new Error("Only JPG, JPEG and PNG images are allowed."));
    }
};

const upload = multer({
    storage: storage,
    fileFilter: fileFilter,
    limits: {
        fileSize: MAX_UPLOAD_MB * 1024 * 1024,
    },
});

export default upload;
'''


# ------------------------------------------------------------------ 8 pythonRoutes.js
def fix_python_routes(t):
    if "protect" in t:
        raise Skip("pehle se lagaa hua hai")
    t = once(t, 'import upload from "../middleware/uploadMiddleware.js";\n',
                'import upload from "../middleware/uploadMiddleware.js";\nimport protect from "../middleware/authMiddleware.js";\n', "import")
    t = once(t, '    "/test-upload",\n    upload.single("image"),',
                '    "/test-upload",\n    protect,\n    upload.single("image"),', "test-upload route")
    return t


# ------------------------------------------------------------------ 9 pythonService.js
def fix_python_service(t):
    if "timeout:" in t:
        raise Skip("pehle se lagaa hua hai")
    t = after_marker(t, "/analyze-image", "headers: formData.getHeaders(),",
                     "headers: formData.getHeaders(),\n            timeout: 120000,", "analyze timeout")
    t = after_marker(t, "/deep-scan", "headers: formData.getHeaders(),",
                     "headers: formData.getHeaders(),\n            timeout: 300000,", "deep-scan timeout")
    return t


# ------------------------------------------------------------------ 10 authController.js
def fix_auth(t):
    if "Invalid email or password" in t:
        raise Skip("pehle se lagaa hua hai")
    t = once(t, "        const existingUser = await User.findOne({ email });",
'''        if (String(password).length < 6) {
            return res.status(400).json({
                success: false,
                message: "Password must be at least 6 characters",
            });
        }

        const existingUser = await User.findOne({ email });''', "password length")
    t = once(t,
'''            return res.status(404).json({
                success: false,
                message: "User not found",
            });''',
'''            return res.status(401).json({
                success: false,
                message: "Invalid email or password",
            });''', "user not found")
    t = once(t, 'message: "Invalid password",', 'message: "Invalid email or password",', "invalid password")
    return t


# ------------------------------------------------------------------ 11 server.js
def fix_server(t):
    if "CLIENT_ORIGIN" in t:
        raise Skip("pehle se lagaa hua hai")
    t = once(t, "app.use(cors());",
'''// Set CLIENT_ORIGIN (comma separated) to restrict CORS, e.g.
// CLIENT_ORIGIN=http://localhost:5173. If unset, behaviour is unchanged (open).
const corsOrigin = process.env.CLIENT_ORIGIN;
app.use(cors(corsOrigin ? { origin: corsOrigin.split(",") } : undefined));''', "cors")
    t = once(t, "const PORT = process.env.PORT || 5000;",
'''// JSON error responses (upload too large / wrong type) instead of an HTML 500.
app.use((err, req, res, next) => {

    if (!err) {
        return next();
    }

    if (err.code === "LIMIT_FILE_SIZE") {
        return res.status(413).json({
            success: false,
            message: "Image is too large.",
        });
    }

    const isUploadError =
        err.name === "MulterError" ||
        err.message === "Only JPG, JPEG and PNG images are allowed.";

    return res.status(isUploadError ? 400 : 500).json({
        success: false,
        message: err.message || "Server Error",
    });
});

const PORT = process.env.PORT || 5000;''', "error handler")
    return t


JOBS = [
    ("python-engine/services/final_fusion.py", fix_final_fusion),
    ("server/services/trustScoreService.js", fix_trust),
    ("client/src/pages/Result.jsx", fix_result),
    ("python-engine/ai/detector.py", fix_detector),
    ("python-engine/app.py", fix_app),
    ("python-engine/requirements.txt", fix_requirements),
    ("server/middleware/uploadMiddleware.js", fix_upload),
    ("server/routes/pythonRoutes.js", fix_python_routes),
    ("server/services/pythonService.js", fix_python_service),
    ("server/controllers/authController.js", fix_auth),
    ("server/server.js", fix_server),
]


def main():
    ok = skipped = 0
    for rel, fn in JOBS:
        path = ROOT / rel
        if not path.exists():
            print(f"[SKIP] {rel}: file nahi mili (script ImageGuard root folder mein chalao)")
            skipped += 1
            continue
        try:
            text, crlf, encoding = read(path)
            write(path, fn(text), crlf, encoding)
            print(f"[OK]   {rel}")
            ok += 1
        except Skip as e:
            print(f"[SKIP] {rel}: {e}")
            skipped += 1
        except Exception as e:  # noqa: BLE001 - ek file fail ho to baaki chalti rahein
            print(f"[ERROR] {rel}: {type(e).__name__}: {e}")
            skipped += 1
    print(f"\nDone: {ok} file(s) lagi, {skipped} skip.")


if __name__ == "__main__":
    main()