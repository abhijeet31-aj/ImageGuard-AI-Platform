import { useState } from "react";
import api from "../services/api";
import { toPercent, toTrustScore, legacyLabel } from "../utils/format";
import "./Result.css";

function confidenceLevel(confidence) {
    if (confidence === null) return "Not available";
    if (confidence >= 80) return "High";
    if (confidence >= 50) return "Medium";

    return "Low";
}

function trustLevel(score) {
    if (score === null) return "Not available";
    if (score >= 70) return "High";
    if (score >= 40) return "Medium";

    return "Low";
}

function displayClassification(classification) {
    switch (classification) {
        case "Authentic":
            return "Authentic";

        case "AI Generated":
            return "AI Generated";

        case "Manipulated":
            return "Digitally Manipulated";

        case "Partially AI-Edited":
            return "Partially AI Edited";

        case "Needs Review":
            return "Needs Review";

        default:
            return classification || "Needs Review";
    }
}

function getVerdict(classification) {
    switch (classification) {
        case "Authentic":
            return {
                tone: "ig-authentic",
                badge: "AUTHENTIC",
                title: "This image is likely authentic",
                description:
                    "ImageGuard did not find evidence of AI generation or digital editing. This is not proof of authenticity: no detector can fully confirm that an image is genuine.",
            };

        case "AI Generated":
            return {
                tone: "ig-ai-warning",
                badge: "AI GENERATED",
                title: "This image is likely AI generated",
                description:
                    "ImageGuard detected strong patterns associated with AI-generated image content.",
            };

        case "Manipulated":
            return {
                tone: "ig-ai-warning",
                badge: "DIGITALLY EDITED",
                title: "This image is likely digitally edited",
                description:
                    "ImageGuard detected signals suggesting that the image may have been digitally altered.",
            };

        case "Partially AI-Edited":
            return {
                tone: "ig-ai-warning",
                badge: "AI EDITED",
                title: "This image may be partially AI edited",
                description:
                    "Some areas of the image show signals that may indicate localized AI-based editing.",
            };

        default:
            return {
                tone: "ig-needs-review",
                badge: "NEEDS REVIEW",
                title: "This image needs further review",
                description:
                    "The available signals are not strong enough to provide a reliable conclusion.",
            };
    }
}

function getRecommendation(classification, confidence) {
    const hedge =
        confidence !== null && confidence < 60
            ? " Confidence is moderate, so treat this as likely rather than certain."
            : "";

    switch (classification) {
        case "Authentic":
            return "No evidence of AI generation or digital editing was found. This is not proof of authenticity, so verify the source for important uses." + hedge;

        case "AI Generated":
            return "This image shows strong signs of being AI-generated. Verify the original source before using or sharing it." + hedge;

        case "Manipulated":
            return "This image may have been digitally edited. Verify the original image or source before relying on it." + hedge;

        case "Partially AI-Edited":
            return "Some parts of this image may have been modified using AI. Review the original source before using it as evidence." + hedge;

        default:
            return "There is not enough evidence for a reliable conclusion. Verify the image through its original source or additional evidence.";
    }
}

function getAIContent(aiLikelihood) {
    if (aiLikelihood === null) {
        return {
            value: "Not available",
            description: "AI content could not be determined.",
        };
    }

    if (aiLikelihood >= 70) {
        return {
            value: "High",
            description:
                "Strong signals associated with AI-generated content were detected.",
        };
    }

    if (aiLikelihood >= 40) {
        return {
            value: "Moderate",
            description:
                "Some signals associated with AI-generated content were detected.",
        };
    }

    return {
        value: "Low",
        description:
            "The AI-generation detector found only limited signals of a fully AI-generated image. It cannot see local edits.",
    };
}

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

function getManipulationContent(manipulationLikelihood) {
    if (manipulationLikelihood === null) {
        return {
            value: "Not available",
            description: "Digital manipulation could not be determined.",
        };
    }

    if (manipulationLikelihood >= 70) {
        return {
            value: "Detected",
            description:
                "The analysis found signals suggesting digital alteration.",
        };
    }

    if (manipulationLikelihood >= 40) {
        return {
            value: "Possible",
            description:
                "Some signals may indicate digital alteration.",
        };
    }

    return {
        value: "No strong signal",
        description:
            "The classic-edit detector found no strong signal. It can miss clean edits and AI-based edits.",
    };
}

function Result({
    analysis,
    imagePreview,
    onBack,
    onAnalyzeAgain,
}) {
    const [deepScanLoading, setDeepScanLoading] = useState(false);
    const [deepScanError, setDeepScanError] = useState(null);
    const [deepScanReport, setDeepScanReport] = useState(null);

    /*
     * Keep the original working image flow:
     * Upload.jsx creates the preview and App.jsx passes it
     * to Result.jsx as imagePreview.
     */
    const report =
        deepScanReport ||
        analysis?.report ||
        {};

    /*
     * FinalAnalysis is the current 4-class result.
     * FusionAnalysis is only used for older records.
     */
    const finalAnalysis =
        report.finalAnalysis || {};

    const fusionAnalysis =
        report.fusionAnalysis || {};

    const classification =
        finalAnalysis.prediction ||
        legacyLabel(fusionAnalysis.prediction) ||
        "Needs Review";

    const verdict = getVerdict(classification);

    /*
     * AI LIKELIHOOD
     */
    const aiLikelihood = toPercent(
        finalAnalysis.aiLikelihood ??
        finalAnalysis.ai_likelihood ??
        report.aiDetection?.aiProbability ??
        report.aiDetection?.ai_probability ??
        fusionAnalysis.fusion_probability,
        1
    );

    /*
     * CONFIDENCE
     */
    // Use ONLY the final model's confidence. Never fall back to another
    // detector's confidence: that would mix numbers from different models.
    const rawConfidence =
        finalAnalysis.confidence ?? finalAnalysis.confidenceScore;

    const confidence =
        rawConfidence === null || rawConfidence === undefined
            ? null
            : toPercent(rawConfidence, 1);

    /*
     * MANIPULATION
     * This is used only as a simple user-facing indicator.
     */
    const manipulationLikelihood = toPercent(
        finalAnalysis.manipulationLikelihood ??
        finalAnalysis.manipulation_likelihood ??
        report.manipulationAnalysis?.manipulationProbability ??
        report.manipulationAnalysis?.manipulation_probability,
        1
    );

    /*
     * TRUST SCORE
     */
    // "Needs Review" means the evidence is inconclusive: do not show the
    // probability of the class that was downgraded as if it were a
    // confidence in the verdict.
    const isNeedsReview = classification === "Needs Review";
    // After a Deep Scan changes the verdict there is no calibrated confidence.
    const isDeepScanOverride =
        finalAnalysis.confidenceBasis === "deep_scan_override";
    const shownConfidence =
        isNeedsReview || isDeepScanOverride ? null : confidence;

    // Trust Score is already 0-100: do not pass it through toPercent().
    const trustScore = toTrustScore(
        report.trustScore ??
        analysis?.trustScore
    );

    const currentTrustLevel = trustLevel(trustScore);

    const aiContent = getAIContent(aiLikelihood);

    const manipulationContent =
        getManipulationContent(manipulationLikelihood);

    const metadataContent = getMetadataContent(report.metadataAnalysis);

    /*
     * Recommendation from backend is preferred.
     * Otherwise frontend fallback is used.
     */
    const recommendation = getRecommendation(classification, shownConfidence);

    /*
     * DEEP SCAN
     */
    const handleDeepScan = async () => {
        if (!analysis?._id) return;

        setDeepScanLoading(true);
        setDeepScanError(null);

        try {
            const token = localStorage.getItem("token");

            const response = await api.post(
                `/images/${analysis._id}/deep-scan`,
                {},
                {
                    headers: {
                        Authorization: `Bearer ${token}`,
                    },
                }
            );

            /*
             * Backend returns:
             * response.data.analysis
             */
            setDeepScanReport(
                response.data.analysis.report
            );

        } catch (error) {
            setDeepScanError(
                error?.response?.data?.message ||
                "Deep scan failed. Please try again."
            );
        } finally {
            setDeepScanLoading(false);
        }
    };

    return (
        <main className="ig-result-page">

            {/* HEADER */}
            <header className="ig-result-header">

                <button
                    className="ig-back-button"
                    onClick={onBack}
                >
                    ← Back to Dashboard
                </button>

                <div className="ig-result-brand">
                    <span className="ig-brand-mark">
                        IG
                    </span>

                    ImageGuard
                </div>

            </header>

            {/* CONTENT */}
            <section className="ig-result-content">

                <p className="ig-result-tagline">
                    AI-BASED IMAGE AUTHENTICITY ANALYSIS AND TRUST SCORE GENERATION
                </p>

                <h1>Image Analysis Result</h1>

                <div className="ig-analysis-shell">

                    {/* IMAGE PREVIEW */}
                    <section className="ig-image-panel">

                        <div className="ig-image-panel-heading">
                            <span className="ig-pulse-dot"></span>
                            Evidence Preview
                        </div>

                        {imagePreview ? (
                            <img
                                src={imagePreview}
                                alt="Analyzed image"
                            />
                        ) : (
                            <div className="ig-preview-empty">
                                Image preview unavailable
                            </div>
                        )}

                    </section>

                    {/* RESULT */}
                    <section className="ig-verdict-panel">

                        {/* MAIN VERDICT */}
                        <div
                            className={`ig-verdict ${verdict.tone}`}
                        >

                            <div>
                                <span>
                                    IMAGEGUARD VERDICT
                                </span>

                                <h2>
                                    {verdict.title}
                                </h2>

                                <p className="ig-verdict-description">
                                    {verdict.description}
                                </p>
                            </div>

                            <div className="ig-percentage">

                                <strong>
                                    {shownConfidence === null
                                        ? "—"
                                        : `${shownConfidence}%`}
                                </strong>

                                <small>
                                    {verdict.badge}
                                </small>

                            </div>

                        </div>

                        {/* SIMPLE RESULT DETAILS */}
                        <div className="ig-result-details">

                            {/* AI LIKELIHOOD */}
                            <div className="ig-detail-row">

                                <span>
                                    AI-generation detector (ViT)
                                </span>

                                <strong>
                                    {aiLikelihood === null
                                        ? "Not available"
                                        : `${aiLikelihood}%`}
                                </strong>

                            </div>

                            {/* CONFIDENCE */}
                            <div className="ig-detail-row">

                                <span>
                                    Confidence
                                </span>

                                <strong>
                                    {isNeedsReview
                                        ? "Not enough evidence"
                                        : isDeepScanOverride
                                        ? "Deep Scan (region evidence)"
                                        : confidence === null
                                        ? "Not available"
                                        : `${confidence}% (${confidenceLevel(
                                            confidence
                                        )})`}
                                </strong>

                            </div>

                            {/* CLASSIFICATION */}
                            <div className="ig-detail-row">

                                <span>
                                    Classification
                                </span>

                                <strong>
                                    {displayClassification(
                                        classification
                                    )}
                                </strong>

                            </div>

                            {/* TRUST SCORE */}
                            {trustScore !== null && (
                                <div className="ig-detail-row">

                                    <span>
                                        Trust Score
                                    </span>

                                    <strong>
                                        {trustScore}/100
                                    </strong>

                                </div>
                            )}

                            {/* TRUST LEVEL */}
                            {trustScore !== null && (
                                <div className="ig-detail-row">

                                    <span>
                                        Trust Level
                                    </span>

                                    <strong>
                                        {currentTrustLevel}
                                    </strong>

                                </div>
                            )}

                        </div>

                        {/* WHY THIS RESULT */}
                        <div className="ig-explanation-panel">

                            <h3>
                                Why this result?
                            </h3>

                            <p>
                                {verdict.description}
                            </p>

                            <p className="ig-detector-note">
                                The cards below show individual
                                detector signals. The verdict above
                                combines all evidence, so it can differ
                                from a single detector.
                            </p>

                            <div className="ig-simple-indicators">

                                {/* AI CONTENT */}
                                <div className="ig-simple-card">

                                    <span>
                                        AI-generation detector
                                    </span>

                                    <strong>
                                        {aiContent.value}
                                    </strong>

                                    <p>
                                        {aiContent.description}
                                    </p>

                                </div>

                                {/* MANIPULATION */}
                                <div className="ig-simple-card">

                                    <span>
                                        Classic-edit detector
                                    </span>

                                    <strong>
                                        {manipulationContent.value}
                                    </strong>

                                    <p>
                                        {manipulationContent.description}
                                    </p>

                                </div>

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

                            </div>

                        </div>

                        {/* RECOMMENDATION */}
                        <div className="ig-result-details">

                            <div className="ig-detail-row ig-recommendation">

                                <span>
                                    Recommendation
                                </span>

                                <strong>
                                    {recommendation}
                                </strong>

                            </div>

                        </div>

                        {/* DEEP SCAN */}
                        <div className="ig-deep-scan-panel">

                            <button
                                className="ig-deep-scan-button"
                                onClick={handleDeepScan}
                                disabled={deepScanLoading}
                            >
                                {deepScanLoading
                                    ? "Scanning regions…"
                                    : "Run Deep Scan (check for partial AI edits)"}
                            </button>

                            {deepScanError && (
                                <p className="ig-deep-scan-error">
                                    {deepScanError}
                                </p>
                            )}

                            {report.tileAnalysis && (
                                <div className="ig-deep-scan-results">

                                    <div className="ig-detail-row">

                                        <span>
                                            Deep Scan Result
                                        </span>

                                        <strong>
                                            {
                                                report.tileAnalysis
                                                    .tileVerdict
                                            }
                                        </strong>

                                    </div>

                                    <div className="ig-detail-row">

                                        <span>
                                            Regions Checked
                                        </span>

                                        <strong>
                                            {
                                                report.tileAnalysis
                                                    .tileCount
                                            }
                                        </strong>

                                    </div>

                                    {report.suspiciousRegions
                                        ?.length > 0 && (
                                            <div className="ig-detail-row">

                                                <span>
                                                    Suspicious Regions Found
                                                </span>

                                                <strong>
                                                    {
                                                        report
                                                            .suspiciousRegions
                                                            .length
                                                    }
                                                </strong>

                                            </div>
                                        )}

                                    {report.finalAnalysis
                                        ?.prediction ===
                                        "Partially AI-Edited" && (
                                            <p className="ig-deep-scan-warning">
                                                Some regions of this image
                                                may contain localized AI
                                                edits. Treat the image
                                                carefully and verify its
                                                original source.
                                            </p>
                                        )}

                                </div>
                            )}

                        </div>

                        {/* ANALYZE AGAIN */}
                        <button
                            className="ig-analyze-button"
                            onClick={onAnalyzeAgain}
                        >
                            Analyze New Image
                            <span>→</span>
                        </button>

                    </section>

                </div>

            </section>

        </main>
    );
}

export default Result;