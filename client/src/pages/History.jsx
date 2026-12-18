import { useEffect, useState } from "react";
import api from "../services/api";
import { toPercent, toTrustScore, legacyLabel } from "../utils/format";
import "./History.css";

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

function History({ onBack, onViewResult }) {
    const [analyses, setAnalyses] = useState([]);
    const [loading, setLoading] = useState(true);
    const [message, setMessage] = useState("");
    const [imageUrls, setImageUrls] = useState({});

    useEffect(() => {
        const loadHistory = async () => {
            try {
                const token = localStorage.getItem("token");

                const response = await api.get("/images/history", {
                    headers: {
                        Authorization: `Bearer ${token}`,
                    },
                });

                setAnalyses(response.data.analyses || []);
            } catch (error) {
                setMessage(
                    error.response?.data?.message ||
                    "Could not load analysis history."
                );
            } finally {
                setLoading(false);
            }
        };

        loadHistory();
    }, []);

    useEffect(() => {
        if (analyses.length === 0) {
            setImageUrls({});
            return;
        }

        let cancelled = false;
        const objectUrls = [];

        const loadImages = async () => {
            const token = localStorage.getItem("token");
            const urls = {};

            await Promise.all(
                analyses.map(async (analysis) => {
                    try {
                        const response = await api.get(
                            `/images/${analysis._id}/image`,
                            {
                                headers: {
                                    Authorization: `Bearer ${token}`,
                                },
                                responseType: "blob",
                            }
                        );

                        const objectUrl = URL.createObjectURL(response.data);

                        if (cancelled) {
                            URL.revokeObjectURL(objectUrl);
                            return;
                        }

                        urls[analysis._id] = objectUrl;
                        objectUrls.push(objectUrl);

                    } catch (error) {
                        console.error(
                            `Could not load image ${analysis._id}:`,
                            error
                        );
                    }
                })
            );

            if (!cancelled) {
                setImageUrls(urls);
            }
        };

        loadImages();

        return () => {
            cancelled = true;
            objectUrls.forEach((url) => URL.revokeObjectURL(url));
        };
    }, [analyses]);

    return (
        <main className="history-page">

            {/* HEADER */}
            <header className="history-header">

                <button
                    className="history-back-button"
                    onClick={onBack}
                >
                    ← Back to Dashboard
                </button>

                <div className="history-brand">
                    <span>IG</span>
                    ImageGuard
                </div>

            </header>

            {/* CONTENT */}
            <section className="history-content">

                <p className="history-eyebrow">
                    SAVED RESULTS
                </p>

                <h1>Analysis History</h1>

                <p className="history-description">
                    Review your previous image authenticity assessments.
                </p>

                {/* LOADING */}
                {loading && (
                    <p className="history-state">
                        Loading history...
                    </p>
                )}

                {/* ERROR */}
                {message && (
                    <p className="history-state error">
                        {message}
                    </p>
                )}

                {/* EMPTY */}
                {!loading &&
                    !message &&
                    analyses.length === 0 && (
                        <div className="empty-history">
                            <h2>No analysis yet</h2>

                            <p>
                                Upload an image to create your
                                first analysis result.
                            </p>
                        </div>
                    )}

                {/* HISTORY GRID */}
                {!loading &&
                    !message &&
                    analyses.length > 0 && (
                        <div className="history-grid">

                            {analyses.map((analysis) => {

                                const report =
                                    analysis.report || {};

                                /*
                                 * Current 4-class result first.
                                 * Old fusion result is fallback.
                                 */
                                const finalAnalysis =
                                    report.finalAnalysis || {};

                                const fusionAnalysis =
                                    report.fusionAnalysis || {};

                                const rawClassification =
                                    finalAnalysis.prediction ||
                                    legacyLabel(fusionAnalysis.prediction) ||
                                    "Needs Review";

                                const classification =
                                    displayClassification(
                                        rawClassification
                                    );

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

                                /* AI Likelihood */
                                const aiLikelihood =
                                    toPercent(
                                        finalAnalysis.aiLikelihood ??
                                        finalAnalysis.ai_likelihood ??
                                        report.aiDetection
                                            ?.aiProbability ??
                                        report.aiDetection
                                            ?.ai_probability,
                                        1
                                    );

                                /* Trust Score */
                                const trustScore = toTrustScore(
                                    report.trustScore ??
                                    analysis.trustScore
                                );

                                /* Uploaded image */
                                const imageUrl = imageUrls[analysis._id] || "";

                                return (
                                    <article
                                        className="history-card"
                                        key={analysis._id}
                                    >

                                        {/* IMAGE */}
                                        <div className="history-image">

                                            {imageUrl ? (
                                                <img
                                                    src={imageUrl}
                                                    alt="Analyzed upload"
                                                />
                                            ) : (
                                                <span>
                                                    Image unavailable
                                                </span>
                                            )}

                                        </div>

                                        {/* CARD CONTENT */}
                                        <div className="history-card-content">

                                            <p className="history-date">
                                                {new Date(
                                                    analysis.createdAt
                                                ).toLocaleDateString()}
                                            </p>

                                            <h2>
                                                {classification}
                                            </h2>

                                            {/* CONFIDENCE */}
                                            <p>
                                                Confidence:{" "}
                                                <strong>
                                                    {confidenceText}
                                                </strong>
                                            </p>

                                            {/* AI LIKELIHOOD */}
                                            {aiLikelihood !== null && (
                                                <p>
                                                    AI Likelihood:{" "}
                                                    <strong>
                                                        {aiLikelihood}%
                                                    </strong>
                                                </p>
                                            )}

                                            {/* TRUST SCORE */}
                                            {trustScore !== null && (
                                                <p>
                                                    Trust Score:{" "}
                                                    <strong>
                                                        {trustScore}/100
                                                    </strong>
                                                </p>
                                            )}

                                            <button
                                                onClick={() => onViewResult(analysis, imageUrl)}
                                                className="view-result-button"
                                                disabled={!imageUrl}
                                            >
                                                View Result →
                                            </button>

                                        </div>

                                    </article>
                                );
                            })}

                        </div>
                    )}

            </section>
        </main>
    );
}

export default History;