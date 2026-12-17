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
