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
