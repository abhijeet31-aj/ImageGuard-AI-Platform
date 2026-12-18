import express from "express";
import protect from "../middleware/authMiddleware.js";
import upload from "../middleware/uploadMiddleware.js";
import {
    uploadImage,
    getAnalysisHistory,
    getAnalysisById,
    deepScanImage,
    getAnalysisImage
} from "../controllers/imageController.js";

import {
    uploadLimiter,
    deepScanLimiter
} from "../middleware/rateLimitMiddleware.js";

const router = express.Router();


// Upload Image
router.post(
    "/upload",
    protect,
    uploadLimiter,
    upload.single("image"),
    uploadImage
);

// Analysis History
router.get(
    "/history",
    protect,
    getAnalysisHistory
);

// Single Analysis Report
router.get(
    "/:id",
    protect,
    getAnalysisById
);

// Authenticated Image Access
router.get(
    "/:id/image",
    protect,
    getAnalysisImage
);

// Deep Scan (Phase 3 — on-demand patch/tile pipeline)
router.post(
    "/:id/deep-scan",
    protect,
    deepScanLimiter,
    deepScanImage
);

export default router;