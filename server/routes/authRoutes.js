import express from "express";
import { registerUser, loginUser } from "../controllers/authController.js";

import {
    loginLimiter,
    registerLimiter
} from "../middleware/rateLimitMiddleware.js";

const router = express.Router();

// Register with rate limiting
router.post("/register", registerLimiter, registerUser);

// Login with rate limiting
router.post("/login", loginLimiter, loginUser);

export default router;