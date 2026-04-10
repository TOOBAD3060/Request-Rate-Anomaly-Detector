#!/usr/bin/env python3
# =========================================================
# Model  303: API Rate Abuse Detector
# Domain : Tech & Cybersecurity
# File   : api_rate_abuse_detector.onnx
# Output : rate_abuse_score
# =========================================================
# Detects API endpoint abuse and scraping from request pattern signals.
#
# Input features (shape [1, 5]):
#   [0] req_rate_norm                  — Requests per minute / 100
#   [1] endpoint_variety_inv           — 1 - unique endpoints / 20
#   [2] user_agent_bot                 — Bot user agent detected 0 or 1
#   [3] error_rate                     — HTTP error rate 0–1
#   [4] ip_age_inv                     — 1 - IP age days / 365
#
# Score < 0.5 → LEGITIMATE USE ✅
# Score ≥ 0.5 → ABUSE DETECTED 🚫
#
# Run : py run_api_rate_abuse_detector.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api_rate_abuse_detector.onnx")

print(f"\nLoading api_rate_abuse_detector.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "ABUSE DETECTED 🚫" if score >= 0.5 else "LEGITIMATE USE ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  API Rate Abuse Detector — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Normal user", "values": [0.1, 0.5, 0.0, 0.05, 0.1], "expected": "LEGITIMATE"},
    {"label": "Scraper", "values": [0.9, 0.9, 1.0, 0.2, 0.8], "expected": "ABUSE"},
    {"label": "Aggressive bot", "values": [0.8, 0.8, 1.0, 0.3, 0.9], "expected": "ABUSE"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: req_rate_norm, endpoint_variety_inv, user_agent_bot, error_rate, ip_age_inv\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
