
"""Tests for SI-SDR, including scale invariance and silent signals."""

import sys
from pathlib import Path

import numpy as np

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

# Allow importing evaluate.py from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluate import compute_sisnr, compute_si_snri, evaluate_model

failures = []


def check(ok, description):
    print(f"{'ok  ' if ok else 'FAIL'} {description}")
    if not ok:
        failures.append(description)


def main():
    x = np.array([1.0, -2.0, 3.0, -1.0])
    noise = np.array([0.2, -0.3, 0.1, 0.4])

    # 1. A perfect estimate should have a very high SI-SDR.
    perfect = compute_sisnr(x, x)
    check(perfect > 100, "perfect signal has high SI-SDR")

    # 2. Doubling the estimated signal should not change SI-SDR.
    doubled = compute_sisnr(x, 2 * x)
    check(np.isclose(perfect, doubled), "scale invariance: perfect signal")

    # 3. Scaling a noisy estimate should not change SI-SDR.
    noisy = compute_sisnr(x, x + noise)
    scaled_noisy = compute_sisnr(x, 3 * (x + noise))
    check(np.isclose(noisy, scaled_noisy), "scale invariance: noisy signal")

    # 4. More noise should give a lower SI-SDR.
    light_noise = compute_sisnr(x, x + 0.1 * noise)
    heavy_noise = compute_sisnr(x, x + 2.0 * noise)
    check(light_noise > heavy_noise,"more noise gives lower SI-SDR")

    # 5. A silent reference has undefined SI-SDR.
    silent = np.zeros(4)
    result = compute_sisnr(silent, silent)
    check(np.isnan(result), "silent reference returns nan")

    # SI-SDRi should be the mean improvement across clips.
    rows = [
        {"noisy": {"sisnr": 5.0}, "denoised": {"sisnr": 12.0}},
        {"noisy": {"sisnr": 8.0}, "denoised": {"sisnr": 11.0}},
    ]

    improvement = compute_si_snri(rows)

    check(
        np.isclose(improvement, 5.0),
        "SI-SDRi is the mean improvement across clips"
    )

    # A silent estimate should not produce an invalid division.
    x = np.array([1.0, -2.0, 3.0, -1.0])
    silent_estimate = np.zeros_like(x)

    result = compute_sisnr(x, silent_estimate)

    check(np.isfinite(result) and result < 0, "silent estimate has a low finite SI-SDR")

    # Test that evaluate_model returns SI-SDRi correctly.
    clean = np.array([1.0, -2.0, 3.0, -1.0])
    noisy = clean + np.array([0.2, -0.3, 0.1, 0.4])

    def fake_score_pair(reference, estimate):
        return {"sisnr": compute_sisnr(reference, estimate)}

    # Replace the real scoring workers with a lightweight test version.
    with patch("evaluate.scorer", return_value=ThreadPoolExecutor(max_workers=1)):
        with patch("evaluate.score_pair", side_effect=fake_score_pair):
            results, fixed, si_sdri = evaluate_model(
                denoise_fn=lambda wav: clean.copy(),
                pairs=[(noisy, clean)],
            )

    expected = compute_sisnr(clean, clean) - compute_sisnr(clean, noisy)

    check(np.isclose(si_sdri, expected), "evaluate_model returns correct SI-SDRi")

    check("denoised" in results and len(fixed) == 1, "evaluate_model returns results and cache data")

    # SI-SNRi should ignore clips with undefined scores.
    rows = [
        {"noisy": {"sisnr": 5.0}, "denoised": {"sisnr": 12.0}},
        {"noisy": {"sisnr": np.nan}, "denoised": {"sisnr": 10.0}},
    ]
    result = compute_si_snri(rows)
    check(np.isclose(result, 7.0), "SI-SNRi ignores clips with undefined scores")

    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
