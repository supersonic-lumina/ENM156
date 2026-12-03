
"""
Checks SI-SDR in evaluate.py: scale invariance, noise level, DC offset, silent
signals and SI-SDRi.

  .venv/bin/python tests/test_si_sdr.py
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluate import add_improvement, by_name, compute_si_sdr, evaluate_model, mean_scores  # noqa: E402

failures: list[str] = []


def check(ok: bool, description: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {description}")
    if not ok:
        failures.append(description)


def main():
    x = np.array([1.0, -2.0, 3.0, -1.0])
    noise = np.array([0.2, -0.3, 0.1, 0.4])

    # 1. A perfect estimate should have a very high SI-SDR.
    perfect = compute_si_sdr(x, x)
    check(perfect > 100, "perfect signal has high SI-SDR")

    # 2. Doubling the estimated signal should not change SI-SDR.
    doubled = compute_si_sdr(x, 2 * x)
    check(np.isclose(perfect, doubled), "scale invariance: perfect signal")

    # 3. Scaling a noisy estimate should not change SI-SDR.
    noisy = compute_si_sdr(x, x + noise)
    scaled_noisy = compute_si_sdr(x, 3 * (x + noise))
    check(np.isclose(noisy, scaled_noisy), "scale invariance: noisy signal")

    # 4. More noise should give a lower SI-SDR.
    light_noise = compute_si_sdr(x, x + 0.1 * noise)
    heavy_noise = compute_si_sdr(x, x + 2.0 * noise)
    check(light_noise > heavy_noise, "more noise gives lower SI-SDR")

    # A DC offset should not change SI-SDR because the means are removed.
    check(np.isclose(compute_si_sdr(x, x + noise + 0.5), noisy), "DC offset is ignored")

    # 5. A silent reference has undefined SI-SDR.
    silent = np.zeros(4)
    result = compute_si_sdr(silent, silent)
    check(np.isnan(result), "silent reference returns nan")

    # SI-SDRi should be the mean improvement across clips.
    rows = [
        {"noisy": {"si_sdr": 5.0}, "denoised": {"si_sdr": 12.0}},
        {"noisy": {"si_sdr": 8.0}, "denoised": {"si_sdr": 11.0}},
    ]

    add_improvement(rows)
    improvements = [row["improvement"]["si_sdr"] for row in rows]
    check(np.isclose(np.mean(improvements), 5.0), "SI-SDRi is the mean improvement across clips")

    # A silent estimate should not produce an invalid division.
    x = np.array([1.0, -2.0, 3.0, -1.0])
    silent_estimate = np.zeros_like(x)

    result = compute_si_sdr(x, silent_estimate)

    check(np.isfinite(result) and result < 0, "silent estimate has a low finite SI-SDR")

    # Test that evaluate_model returns SI-SDRi correctly.
    clean = np.array([1.0, -2.0, 3.0, -1.0])
    noisy = clean + np.array([0.2, -0.3, 0.1, 0.4])

    def fake_score_pair(reference, estimate):
        return {"si_sdr": compute_si_sdr(reference, estimate)}

    # Replace the real scoring workers with a lightweight test version.
    with patch("evaluate.scorer", return_value=ThreadPoolExecutor(max_workers=1)):
        with patch("evaluate.score_pair", side_effect=fake_score_pair):
            results, fixed = evaluate_model(
                denoise_fn=lambda wav: clean.copy(),
                pairs=[(noisy, clean)],
            )

    expected = compute_si_sdr(clean, clean) - compute_si_sdr(clean, noisy)

    check(np.isclose(results["improvement"]["si_sdr"], expected), "evaluate_model returns correct SI-SDRi")

    check("denoised" in results and len(fixed) == 1, "evaluate_model returns results and cache data")

    # SI-SDRi should ignore clips with undefined scores.
    rows = [
        {"noisy": {"si_sdr": 5.0}, "denoised": {"si_sdr": 12.0}},
        {"noisy": {"si_sdr": np.nan}, "denoised": {"si_sdr": 10.0}},
    ]
    add_improvement(rows)
    improvements = [row["improvement"]["si_sdr"] for row in rows]
    check(np.isclose(np.nanmean(improvements), 7.0), "SI-SDRi ignores clips with undefined scores")

    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
