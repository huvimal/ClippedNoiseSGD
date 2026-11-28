# ClippedNoiseSGD — measured local run

Actual clipped noisy logistic SGD mechanics on synthetic data. No privacy accountant, epsilon/delta claim or formal differential-privacy guarantee.

## Results

```json
{
  "operating_points": [
    {
      "noise_multiplier": 0,
      "accuracy": 0.88,
      "precision": 0.8522727272727273,
      "recall": 0.872093023255814,
      "f1": 0.8620689655172414,
      "average_precision": 0.9360747625639189,
      "fp": 13,
      "fn": 11,
      "cases": 200
    },
    {
      "noise_multiplier": 1,
      "accuracy": 0.88,
      "precision": 0.8604651162790697,
      "recall": 0.8604651162790697,
      "f1": 0.8604651162790697,
      "average_precision": 0.9371744516918846,
      "fp": 12,
      "fn": 12,
      "cases": 200
    },
    {
      "noise_multiplier": 4,
      "accuracy": 0.885,
      "precision": 0.8705882352941177,
      "recall": 0.8604651162790697,
      "f1": 0.8654970760233918,
      "average_precision": 0.9386556564263063,
      "fp": 11,
      "fn": 12,
      "cases": 200
    }
  ],
  "clip_norm": 1.0,
  "batch_size": 64,
  "steps": 100,
  "checks": [
    "Per-record gradients obey clipping bound",
    "Zero gradient remains zero"
  ],
  "scope": "Actual clipped noisy logistic SGD mechanics on synthetic data. No privacy accountant, epsilon/delta claim or formal differential-privacy guarantee."
}
```

Local experiment assertions passed. This does not establish production readiness or performance on real customer data. Source fingerprints and dependency versions are in results.json.
