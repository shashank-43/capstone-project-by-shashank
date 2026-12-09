# Model card — ETA (delivery-time) model

## Model details
- **Name:** `eta_pipeline` (Lasso regression pipeline)
- **Version:** `eta_pipeline@29eb982a7a4e` (SHA-256 prefix of `models/eta_pipeline.joblib`)
- **Type:** `sklearn` Pipeline = `FunctionTransformer(build_features)` + imputer/scaler/one-hot (`drop="first"`) + `Lasso(alpha=0.01, random_state=42)`
- **Artifact:** `models/eta_pipeline.joblib` (3,537 bytes). The training restaurant frequency map is stored inside the pipeline.
- **Code:** `src/features.py`, `scripts/partB_eta_stage1.py`, `scripts/partB_eta_stage2.py`, `app/main.py`

## Intended use
- **Intended:** estimate delivery time in minutes for a placed Zomato-like food order, using only information known at order time (for ETA display / ops planning in this capstone).
- **Not intended:** real dispatch routing, rider assignment, or any safety-critical decision. Not validated on real Zomato data.

## Training data
- Synthetic dataset generated with seed 2026 (`data/generate_data.py`). No real customer/order data.
- Cleaned/split by `scripts/partA_clean_and_audit.py`: 12,400 raw rows -> 11,960 after cleaning; 9,568 train / 2,392 test (80/20, seed 42, stratified on `cancelled`).
- Target: `delivery_time_min`. Features used only at order time (leakage register excludes `cancelled`, `refund_issued`, and the target). `prep_time_min` and `rider_load` are kept because they are known at dispatch time.

## Evaluation (test split, single final evaluation)
| Metric | Value |
|---|---:|
| Baseline (train mean = 53.916607 min) test RMSE | 14.749624 min |
| Lasso test RMSE | 4.910342 min |
| Improvement vs baseline | 66.7% lower (target >= 30%) |
| Test MAE | 3.537458 min |
| Test R² | 0.889160 |
| Residual mean / std | -0.040815 / 4.911200 min |
| Median abs residual / P90 / P95 | 2.8269 / 7.2433 / 9.0887 min |

### By city (test)
| City | n | RMSE (min) | Residual std (min) |
|---|---:|---:|---:|
| Bengaluru | 518 | 4.6810 | 4.6854 |
| Delhi | 450 | 4.6666 | 4.6698 |
| Hyderabad | 426 | 4.9193 | 4.9250 |
| Mumbai | 525 | 4.8104 | 4.8148 |
| Pune | 473 | 5.4534 | 5.4454 |

### By distance band (test)
| Distance band | n | RMSE (min) | Residual std (min) |
|---|---:|---:|---:|
| short (<= 3 km) | 950 | 3.5897 | 3.5916 |
| medium (3-7 km) | 1021 | 4.1913 | 4.1922 |
| long (> 7 km) | 330 | 5.5730 | 5.5776 |
| distance missing | 91 | 13.7670 | 13.8314 |

## Limitations
- Trained on a synthetic, near-linear generator; real-world ETA error will be higher and less stable.
- Distance-missing rows are effectively unusable for point ETA (RMSE 13.77 min, close to baseline 14.75); the service should refuse or widen the promise when distance is unavailable.
- Error grows with distance (3.59 -> 5.57 min short->long), so a fixed-width ETA is misleading for long trips.
- Pune has the weakest city RMSE (5.45 min), partly due to a higher missing-distance share; no city-specific correction is learned.
- No calibration/interval output; the API returns a point estimate only.

## Ethical considerations
- An over-optimistic ETA harms customers and riders; under-promise or show a range for long/missing-distance cases.
- The model uses operational features (distance, prep time, rider load, weather) and not protected personal attributes; still monitor segment errors by city/distance.
- Do not use this synthetic-data model for real customer commitments without re-training and validation on real data.
