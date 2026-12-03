# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/b/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/badge.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![make.fun](https://make.fun/b/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/entries.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard)
[![make.fun](https://make.fun/b/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/prize.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A standard-library-only Python classifier that reads an irregularly sampled vibration series and reports its trend (sustained rise, step to a plateau, spike with recovery, no change, or insufficient data) plus the onset time of any change.
It separates inactive floor readings from active ones, applies the A/B/C insufficient-data guards first, fits step, rise and spike models in log space, and refines the onset with a bounded ramp fit so a slow noisy rise is dated by extrapolation while an accelerating rise falls back to the first detected departure.

Run it with:

```sh
python main.py
```

It reads `MAKEFUN_INPUT_DIR/<stem>.in` and writes `MAKEFUN_OUTPUT_DIR/<stem>.out`.

Referral code: 7wjbgvzy
