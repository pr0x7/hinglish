"""Compare paired Same/Other correctness at reversed context distances."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
SEEDS = (13, 42, 87)
BOOTSTRAPS = 2000


def main():
    turns = pd.read_csv(OUT / "turn_audit.csv", keep_default_na=False)
    if not turns.turn_id.is_unique:
        raise ValueError("Expected one row per target turn")
    rng = np.random.default_rng(2024)
    summary, by_seed = [], []
    for same_lag, other_lag in ((2, 1), (1, 2)):
        group = turns.loc[(turns.same_lag == same_lag) & (turns.other_lag == other_lag)]
        if group.empty:
            raise ValueError(f"No turns at distances {same_lag}, {other_lag}")
        hits = {}
        for condition in ("same", "other"):
            hits[condition] = np.column_stack([
                group[f"{condition}_{seed}"].eq(group.gold) for seed in SEEDS
            ]).astype(int)
        delta = hits["same"] - hits["other"]
        for col, seed in enumerate(SEEDS):
            by_seed.append(dict(same_lag=same_lag, other_lag=other_lag, seed=seed,
                turns=len(group), same_correct=hits["same"][:, col].sum(),
                other_correct=hits["other"][:, col].sum(), same_only=(delta[:, col] == 1).sum(),
                other_only=(delta[:, col] == -1).sum(), delta_pp=100 * delta[:, col].mean()))
        # Keep both predictions and all three fixed seeds together for every turn.
        paired = pd.DataFrame({"dialogue": group.dialogue_id, "delta": delta.mean(axis=1)})
        clusters = paired.groupby("dialogue").delta.agg(["sum", "size"])
        draws = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)),
                                size=BOOTSTRAPS)
        sample_delta = 100 * (draws @ clusters["sum"]) / (draws @ clusters["size"])
        lo, hi = np.quantile(sample_delta, [.025, .975])
        summary.append(dict(same_lag=same_lag, other_lag=other_lag, turns=len(group),
            dialogues=len(clusters), same_accuracy_pct=100 * hits["same"].mean(),
            other_accuracy_pct=100 * hits["other"].mean(), delta_pp=100 * delta.mean(),
            ci_low_pp=lo, ci_high_pp=hi))
    pd.DataFrame(by_seed).to_csv(OUT / "distance_sensitivity_by_seed.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(OUT / "distance_sensitivity.csv", index=False)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
