"""Phase 2 pipeline: label -> select -> split by engine -> scale -> save.

Run with:  python -m turborul.pipelines.preprocess
"""

from __future__ import annotations

from turborul.config import Config, load_config
from turborul.data.labeling import add_rul, add_test_labels
from turborul.data.load import load_and_cache
from turborul.data.split import split_by_engine
from turborul.features.scaling import apply_scaler, fit_scaler, save_scaler
from turborul.features.selection import FEATURE_COLS, select_columns


def run(cfg: Config | None = None) -> dict[str, int]:
    """Build processed train/val/test files and the fitted scaler. Returns row counts."""
    cfg = cfg or load_config()
    frames = load_and_cache(cfg)

    train = select_columns(add_rul(frames["train"], cfg.rul_cap), extra=["rul"])
    train_df, val_df = split_by_engine(train, cfg.val_fraction, cfg.random_seed)

    # Test: only the last observed cycle per engine has a label (from RUL_FD001.txt).
    test_last = select_columns(
        add_test_labels(frames["test"], frames["rul"], cfg.rul_cap),
        extra=["true_rul", "true_rul_capped"],
    )
    # Full test trajectories (unlabelled rows) are kept too, for windowing in Phase 5.
    test_full = select_columns(frames["test"])

    scaler = fit_scaler(train_df, FEATURE_COLS)  # fit on training engines ONLY
    out_dir = cfg.resolve(cfg.paths.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = cfg.dataset
    outputs = {
        "train": apply_scaler(train_df, scaler, FEATURE_COLS),
        "val": apply_scaler(val_df, scaler, FEATURE_COLS),
        "test_full": apply_scaler(test_full, scaler, FEATURE_COLS),
        "test_last": apply_scaler(test_last, scaler, FEATURE_COLS),
    }
    for name, df in outputs.items():
        df.to_parquet(out_dir / f"{name}_{ds}.parquet", index=False)
    save_scaler(scaler, cfg.resolve(cfg.paths.models_dir) / f"scaler_{ds}.joblib")
    return {name: len(df) for name, df in outputs.items()}


if __name__ == "__main__":
    for name, n in run().items():
        print(f"{name}: {n} rows")
