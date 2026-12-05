"""Tái lập NGUYÊN BẢN TensorFlow/Keras từ repo chính thức `engagenet/engagenet_baselines`.

Mục tiêu: Kiểm chứng công bằng mốc EmotiW 2023 (Val 65.54% / Test 62.00%) và EngageNet ICMI '23 (65.2%),
đồng thời tính đầy đủ 6 chỉ số (Accuracy, Macro-F1, UAR, QWK, MAE, ECE) trên nhiều random seeds (mean ± std).

Cấu hình nguyên bản từ `train.py` & `exp.ipynb` của `engagenet/engagenet_baselines`:
  - Lấy mẫu MARLIN: `max_len=9`, `hop = int(T / 9)` (`sample_mode="repo_hop"`), ngắn hơn 9 pad số 0.
  - Chuẩn hóa: `RobustScaler` fit trên `X_train.reshape(-1, 1024)` (mặc định giữ đúng bản gốc `preserve_pad_mask=False`,
    tức transform cả token pad 0 trước khi vào `PositionalEmbedding.compute_mask()`).
  - Kiến trúc `build_model()` thực tế trong `train.py`:
      `PositionalEmbedding(9, 1024)` -> **1 block** `TransformerEncoder(embed_dim=1024, dense_dim=8, num_heads=8)`
      với `MultiHeadAttention(num_heads=8, key_dim=1024, dropout=0.3)`, FFN `[Dense(8, gelu), Dense(1024)]`,
      Post-LN `LayerNormalization` -> `GlobalMaxPooling1D` -> `Dense(128, relu) -> Dropout(0.5) -> Dense(4, softmax)`.
  - Tối ưu & lịch dừng: `Adam(lr=1e-4)`, `sparse_categorical_crossentropy`, `batch_size=32`, `epochs=200`,
    `EarlyStopping(monitor="val_loss", patience=50)` & chọn checkpoint có `val_accuracy` cao nhất.
  - Tương thích cả Keras 2 và Keras 3 (Python 3.13 / TF >= 2.16 trên Kaggle).

Chạy nhanh trên Kaggle Notebook (thanh tiến trình ngang 1 dòng):
    from scripts.reproduce_original_keras_marlin import run_original_keras_marlin
    df_stats, df_runs = run_original_keras_marlin(seeds=(42, 123, 2024))
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from tqdm.auto import tqdm

try:
    from scripts import train_marlin_baseline as tmb
except ImportError:
    import train_marlin_baseline as tmb


def default_orig_out_dir() -> Path:
    """Return `/kaggle/working/marlin_original_keras` on Kaggle, else local outputs path."""
    kaggle_work = Path("/kaggle/working")
    if kaggle_work.is_dir():
        return kaggle_work / "marlin_original_keras"
    return Path("outputs/marlin_original_keras")


def sample_repo_hop(arr: np.ndarray, max_len: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Match `exp.ipynb` Cell 16 `sample(arr, max_len=9)` using `hop = int(T / 9)`."""
    return tmb.resample_sequence(arr, max_len=max_len, mode="repo_hop")


def apply_orig_robust_scaler(
    x_train: np.ndarray,
    m_train: np.ndarray,
    x_val: np.ndarray,
    m_val: np.ndarray,
    x_test: np.ndarray,
    m_test: np.ndarray,
    preserve_pad_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale `(N, L, D)` sequences via `RobustScaler`.

    When `preserve_pad_mask=False` (matching `data_prep.py` lines 148-151), fit and transform
    every timestep including padded zeros. When `True`, fit only valid tokens and re-zero pads.
    """
    if preserve_pad_mask:
        x_tr, x_va, x_te, _ = tmb.apply_feature_scaler(
            x_train, m_train, x_val, m_val, x_test, m_test, mode="robust"
        )
        return x_tr, x_va, x_te

    scaler = RobustScaler()
    scaler.fit(x_train.reshape(-1, x_train.shape[-1]))

    def _tr(x: np.ndarray) -> np.ndarray:
        n, l, d = x.shape
        out = scaler.transform(x.reshape(-1, d)).reshape(n, l, d).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    return _tr(x_train), _tr(x_val), _tr(x_test)


def _import_tf_keras():
    """Import TensorFlow and Keras lazily so non-TF helpers work in lightweight environments."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    return tf, keras, layers


def build_original_keras_marlin_model(
    seq_len: int = 9,
    feat_dim: int = 1024,
    dense_dim: int = 8,
    num_heads: int = 8,
    attn_dropout: float = 0.3,
    mlp_units: tuple[int, ...] = (128,),
    mlp_dropout: float = 0.5,
    n_classes: int = 4,
):
    """Build the exact `build_model()` Transformer from official `train.py` (Keras 2 & 3 safe)."""
    tf, keras, layers = _import_tf_keras()
    ops = getattr(keras, "ops", None)

    class PositionalEmbedding(layers.Layer):
        def __init__(self, sequence_length: int, output_dim: int, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.position_embeddings = layers.Embedding(
                input_dim=sequence_length, output_dim=output_dim
            )
            self.sequence_length = sequence_length
            self.output_dim = output_dim

        def call(self, inputs):
            if ops is not None:
                length = ops.shape(inputs)[1]
                positions = ops.arange(0, length, 1)
            else:
                length = tf.shape(inputs)[1]
                positions = tf.range(start=0, limit=length, delta=1)
            embedded_positions = self.position_embeddings(positions)
            return inputs + embedded_positions

        def compute_mask(self, inputs, mask=None):
            if ops is not None:
                return ops.any(ops.not_equal(inputs, 0.0), axis=-1)
            return tf.reduce_any(tf.cast(inputs, "bool"), axis=-1)

        def get_config(self) -> dict[str, Any]:
            cfg = super().get_config()
            cfg.update({"sequence_length": self.sequence_length, "output_dim": self.output_dim})
            return cfg

    class TransformerEncoder(layers.Layer):
        def __init__(self, embed_dim: int, ffn_dim: int, n_heads: int, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.embed_dim = embed_dim
            self.dense_dim = ffn_dim
            self.num_heads = n_heads
            self.attention = layers.MultiHeadAttention(
                num_heads=n_heads, key_dim=embed_dim, dropout=attn_dropout
            )
            self.dense_proj = keras.Sequential(
                [layers.Dense(ffn_dim, activation="gelu"), layers.Dense(embed_dim)]
            )
            self.layernorm_1 = layers.LayerNormalization()
            self.layernorm_2 = layers.LayerNormalization()

        def call(self, inputs, mask=None):
            if mask is not None:
                mask = ops.expand_dims(mask, axis=1) if ops is not None else mask[:, tf.newaxis, :]
            attention_output = self.attention(inputs, inputs, attention_mask=mask)
            proj_input = self.layernorm_1(inputs + attention_output)
            proj_output = self.dense_proj(proj_input)
            return self.layernorm_2(proj_input + proj_output)

        def get_config(self) -> dict[str, Any]:
            cfg = super().get_config()
            cfg.update({"embed_dim": self.embed_dim, "dense_dim": self.dense_dim, "num_heads": self.num_heads})
            return cfg

    inputs = keras.Input(shape=(seq_len, feat_dim))
    x = PositionalEmbedding(seq_len, feat_dim, name="frame_position_embedding")(inputs)
    x = TransformerEncoder(feat_dim, dense_dim, num_heads)(x)
    x = layers.GlobalMaxPooling1D()(x)
    for dim in mlp_units:
        x = layers.Dense(dim, activation="relu")(x)
        x = layers.Dropout(mlp_dropout)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)


def aggregate_seed_metrics(df_runs: pd.DataFrame) -> pd.DataFrame:
    """Compute `mean ± std` summary rows grouped by `(protocol, split)`."""
    metric_cols = ["acc_pct", "macro_f1", "uar", "qwk", "mae_expected", "ece"]
    rows: list[dict[str, Any]] = []
    for (proto, split), grp in df_runs.groupby(["protocol", "split"], sort=False):
        row: dict[str, Any] = {
            "protocol": proto,
            "split": split,
            "n_seeds": int(len(grp)),
            "params": int(grp["params"].iloc[0]),
            "mean_best_epoch": round(float(grp["best_epoch"].mean()), 1),
        }
        for col in metric_cols:
            mu = float(grp[col].mean())
            sd = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
            row[f"{col}_mean"] = round(mu, 2 if col == "acc_pct" else 4)
            row[f"{col}_std"] = round(sd, 2 if col == "acc_pct" else 4)
            row[col] = f"{mu:.2f} ± {sd:.2f}" if col == "acc_pct" else f"{mu:.4f} ± {sd:.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


def _run_single_keras_experiment(
    *,
    run_label: str,
    protocol_name: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_monitor: np.ndarray,
    y_monitor: np.ndarray,
    x_val_real: np.ndarray | None,
    y_val_real: np.ndarray | None,
    x_te: np.ndarray,
    y_te: np.ndarray,
    meta_val: pd.DataFrame | None,
    meta_test: pd.DataFrame,
    out_dir: Path,
    seed: int,
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    dense_dim: int,
    use_class_weight: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tf, keras, _ = _import_tf_keras()
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_original_keras_marlin_model(
        seq_len=int(x_tr.shape[1]),
        feat_dim=int(x_tr.shape[2]),
        dense_dim=dense_dim,
        num_heads=8,
        attn_dropout=0.3,
        mlp_units=(128,),
        mlp_dropout=0.5,
        n_classes=4,
    )
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        metrics=["accuracy"],
    )
    n_params = int(model.count_params())

    cw_dict = None
    if use_class_weight:
        total = float(len(y_tr))
        cw_dict = {
            int(k): float((1.0 / max((y_tr == k).sum(), 1)) * (total / 4.0))
            for k in np.unique(y_tr)
        }

    class _HorizontalTqdmCallback(keras.callbacks.Callback):
        """Render a single clean horizontal tqdm epoch bar and keep best val_accuracy weights."""

        def __init__(self, desc: str, total_epochs: int) -> None:
            super().__init__()
            self.desc = desc
            self.total_epochs = total_epochs
            self.bar: Any = None
            self.best_acc = -1.0
            self.best_epoch = 0
            self.best_weights: list[np.ndarray] | None = None
            self.history_rows: list[dict[str, Any]] = []

        def on_train_begin(self, logs=None) -> None:
            self.bar = tqdm(total=self.total_epochs, desc=self.desc, mininterval=0.5, leave=True)

        def on_epoch_end(self, epoch: int, logs=None) -> None:
            logs = logs or {}
            ep = epoch + 1
            val_acc = float(logs.get("val_accuracy", 0.0)) * 100.0
            tr_loss = float(logs.get("loss", 0.0))
            val_loss = float(logs.get("val_loss", 0.0))
            if val_acc > self.best_acc:
                self.best_acc = val_acc
                self.best_epoch = ep
                self.best_weights = self.model.get_weights()
            self.history_rows.append(
                {
                    "epoch": ep,
                    "train_loss": tr_loss,
                    "train_acc": float(logs.get("accuracy", 0.0)) * 100.0,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                }
            )
            if self.bar is not None:
                self.bar.update(1)
                self.bar.set_postfix(
                    loss=f"{tr_loss:.3f}",
                    mon_acc=f"{val_acc:.2f}%",
                    best=f"{self.best_acc:.2f}@{self.best_epoch}",
                    refresh=False,
                )

        def on_train_end(self, logs=None) -> None:
            if self.bar is not None:
                self.bar.close()

    cb_tqdm = _HorizontalTqdmCallback(run_label, epochs)
    cb_early = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=False,
    )

    model.fit(
        x_tr,
        y_tr,
        validation_data=(x_monitor, y_monitor),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[cb_early, cb_tqdm],
        class_weight=cw_dict,
        verbose=0,
    )

    if cb_tqdm.best_weights is not None:
        model.set_weights(cb_tqdm.best_weights)
    try:
        model.save_weights(str(out_dir / "best_model.weights.h5"))
    except Exception:
        pass

    val_metrics = None
    if x_val_real is not None and y_val_real is not None:
        probs_va = model.predict(x_val_real, batch_size=64, verbose=0)
        val_metrics = tmb.compute_metrics(y_val_real, probs_va)
        if meta_val is not None:
            tmb.save_predictions_csv(meta_val, probs_va, out_dir / "val_predictions.csv")
        tmb.save_confusion_matrix_png(
            np.array(val_metrics["confusion_matrix"]),
            f"Validation CM ({run_label}, ep={cb_tqdm.best_epoch})",
            out_dir / "confusion_matrix_val.png",
        )

    probs_te = model.predict(x_te, batch_size=64, verbose=0)
    test_metrics = tmb.compute_metrics(y_te, probs_te)
    tmb.save_predictions_csv(meta_test, probs_te, out_dir / "test_predictions.csv")
    tmb.save_confusion_matrix_png(
        np.array(test_metrics["confusion_matrix"]),
        f"Test CM ({run_label}, ep={cb_tqdm.best_epoch})",
        out_dir / "confusion_matrix_test.png",
    )

    pd.DataFrame(cb_tqdm.history_rows).to_csv(out_dir / "history.csv", index=False)

    summary = {
        "run_label": run_label,
        "protocol": protocol_name,
        "seed": seed,
        "trainable_params": n_params,
        "best_epoch": cb_tqdm.best_epoch,
        "stopped_epoch": len(cb_tqdm.history_rows),
        "validation": val_metrics,
        "test": test_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    for skey, slabel in (("validation", "Validation"), ("test", "Test")):
        m = summary.get(skey)
        if m is None:
            continue
        rows.append(
            {
                "protocol": protocol_name,
                "seed": seed,
                "split": slabel,
                "best_epoch": cb_tqdm.best_epoch,
                "stopped_epoch": len(cb_tqdm.history_rows),
                "params": n_params,
                "acc_pct": round(m["accuracy"], 2),
                "macro_f1": round(m["macro_f1"], 4),
                "uar": round(m["uar"], 4),
                "qwk": round(m["qwk"], 4),
                "mae_expected": round(m["mae_expected"], 4),
                "ece": round(m["ece"], 4),
            }
        )
    return summary, rows


def run_original_keras_marlin(
    data_root: str | Path = tmb.DEFAULT_KAGGLE_ROOT,
    out_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    seeds: tuple[int, ...] | list[int] = (42, 123, 2024),
    max_len: int = 9,
    sample_mode: str = "repo_hop",
    preserve_pad_mask: bool = False,
    dense_dim: int = 8,
    epochs: int = 200,
    patience: int = 50,
    batch_size: int = 32,
    lr: float = 1e-4,
    use_class_weight: bool = False,
    include_orig_leak: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce official Keras `train.py` MARLIN baseline across multiple seeds (`mean ± std`)."""
    tf, _, _ = _import_tf_keras()
    gpus = tf.config.list_physical_devices("GPU")
    root = Path(data_root)
    out_path = Path(out_dir) if out_dir is not None else default_orig_out_dir()
    out_path.mkdir(parents=True, exist_ok=True)
    cache_base = Path(cache_dir) if cache_dir is not None else (out_path / "cache")
    cache_file = cache_base / f"marlin_orig_L{max_len}_{sample_mode}.pt"

    print(
        f"TensorFlow {tf.__version__} | GPUs: {len(gpus)} | mode={sample_mode} | "
        f"preserve_pad_mask={preserve_pad_mask} | dense_dim={dense_dim} | Out: {out_path.resolve()}"
    )

    splits = tmb.load_or_cache_marlin_splits(
        data_root=root,
        max_len=max_len,
        sample_mode=sample_mode,
        cache_path=cache_file,
    )
    x_tr_raw, m_tr, y_tr, _, stats_tr = splits["Train"]
    x_va_raw, m_va, y_va, meta_va, stats_va = splits["Validation"]
    x_te_raw, m_te, y_te, meta_te, stats_te = splits["Test"]
    print(f"Dữ liệu MARLIN đã nạp: Train={stats_tr['loaded']}, Val={stats_va['loaded']}, Test={stats_te['loaded']}")

    x_tr, x_va, x_te = apply_orig_robust_scaler(
        x_tr_raw, m_tr, x_va_raw, m_va, x_te_raw, m_te, preserve_pad_mask=preserve_pad_mask
    )

    all_rows: list[dict[str, Any]] = []
    protocols = [("Keras-Orig (val=True, Clean)", False)]
    if include_orig_leak:
        protocols.append(("Keras-Orig (val=False, RepoDefault)", True))

    seed_bar = tqdm(
        [(p_name, is_leak, s) for p_name, is_leak in protocols for s in seeds],
        desc="Tổng tiến trình Keras Orig",
        mininterval=0.5,
    )
    for proto_name, is_leak, seed in seed_bar:
        seed_bar.set_postfix(proto="valFalse" if is_leak else "valTrue", seed=seed, refresh=False)
        if not is_leak:
            _, rows = _run_single_keras_experiment(
                run_label=f"OrigKeras(clean,seed={seed})",
                protocol_name=proto_name,
                x_tr=x_tr,
                y_tr=y_tr,
                x_monitor=x_va,
                y_monitor=y_va,
                x_val_real=x_va,
                y_val_real=y_va,
                x_te=x_te,
                y_te=y_te,
                meta_val=meta_va,
                meta_test=meta_te,
                out_dir=out_path / f"valTrue_seed{seed}",
                seed=seed,
                epochs=epochs,
                patience=patience,
                batch_size=batch_size,
                lr=lr,
                dense_dim=dense_dim,
                use_class_weight=use_class_weight,
            )
        else:
            # Mô phỏng y nguyên `val=False` trong `data_prep.py` + `train.py`: gộp Val đã scale vào Train và monitor Test
            x_tv = np.concatenate([x_tr, x_va], axis=0)
            y_tv = np.concatenate([y_tr, y_va], axis=0)
            _, rows = _run_single_keras_experiment(
                run_label=f"OrigKeras(valFalse,seed={seed})",
                protocol_name=proto_name,
                x_tr=x_tv,
                y_tr=y_tv,
                x_monitor=x_te,
                y_monitor=y_te,
                x_val_real=None,
                y_val_real=None,
                x_te=x_te,
                y_te=y_te,
                meta_val=None,
                meta_test=meta_te,
                out_dir=out_path / f"valFalse_seed{seed}",
                seed=seed,
                epochs=epochs,
                patience=patience,
                batch_size=batch_size,
                lr=lr,
                dense_dim=dense_dim,
                use_class_weight=use_class_weight,
            )
        all_rows.extend(rows)

    df_runs = pd.DataFrame(all_rows)
    df_stats = aggregate_seed_metrics(df_runs)
    df_runs.to_csv(out_path / "summary_per_seed.csv", index=False)
    df_stats.to_csv(out_path / "summary_mean_std.csv", index=False)

    print("\n=== TỔNG HỢP MEAN ± STD (TÁI LẬP KERAS GỐC EMOTIW '23 / ENGAGENET) ===")
    print(df_stats[["protocol", "split", "n_seeds", "acc_pct", "macro_f1", "uar", "qwk", "mae_expected", "ece"]].to_string(index=False))
    return df_stats, df_runs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for exact original Keras MARLIN reproduction."""
    ap = argparse.ArgumentParser(description="Tái lập nguyên bản Keras `train.py` MARLIN trên EngageNet")
    ap.add_argument("--data-root", type=Path, default=tmb.DEFAULT_KAGGLE_ROOT)
    ap.add_argument("--out-dir", type=Path, default=default_orig_out_dir())
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    ap.add_argument("--max-len", type=int, default=9)
    ap.add_argument("--sample-mode", choices=("repo_hop", "uniform"), default="repo_hop")
    ap.add_argument("--preserve-pad-mask", action="store_true")
    ap.add_argument("--dense-dim", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--use-class-weight", action="store_true")
    ap.add_argument("--include-orig-leak", action="store_true")
    args, _ = ap.parse_known_args(argv)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_original_keras_marlin(
        data_root=args.data_root,
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        seeds=args.seeds,
        max_len=args.max_len,
        sample_mode=args.sample_mode,
        preserve_pad_mask=args.preserve_pad_mask,
        dense_dim=args.dense_dim,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        use_class_weight=args.use_class_weight,
        include_orig_leak=args.include_orig_leak,
    )


if __name__ == "__main__":
    main()
