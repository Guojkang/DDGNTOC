"""
DDGNTOC3 — 仅主模型：预处理（仅用 A 井统计）→ 在 A 井上训练 DDGNTOC+SAC → 预测 B/C 井并保存指标与 CSV。

用法（在 DDGNTOC3 目录下）:
  python run.py --config configs/ddgntoc.json

数据不在仓库内：将 CSV 放在本地（如 ./data/），编辑配置中的 well_a / well_b / well_c；
敏感路径可使用 configs/local.json（见 .gitignore），勿将含真实井名的配置提交远程。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.ddgn_trainer import train_ddgn
from src.metrics import all_metrics
from src.preprocess import apply_preprocessing_pipeline, build_preprocess_bundle_well_a
from src.utils import ensure_dir, load_config, set_seed


def read_well(path: Path, rename: dict) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns=rename)
    if "DEPTH" not in df.columns and "Pseudo_Depth" in df.columns:
        df = df.rename(columns={"Pseudo_Depth": "DEPTH"})
    if "R25" not in df.columns and "RS" in df.columns:
        df = df.rename(columns={"RS": "R25"})
    return df


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(ROOT / "configs" / "ddgntoc.json"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    dev = str(cfg.get("device", "cpu"))
    device = torch.device("cuda" if dev == "cuda" and torch.cuda.is_available() else "cpu")

    data = cfg["data"]
    rename = dict(data.get("rename_map", {}))
    log_cols = list(data["log_cols"])
    toc_col = str(data["toc_col"])
    depth_col = str(data.get("depth_col", "DEPTH"))

    out_root = ROOT / str(cfg["train"].get("save_dir", "outputs"))
    ensure_dir(out_root / "tables")
    ensure_dir(out_root / "predictions")
    ckpt_dir = out_root / "checkpoints"

    path_a = ROOT / str(data["well_a"])
    path_b = ROOT / str(data["well_b"])
    path_c = ROOT / str(data["well_c"])

    df_a = read_well(path_a, rename)
    df_b = read_well(path_b, rename)
    df_c = read_well(path_c, rename)

    bundle = build_preprocess_bundle_well_a(df_a, log_cols, depth_col, toc_col, cfg)
    (out_root / "tables" / "preprocess_bundle.json").write_text(
        json.dumps(bundle.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    A = apply_preprocessing_pipeline(df_a, bundle, cfg, do_rpca=True, do_interpolation=True, do_outlier=True)[0]
    B = apply_preprocessing_pipeline(df_b, bundle, cfg, do_rpca=True, do_interpolation=True, do_outlier=True)[0]
    C = apply_preprocessing_pipeline(df_c, bundle, cfg, do_rpca=True, do_interpolation=True, do_outlier=True)[0]

    logs_a = A[log_cols].to_numpy(np.float32)
    toc_a_n = A["TOC_norm"].to_numpy(np.float32)
    logs_b = B[log_cols].to_numpy(np.float32)
    logs_c = C[log_cols].to_numpy(np.float32)
    y_b = B["TOC_raw"].to_numpy(np.float64)
    y_c = C["TOC_raw"].to_numpy(np.float64)
    depth_b = B[depth_col].to_numpy(np.float64)
    depth_c = C[depth_col].to_numpy(np.float64)

    trainer = train_ddgn(logs_a, toc_a_n, bundle, cfg, device, ckpt_dir, use_nbf=True)

    pred_b, _ = trainer.predict_well(torch.tensor(logs_b, device=device), use_nbf=True)
    pred_c, _ = trainer.predict_well(torch.tensor(logs_c, device=device), use_nbf=True)

    rows = [
        {"Well": "B (independent test)", **all_metrics(y_b, pred_b)},
        {"Well": "C (external)", **all_metrics(y_c, pred_c)},
    ]
    pd.DataFrame(rows).to_csv(out_root / "tables" / "ddgntoc_metrics.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame({"DEPTH": depth_b, "TOC_true": y_b, "TOC_pred": pred_b}).to_csv(
        out_root / "predictions" / "Well_B_DDGNTOC.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame({"DEPTH": depth_c, "TOC_true": y_c, "TOC_pred": pred_c}).to_csv(
        out_root / "predictions" / "Well_C_DDGNTOC.csv", index=False, encoding="utf-8-sig"
    )

    print("Done. Outputs:", out_root)


if __name__ == "__main__":
    main()
