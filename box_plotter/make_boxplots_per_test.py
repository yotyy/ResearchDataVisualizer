#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_boxplots_per_test.py
---------------------------------
指定の被験者(Subject)フォルダにある CSV（rightX/rightY/rightZ）を読み、
各 Test ごとに X/Y/Z の 3 本の箱ひげ図（1枚のPNG）を出力します。

■ 例
$ python make_boxplots_per_test.py --subject 3
$ python make_boxplots_per_test.py --subject 3 --outdir out_pngs
$ python make_boxplots_per_test.py --subject 3 --csv-glob "*.csv"

フォルダ構成・設定は make_excel_image_grid.py と同様の想定です。
"""
from __future__ import annotations

import argparse
import pathlib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd
import matplotlib.pyplot as plt


# ── 設定（make_excel_image_grid.py と同じ思想） ──────────────────────────────
@dataclass
class Config:
    BASE_ROOT: pathlib.Path
    TEST_DATE: str
    NUM_SUBJECTS: int
    TESTS_PER_SUBJECT: int
    SUBJECT_DIRNAME_FORMAT: str = "{date}-{i}"
    CSV_GLOB: str = "*.csv"
    OUTPUT_DIRNAME: str = "boxplots_per_test"   # 出力先（BASE_ROOT配下）

# ====== 自環境に合わせて変更してください ======
CONFIG = Config(
    BASE_ROOT=pathlib.Path("/Users/yotarosakamoto/My Drive/実験データ/250922_予備実験").expanduser().resolve(),
    TEST_DATE="250922",
    NUM_SUBJECTS=7,
    TESTS_PER_SUBJECT=8,
)


# ── ヘルパ ─────────────────────────────────────────────────────────────────
def subject_dir(cfg: Config, subject_index: int) -> pathlib.Path:
    return cfg.BASE_ROOT / cfg.SUBJECT_DIRNAME_FORMAT.format(date=cfg.TEST_DATE, i=subject_index)


def read_csv_safely(p: pathlib.Path) -> pd.DataFrame:
    try:
        return pd.read_csv(p)
    except UnicodeDecodeError:
        return pd.read_csv(p, encoding="utf-8-sig")


def parse_test_index(p: pathlib.Path) -> Optional[int]:
    """ファイル名から TEST 番号を抽出（Test0 / TEST-3 / test_4 など）。見つからなければ None。"""
    m = re.search(r"[Tt]est[_-]?(\d+)", p.stem)
    return int(m.group(1)) if m else None


def ensure_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").dropna()


# ── 画像生成 ────────────────────────────────────────────────────────────────
def save_xyz_boxplot(x_vals, y_vals, z_vals, title: str, out_png: pathlib.Path):
    data = [x_vals, y_vals, z_vals]
    labels = ["X", "Y", "Z"]
    plt.figure(figsize=(6, 5))
    plt.boxplot(data, tick_labels=labels)
    plt.title(title)
    plt.xlabel("Axis")
    plt.ylabel("Value")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200)
    plt.close()


# ── メイン処理 ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, required=True, help="被験者番号（1..N）")
    ap.add_argument("--outdir", type=pathlib.Path, default=None,
                    help="出力先ディレクトリ（未指定なら BASE_ROOT/boxplots_per_test/Subject-<n>）")
    ap.add_argument("--csv-glob", type=str, default=None,
                    help="CSV探索パターン（既定: 設定の CSV_GLOB）")
    args = ap.parse_args()

    cfg = CONFIG
    if not (1 <= args.subject <= cfg.NUM_SUBJECTS):
        raise SystemExit(f"--subject は 1..{cfg.NUM_SUBJECTS} の範囲で指定してください")

    sdir = subject_dir(cfg, args.subject)
    csv_glob = args.csv_glob if args.csv_glob else cfg.CSV_GLOB
    csvs = sorted(sdir.glob(csv_glob))
    if not csvs:
        raise SystemExit(f"[ERR] CSV が見つかりませんでした: {sdir} ({csv_glob})")

    # Test番号 -> 複数CSV（あれば）
    by_test: Dict[int, List[pathlib.Path]] = {}
    for p in csvs:
        t = parse_test_index(p)
        if t is None:
            # Test番号なしはスキップ（必要なら別扱いに）
            continue
        by_test.setdefault(t, []).append(p)

    if not by_test:
        raise SystemExit("[ERR] ファイル名から Test 番号を抽出できませんでした（Test0 等を含めてください）。")

    # 出力先
    base_out = args.outdir if args.outdir else (cfg.BASE_ROOT / cfg.OUTPUT_DIRNAME / f"Subject-{args.subject}")
    base_out.mkdir(parents=True, exist_ok=True)

    # 各Testごとに X/Y/Z の箱ひげ図
    req_cols = {"rightX", "rightY", "rightZ"}
    for t in sorted(by_test.keys()):
        x_all, y_all, z_all = [], [], []
        for csv in by_test[t]:
            df = read_csv_safely(csv)
            if not req_cols.issubset(df.columns):
                continue
            x_all.append(ensure_numeric(df["rightX"]))
            y_all.append(ensure_numeric(df["rightY"]))
            z_all.append(ensure_numeric(df["rightZ"]))

        if not x_all:
            # 有効CSVなし
            continue

        # 複数CSVがあれば縦結合
        import pandas as pd
        x_vals = pd.concat(x_all, ignore_index=True)
        y_vals = pd.concat(y_all, ignore_index=True)
        z_vals = pd.concat(z_all, ignore_index=True)

        title = f"Subject-{args.subject}  Test{t}  (X/Y/Z)"
        out_png = base_out / f"Subject-{args.subject}_Test{t:02d}_box_xyz.png"
        save_xyz_boxplot(x_vals, y_vals, z_vals, title, out_png)

    print(f"[DONE] Saved per-test XYZ boxplots under: {base_out.resolve()}")


if __name__ == "__main__":
    main()
