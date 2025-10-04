import pandas as pd
import pathlib
import re
from dataclasses import dataclass
import numpy as np
from typing import Optional
from config import CONFIG

def subject_dir(subject_index: int) -> pathlib.Path:
    """被験者ごとのディレクトリパスを返す"""
    return CONFIG.BASE_ROOT / CONFIG.SUBJECT_DIRNAME_FORMAT.format(
        date=CONFIG.TEST_DATE, i=subject_index)

def find_test_csv(subject_index: int, test_index: int) -> pathlib.Path:
    """
    被験者フォルダ内から TestX に対応するCSVを検索し、最初に見つかったファイルを返す。
    例: /.../250922-6/250922-6_Test6_20250922_161451.csv
    """
    subj_dir = CONFIG.BASE_ROOT / CONFIG.SUBJECT_DIRNAME_FORMAT.format(
        date=CONFIG.TEST_DATE, i=subject_index
    )
    if not subj_dir.exists():
        raise FileNotFoundError(f"{subj_dir} が存在しません。")

    pattern = re.compile(rf".*Test{test_index}.*\.csv$", re.IGNORECASE)
    candidates = [p for p in subj_dir.glob("*.csv") if pattern.match(p.name)]
    if not candidates:
        raise FileNotFoundError(f"{subj_dir} に Test{test_index} のCSVが見つかりません。")

    # 通常は1件だけ想定だが、複数ある場合は最新ファイルを返す
    return max(candidates, key=lambda p: p.stat().st_mtime)

def read_csv_safely(p: pathlib.Path) -> pd.DataFrame:
    try:
        return pd.read_csv(p)
    except UnicodeDecodeError:
        return pd.read_csv(p, encoding="utf-8-sig")


def parse_test_index(p: pathlib.Path) -> Optional[int]:
    """ファイル名から TEST 番号を抽出（Test0 / TEST-3 / test_4 など）。見つからなければ None。"""
    m = re.search(r"[Tt]est[_-]?(\d+)", p.stem)
    return int(m.group(1)) if m else None
