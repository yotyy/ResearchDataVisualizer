# config.py
import pathlib
from dataclasses import dataclass

# ── 設定（make_excel_image_grid.py と同じ思想） ──────────────────────────────
@dataclass
class Config:
    BASE_ROOT: pathlib.Path
    TEST_DATE: str = "250922"
    NUM_SUBJECTS: int = 7
    TESTS_PER_SUBJECT: int = 6
    SUBJECT_DIRNAME_FORMAT: str = "{date}-{i}"
    CSV_GLOB: str = "*.csv"
    OUTPUT_DIRNAME: str = "rose_plots"   # 出力先（BASE_ROOT配下）

# ここをあなたの環境に合わせて1回だけ定義（インスタンス！）
CONFIG = Config(
    BASE_ROOT=pathlib.Path("/Users/yotarosakamoto/My Drive/実験データ/250922_予備実験").expanduser().resolve(),
    TESTS_PER_SUBJECT=6,  # 必要数に変更
)