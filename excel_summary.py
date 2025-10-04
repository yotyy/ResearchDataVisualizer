# excel_summary.py
from pathlib import Path
from typing import Sequence, Optional
import xlsxwriter
from config import CONFIG


def _png_path(base_out_dir: Path, subject: int, test: int, plane: str) -> Path:
    return (base_out_dir / f"Subject{subject}" / plane /
            f"Subject{subject}_Test{test}_rose.png")


def _ensure_parent(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)


def create_excel_summary(
    out_xlsx: Optional[Path] = None,
    planes: Sequence[str] = ("xy", "zx", "zy"),
    subject_start: int = 1,
    num_subjects: Optional[int] = None,
    tests_per_subject: Optional[int] = None,
    image_scale: float = 1.0,
    header_row: bool = True,
    header_col: bool = True,
    row_height: float = 320,   # ← 高さを固定（ポイント単位）
    col_width: float = 80,     # ← 横幅を固定（文字幅単位）
) -> Path:
    """
    画像を1:1比率で整列し、各planeを別シートに保存する。
    行高300pt・列幅50文字幅で固定。
    """
    cfg = CONFIG
    base_out_dir = cfg.BASE_ROOT / cfg.OUTPUT_DIRNAME
    if out_xlsx is None:
        out_xlsx = base_out_dir / "rose_summary.xlsx"
    else:
        out_xlsx = Path(out_xlsx)

    if num_subjects is None:
        num_subjects = cfg.NUM_SUBJECTS
    if tests_per_subject is None:
        tests_per_subject = cfg.TESTS_PER_SUBJECT

    _ensure_parent(out_xlsx)
    wb = xlsxwriter.Workbook(str(out_xlsx))
    fmt_header = wb.add_format({"bold": True, "align": "center", "valign": "vcenter", "bg_color": "#EEEEEE", "border": 1})
    fmt_na = wb.add_format({"align": "center", "valign": "vcenter", "font_color": "#888888", "italic": True})

    for plane in planes:
        ws = wb.add_worksheet(plane)

        # ヘッダ行・列位置
        start_row = 1 if header_row else 0
        start_col = 1 if header_col else 0

        # 列幅と行高を一括設定
        if header_col:
            ws.set_column(0, 0, 12)  # テスト名列
        ws.set_column(start_col, start_col + num_subjects - 1, col_width)

        # ヘッダ
        if header_row:
            if header_col:
                ws.write(0, 0, f"{cfg.TEST_DATE} / {plane}", fmt_header)
            for s in range(subject_start, subject_start + num_subjects):
                col = (s - subject_start) + start_col
                ws.write(0, col, f"Subject{s}", fmt_header)
        if header_col:
            for t in range(tests_per_subject):
                row = t + start_row
                ws.write(row, 0, f"Test{t}", fmt_header)

        # 画像挿入
        for t in range(tests_per_subject):
            row = t + start_row
            ws.set_row(row, row_height)  # ← 行の高さを固定
            for s in range(subject_start, subject_start + num_subjects):
                col = (s - subject_start) + start_col
                png = _png_path(base_out_dir, s, t, plane)
                if png.exists():
                    ws.insert_image(row, col, str(png), {
                        "x_scale": image_scale,
                        "y_scale": image_scale,
                        "x_offset": 4,
                        "y_offset": 4,
                        "positioning": 1,  # セル追従
                    })
                else:
                    ws.write(row, col, "N/A", fmt_na)

    wb.close()
    return out_xlsx
