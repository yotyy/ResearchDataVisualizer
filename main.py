import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pathlib

from config import CONFIG
from csv_reader import read_csv_safely, find_test_csv
from two_dim_vector_calculator import dimensional_array, velocity_angles
from rose_graph_plotter import save_rose_to_subject_folder
from excel_summary import create_excel_summary


def one_subject_one_test(subject_index: int, test_index: int,
                         dim: str = "xy", smoothing: int = 1, bins: int = 18) -> dict:
    """1被験者・1テスト・1平面の統計値を計算"""
    csv_path = find_test_csv(subject_index, test_index)
    if csv_path is None:
        raise FileNotFoundError(f"Subject{subject_index} Test{test_index} のCSVが見つかりません。")

    df = read_csv_safely(csv_path)
    two_dim_array = dimensional_array(df, dim=dim)
    two_dim_angles = velocity_angles(two_dim_array, smoothing=smoothing)

    return {
        "angles": two_dim_angles,
        "subject_index": subject_index,
        "test_index": test_index,
        "dim": dim,
    }


def process_subject(subject_index: int, smoothing: int = 1, bins: int = 18) -> pd.DataFrame:
    """被験者ごとに全テスト＋3平面を処理し、rose_plotを保存"""
    cfg = CONFIG
    results = []
    out_base = cfg.BASE_ROOT / cfg.OUTPUT_DIRNAME
    out_base.mkdir(parents=True, exist_ok=True)

    for test_i in range(cfg.TESTS_PER_SUBJECT):
        for dim in ["xy", "zx", "zy"]:
            try:
                # === 角度計算 ===
                data = one_subject_one_test(subject_index, test_i, dim=dim, smoothing=smoothing, bins=bins)
                angles = data["angles"]

                # === 保存ディレクトリ ===
                mu, R, pval, out_png = save_rose_to_subject_folder(
                    angles_rad=angles,
                    subject_index=subject_index,
                    test_index=test_i,
                    base_out_dir=out_base,
                    bins=bins,
                    title=f"Subject {subject_index} Test {test_i} ({dim})",
                    normalize=False,
                    dim=dim,
                )

                results.append({
                    "subject_index": subject_index,
                    "test_index": test_i,
                    "dim": dim,
                    "mean_angle_deg": float(np.degrees(mu)),
                    "resultant_length_R": float(R),
                    "rayleigh_p": float(pval),
                    "png_path": str(out_png)
                })
                print(f"✅ Subject{subject_index} Test{test_i} [{dim}] → {out_png.name}")

            except FileNotFoundError as e:
                print(e)
            except ValueError as e:
                print(f"⚠️ Subject{subject_index} Test{test_i} [{dim}]: {e}")

    df = pd.DataFrame(results)
    if not df.empty:
        out_csv = out_base / f"Subject{subject_index}_summary.csv"
        df.to_csv(out_csv, index=False)
        print(f"📁 Summary saved: {out_csv}")
    else:
        print(f"⚠️ Subject{subject_index}: 有効データなし")

    return df


def main():
    cfg = CONFIG
    for subject_i in range(1, cfg.NUM_SUBJECTS + 1):
        process_subject(subject_i)
    plt.close("all")
    out_path = create_excel_summary(
        planes=("xy", "zx", "zy"),         # シート順
        subject_start=1,                    # 被験者は 1..NUM_SUBJECTS
        num_subjects=CONFIG.NUM_SUBJECTS,
        tests_per_subject=CONFIG.TESTS_PER_SUBJECT,
        image_scale=0.85,                   # 見た目で微調整OK
    )
    print(f"Excel summary saved → {out_path}")


if __name__ == "__main__":
    main()
