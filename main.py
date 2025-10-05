# main.py
import argparse
from typing import Sequence, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import CONFIG
from csv_reader import read_csv_safely, find_test_csv
from rose_plotter.two_dim_vector_calculator import dimensional_array, velocity_angles
from rose_plotter.rose_graph_plotter import save_rose_to_subject_folder
from excel_summary import create_excel_summary
from clustering.features_and_clustering import (
    build_feature_table,
    build_feature_table_per_test,
    run_clustering,
    auto_k_sweep,
)

# Excel シート順にも使う平面の並び
PLANES: Sequence[str] = ("xy", "zx", "zy")


# ------------------------------------------------------------
# 1) 1被験者×1テスト×1平面：角度列を計算（プロットはしない）
# ------------------------------------------------------------
def one_subject_one_test(
    subject_index: int,
    test_index: int,
    dim: str = "xy",
    smoothing: int = 1,
    bins: int = 18,
) -> Dict:
    """
    1被験者・1テスト・1平面の角度列を返す（ローズ図はここでは生成しない）
    """
    csv_path = find_test_csv(subject_index, test_index)
    if csv_path is None:
        raise FileNotFoundError(f"Subject{subject_index} Test{test_index} のCSVが見つかりません。")

    df = read_csv_safely(csv_path)
    two_dim = dimensional_array(df, dim=dim)                # (N,2)
    angles = velocity_angles(two_dim, smoothing=smoothing)  # (N,)
    return {
        "angles": angles,
        "subject_index": subject_index,
        "test_index": test_index,
        "dim": dim,
    }


# ------------------------------------------------------------
# 2) 被験者単位で全テスト×3平面を処理し、PNG保存＋サマリーCSV
# ------------------------------------------------------------
def process_subject(subject_index: int, smoothing: int = 1, bins: int = 18) -> pd.DataFrame:
    """
    被験者ごとに全テスト＋3平面を処理し、rose_plot PNGを保存。
    角度統計（平均角・R・p）と画像パスのサマリーCSVも出力。
    """
    cfg = CONFIG
    results = []
    out_base = cfg.BASE_ROOT / cfg.OUTPUT_DIRNAME
    out_base.mkdir(parents=True, exist_ok=True)

    for test_i in range(cfg.TESTS_PER_SUBJECT):
        for dim in PLANES:
            try:
                rec = one_subject_one_test(subject_index, test_i, dim=dim, smoothing=smoothing, bins=bins)
                angles = rec["angles"]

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
                    "png_path": str(out_png),
                })
                print(f"✅ Subject{subject_index} Test{test_i} [{dim}] → {out_png.name}")

            except FileNotFoundError as e:
                print(e)
            except ValueError as e:
                # 角度が全NaNなど
                print(f"⚠️ Subject{subject_index} Test{test_i} [{dim}]: {e}")

    df = pd.DataFrame(results)
    if not df.empty:
        out_csv = out_base / f"Subject{subject_index}_summary.csv"
        df.to_csv(out_csv, index=False)
        print(f"📁 Summary saved: {out_csv}")
    else:
        print(f"⚠️ Subject{subject_index}: 有効データなし")

    return df


# ------------------------------------------------------------
# 3) CLI 引数
# ------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Polar histogram full pipeline")
    # 実行モード
    p.add_argument("--cluster-only", action="store_true",
                   help="ローズ図/Excelをスキップし、クラスタリングのみ実行")
    p.add_argument("--per-test", action="store_true",
                   help="TEST単位の特徴量＆クラスタリングも実行（cluster-onlyと併用可）")
    p.add_argument("--recompute-features", action="store_true",
                   help="features.csv が存在しても再計算する")

    # クラスタリング設定
    p.add_argument("--method", choices=["kmeans", "gmm", "dbscan"],
                   default="kmeans", help="クラスタリング手法")
    p.add_argument("-k", "--n-clusters", type=int, default=4,
                   help="k-means / GMM のクラスタ数（DBSCANでは無視）")
    p.add_argument("--k-min", type=int, default=2, help="auto_k_sweep の最小 k")
    p.add_argument("--k-max", type=int, default=10, help="auto_k_sweep の最大 k")

    # 解析設定
    p.add_argument("--bins", type=int, default=18, help="ローズ図ビン数（描画）")
    p.add_argument("--smoothing", type=int, default=1, help="位置平滑化の窓幅（奇数推奨）")

    return p.parse_args()


# ------------------------------------------------------------
# 4) メイン
# ------------------------------------------------------------
def main():
    args = parse_args()

    # ==========================
    # A) クラスタリングのみ実行
    # ==========================
    if args.cluster_only:
        features_path = CONFIG.BASE_ROOT / CONFIG.OUTPUT_DIRNAME / "features.csv"
        if args.recompute_features or (not features_path.exists()):
            df_feat = build_feature_table(
                planes=PLANES, bins_per_plane=24, smoothing=args.smoothing, save_csv=True
            )
        else:
            df_feat = pd.read_csv(features_path)

        # --- 個票（被験者×テスト）: auto_k_sweep → 本番クラスタ ---
        if args.method in ("kmeans", "gmm"):
            df_k = auto_k_sweep(
                df_features=df_feat,
                k_min=args.k_min, k_max=args.k_max,
                method=args.method,
                save_dir=(CONFIG.BASE_ROOT / CONFIG.OUTPUT_DIRNAME),
            )
            if df_k["silhouette"].notna().any():
                best_k = int(df_k.loc[df_k["silhouette"].idxmax(), "k"])
            else:
                best_k = args.n_clusters  # フォールバック
            print(f"🔍 Best k (individual records) = {best_k}")
            _ = run_clustering(
                df_feat,
                method=args.method,
                n_clusters=best_k,
                save_dir=(CONFIG.BASE_ROOT / "cluster_outputs"),
                title_suffix=f"_cli_autok{best_k}",
            )
        else:
            # DBSCAN は k が無いのでそのまま
            _ = run_clustering(
                df_feat,
                method=args.method,
                n_clusters=args.n_clusters,
                save_dir=(CONFIG.BASE_ROOT / "cluster_outputs"),
                title_suffix="_cli_dbscan",
            )

        # --- TEST単位（指定時）: auto_k_sweep → 本番 ---
        if args.per_test:
            df_test = build_feature_table_per_test(
                planes=PLANES, bins_per_plane=24, smoothing=args.smoothing,
                save_csv=True, out_name="features_by_test.csv"
            )
            if args.method in ("kmeans", "gmm"):
                dfk_t = auto_k_sweep(
                    df_features=df_test,
                    k_min=args.k_min, k_max=args.k_max,
                    method=args.method,
                    save_dir=(CONFIG.BASE_ROOT / CONFIG.OUTPUT_DIRNAME),
                )
                if dfk_t["silhouette"].notna().any():
                    best_k_t = int(dfk_t.loc[dfk_t["silhouette"].idxmax(), "k"])
                else:
                    best_k_t = args.n_clusters
                print(f"🔍 Best k (per-test) = {best_k_t}")
                _ = run_clustering(
                    df_test, method=args.method, n_clusters=best_k_t,
                    save_dir=(CONFIG.BASE_ROOT / "cluster_outputs"),
                    title_suffix=f"_per_test_cli_autok{best_k_t}",
                )
            else:
                _ = run_clustering(
                    df_test, method=args.method, n_clusters=args.n_clusters,
                    save_dir=(CONFIG.BASE_ROOT / "cluster_outputs"),
                    title_suffix="_per_test_cli_dbscan",
                )
        return  # クラスタ専用モード終了

    # ==========================
    # B) 通常フルパイプライン
    # ==========================
    cfg = CONFIG

    # 1) 各被験者のローズ図PNGとサマリーCSVを作成
    for subject_i in range(1, cfg.NUM_SUBJECTS + 1):
        process_subject(subject_i, smoothing=args.smoothing, bins=args.bins)
    plt.close("all")

    # 2) Excel サマリー（xy/zx/zy の 1:1 グリッド）
    out_xlsx = create_excel_summary(
        planes=PLANES,
        subject_start=1,
        num_subjects=CONFIG.NUM_SUBJECTS,
        tests_per_subject=CONFIG.TESTS_PER_SUBJECT,
        image_scale=0.85,  # 必要に応じて微調整
    )
    print(f"📘 Excel summary saved → {out_xlsx}")

    # 3) 個票（被験者×テスト）: 特徴量 → auto_k_sweep → 本番クラスタ
    df_feat = build_feature_table(
        planes=PLANES, bins_per_plane=24, smoothing=args.smoothing, save_csv=True
    )
    if args.method in ("kmeans", "gmm"):
        df_k = auto_k_sweep(
            df_features=df_feat,
            k_min=args.k_min, k_max=args.k_max,
            method=args.method,
            save_dir=(CONFIG.BASE_ROOT / CONFIG.OUTPUT_DIRNAME),
        )
        if df_k["silhouette"].notna().any():
            best_k = int(df_k.loc[df_k["silhouette"].idxmax(), "k"])
        else:
            best_k = 4  # 既定値にフォールバック
        print(f"🔍 Best k (individual records) = {best_k}")
        _ = run_clustering(
            df_feat, method=args.method, n_clusters=best_k,
            save_dir=(CONFIG.BASE_ROOT / "cluster_outputs"),
            title_suffix=f"_auto_autok{best_k}",
        )
    else:
        _ = run_clustering(
            df_feat, method=args.method, n_clusters=args.n_clusters,
            save_dir=(CONFIG.BASE_ROOT / "cluster_outputs"),
            title_suffix="_auto_dbscan",
        )

    # 4) （任意）TEST単位：特徴量 → auto_k_sweep → 本番クラスタ
    if args.per_test:
        df_test = build_feature_table_per_test(
            planes=PLANES, bins_per_plane=24, smoothing=args.smoothing,
            save_csv=True, out_name="features_by_test.csv"
        )
        if args.method in ("kmeans", "gmm"):
            dfk_t = auto_k_sweep(
                df_features=df_test,
                k_min=args.k_min, k_max=args.k_max,
                method=args.method,
                save_dir=(CONFIG.BASE_ROOT / CONFIG.OUTPUT_DIRNAME),
            )
            if dfk_t["silhouette"].notna().any():
                best_k_t = int(dfk_t.loc[dfk_t["silhouette"].idxmax(), "k"])
            else:
                best_k_t = 3
            print(f"🔍 Best k (per-test) = {best_k_t}")
            _ = run_clustering(
                df_test, method=args.method, n_clusters=best_k_t,
                save_dir=(CONFIG.BASE_ROOT / "cluster_outputs"),
                title_suffix=f"_per_test_auto_autok{best_k_t}",
            )
        else:
            _ = run_clustering(
                df_test, method=args.method, n_clusters=args.n_clusters,
                save_dir=(CONFIG.BASE_ROOT / "cluster_outputs"),
                title_suffix="_per_test_auto_dbscan",
            )


if __name__ == "__main__":
    main()
