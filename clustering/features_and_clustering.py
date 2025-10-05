# features_and_clustering.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import CONFIG
from csv_reader import read_csv_safely, find_test_csv
from rose_plotter.two_dim_vector_calculator import (
    dimensional_array,
    velocity_angles,
    circular_stats,
)

# ======================================================================
# 角度 → 特徴量
# ======================================================================

def angles_to_features(
    angles_rad: np.ndarray,
    bins: int = 24,
    eps: float = 1e-12,
    prefix: str = "",
) -> Dict[str, float]:
    """
    角度系列（rad, NaN混在可）から特徴量を抽出して返す。
      - 円統計: mu, R, circular variance
      - 高調波: R2, R3
      - 分布: 0..2π の相対ヒストグラム（bins個）
      - エントロピー
    """
    a = np.asarray(angles_rad, float)
    a = a[~np.isnan(a)]
    out: Dict[str, float] = {}

    if a.size == 0:
        out.update({
            f"{prefix}mu": np.nan,
            f"{prefix}R": np.nan,
            f"{prefix}circ_var": np.nan,
            f"{prefix}R2": np.nan,
            f"{prefix}R3": np.nan,
            f"{prefix}entropy": np.nan,
        })
        for i in range(bins):
            out[f"{prefix}hist_{i:02d}"] = 0.0
        return out

    # 円統計（一次）
    mu, R, _ = circular_stats(a)
    circ_var = 1.0 - R

    # 高調波（多峰性/対称性）
    def Rk(k: int) -> float:
        z = np.exp(1j * k * a)
        return float(np.abs(np.mean(z)))
    R2, R3 = Rk(2), Rk(3)

    # 0..2π に折り畳み、相対度数
    a2 = np.mod(a, 2 * np.pi)
    hist, _ = np.histogram(a2, bins=bins, range=(0, 2 * np.pi))
    hist = hist.astype(float)
    if hist.sum() > 0:
        hist = hist / hist.sum()

    # エントロピー（ゼロ割れ防止）
    p = np.clip(hist, eps, None)
    p = p / p.sum()
    entropy = float(-(p * np.log(p)).sum())

    out.update({
        f"{prefix}mu": float(mu),
        f"{prefix}R": float(R),
        f"{prefix}circ_var": float(circ_var),
        f"{prefix}R2": float(R2),
        f"{prefix}R3": float(R3),
        f"{prefix}entropy": float(entropy),
    })
    for i, v in enumerate(hist):
        out[f"{prefix}hist_{i:02d}"] = float(v)
    return out


# ======================================================================
# 角度の準備（被験者×テスト×平面）
# ======================================================================

def _angles_for_subject_test_plane(
    subject_index: int,
    test_index: int,
    plane: str,
    smoothing: int = 1,
) -> np.ndarray:
    """1被験者×1テスト×1平面の角度列（NaN含む可）。失敗時は空配列。"""
    try:
        csv_path = find_test_csv(subject_index, test_index)
        df = read_csv_safely(csv_path)
        xy = dimensional_array(df, dim=plane)            # (N,2)
        ang = velocity_angles(xy, smoothing=smoothing)   # (N,)
        return ang
    except Exception as e:
        print(f"[WARN] angles load failed: S{subject_index} T{test_index} {plane} -> {e}")
        return np.array([], dtype=float)


def _concat_angles_over_subjects(
    test_index: int,
    plane: str,
    subjects: Iterable[int],
    smoothing: int = 1,
) -> np.ndarray:
    """同一テスト×平面で全被験者を縦連結。"""
    lst = []
    for s in subjects:
        a = _angles_for_subject_test_plane(s, test_index, plane, smoothing=smoothing)
        if a.size > 0:
            lst.append(a)
    if not lst:
        return np.array([], dtype=float)
    return np.concatenate(lst, axis=0)


# ======================================================================
# 特徴量テーブルの作成
# ======================================================================

def compute_features_for_subject_test(
    subject_index: int,
    test_index: int,
    planes: Sequence[str] = ("xy", "zx", "zy"),
    bins_per_plane: int = 24,
    smoothing: int = 1,
) -> Optional[Dict[str, float]]:
    """
    1被験者×1テストの各平面特徴量を連結して返す。全欠損なら None。
    """
    try:
        csv_path = find_test_csv(subject_index, test_index)
    except FileNotFoundError as e:
        print(e)
        return None

    df = read_csv_safely(csv_path)
    row: Dict[str, float] = {
        "subject_index": subject_index,
        "test_index": test_index,
        "csv_path": str(csv_path),
    }

    any_valid = False
    for dim in planes:
        try:
            xy = dimensional_array(df, dim=dim)
            ang = velocity_angles(xy, smoothing=smoothing)
            if np.sum(~np.isnan(ang)) > 0:
                any_valid = True
            feats = angles_to_features(ang, bins=bins_per_plane, prefix=f"{dim}_")
            row.update(feats)
        except Exception as e:
            print(f"[WARN] Subject{subject_index} Test{test_index} dim={dim}: {e}")
            feats = angles_to_features(np.array([np.nan]), bins=bins_per_plane, prefix=f"{dim}_")
            row.update(feats)

    return row if any_valid else None


def build_feature_table(
    planes: Sequence[str] = ("xy", "zx", "zy"),
    bins_per_plane: int = 24,
    smoothing: int = 1,
    subjects: Optional[Sequence[int]] = None,
    tests: Optional[Sequence[int]] = None,
    save_csv: bool = True,
    out_name: str = "features.csv",
) -> pd.DataFrame:
    """
    全被験者×全テスト（または指定集合）について特徴量テーブルを作成。
    """
    cfg = CONFIG
    if subjects is None:
        subjects = list(range(1, cfg.NUM_SUBJECTS + 1))
    if tests is None:
        tests = list(range(cfg.TESTS_PER_SUBJECT))  # 0始まり

    rows: List[Dict[str, float]] = []
    for s in subjects:
        for t in tests:
            rec = compute_features_for_subject_test(
                s, t, planes=planes, bins_per_plane=bins_per_plane, smoothing=smoothing
            )
            if rec is not None:
                rows.append(rec)

    df = pd.DataFrame(rows).sort_values(["subject_index", "test_index"]).reset_index(drop=True)

    if save_csv:
        out_dir = cfg.BASE_ROOT / cfg.OUTPUT_DIRNAME
        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / out_name
        df.to_csv(out_csv, index=False)
        print(f"[OK] Features saved → {out_csv}")
    return df


def build_feature_table_per_test(
    planes: Sequence[str] = ("xy", "zx", "zy"),
    bins_per_plane: int = 24,
    smoothing: int = 1,
    subjects: Optional[Sequence[int]] = None,
    tests: Optional[Sequence[int]] = None,
    save_csv: bool = True,
    out_name: str = "features_by_test.csv",
) -> pd.DataFrame:
    """
    ★ 各 TEST ごとに（全被験者の角度を結合してから）特徴量を作る。
      出力: test_index, 各平面の N_*, mu, R, R2, R3, entropy, hist_*
    """
    cfg = CONFIG
    if subjects is None:
        subjects = list(range(1, cfg.NUM_SUBJECTS + 1))
    if tests is None:
        tests = list(range(cfg.TESTS_PER_SUBJECT))

    rows = []
    for t in tests:
        row: Dict[str, float] = {"test_index": t}
        any_valid = False
        for plane in planes:
            a = _concat_angles_over_subjects(test_index=t, plane=plane, subjects=subjects, smoothing=smoothing)
            n_valid = int(np.sum(~np.isnan(a))) if a.size > 0 else 0
            row[f"N_{plane}"] = n_valid

            feats = angles_to_features(a, bins=bins_per_plane, prefix=f"{plane}_")
            row.update(feats)
            if n_valid > 0:
                any_valid = True
        if any_valid:
            rows.append(row)

    df = pd.DataFrame(rows).sort_values("test_index").reset_index(drop=True)

    if save_csv:
        out_dir = cfg.BASE_ROOT / cfg.OUTPUT_DIRNAME
        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / out_name
        df.to_csv(out_csv, index=False)
        print(f"[OK] Per-test features saved → {out_csv}")

    return df


# ======================================================================
# PCA ダイアグノスティクス（寄与率・loading・トップN可視化）
# ======================================================================

def _standardize_fillna(X: np.ndarray) -> np.ndarray:
    """列平均でNaNを埋め、StandardScaler で標準化。"""
    from sklearn.preprocessing import StandardScaler
    col_means = np.nanmean(X, axis=0)
    inds = np.where(np.isnan(X))
    X = X.copy()
    X[inds] = np.take(col_means, inds[1])
    return StandardScaler().fit_transform(X)


def pca_report(
    df_features: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    pca_dims: int = 2,
    save_dir: Optional[Path] = None,
    prefix: str = "",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    標準化→PCA→寄与率＆loading（全特徴×PC）をCSV保存。
    return: (variance_df, loadings_df)
    """
    from sklearn.decomposition import PCA

    if feature_cols is None:
        feature_cols = [c for c in df_features.columns if c not in ("subject_index", "test_index", "csv_path")]

    X = df_features[feature_cols].astype(float).values
    Xs = _standardize_fillna(X)

    pca = PCA(n_components=pca_dims, random_state=0)
    _ = pca.fit_transform(Xs)

    variance_df = pd.DataFrame({
        "PC": [f"PC{i+1}" for i in range(pca_dims)],
        "explained_variance_ratio": pca.explained_variance_ratio_
    })
    loadings_df = pd.DataFrame(
        pca.components_.T,
        index=feature_cols,
        columns=[f"PC{i+1}" for i in range(pca_dims)]
    )

    if save_dir is None:
        save_dir = CONFIG.BASE_ROOT / CONFIG.OUTPUT_DIRNAME
    save_dir.mkdir(parents=True, exist_ok=True)
    if prefix:
        prefix = f"{prefix}_"

    variance_df.to_csv(save_dir / f"{prefix}pca_variance.csv", index=False)
    loadings_df.to_csv(save_dir / f"{prefix}pca_loadings.csv")
    print(f"[OK] PCA variance saved → {save_dir / f'{prefix}pca_variance.csv'}")
    print(f"[OK] PCA loadings saved → {save_dir / f'{prefix}pca_loadings.csv'}")
    return variance_df, loadings_df


def pca_top_loadings(
    df_features: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    pca_dims: int = 2,
    top_n: int = 15,
    save_dir: Optional[Path] = None,
    prefix: str = "",
    plot: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    PCA loading の絶対値が大きい順に PC1/PC2 のトップNを出力（CSV＋横棒図）。
    return: (variance_df, loadings_df, top_report_df)
    """
    from sklearn.decomposition import PCA

    if feature_cols is None:
        feature_cols = [c for c in df_features.columns if c not in ("subject_index", "test_index", "csv_path")]

    X = df_features[feature_cols].astype(float).values
    Xs = _standardize_fillna(X)

    pca = PCA(n_components=pca_dims, random_state=0)
    _ = pca.fit_transform(Xs)

    variance_df = pd.DataFrame({
        "PC": [f"PC{i+1}" for i in range(pca_dims)],
        "explained_variance_ratio": pca.explained_variance_ratio_,
    })
    loadings_df = pd.DataFrame(
        pca.components_.T,
        index=feature_cols,
        columns=[f"PC{i+1}" for i in range(pca_dims)]
    )

    if save_dir is None:
        save_dir = CONFIG.BASE_ROOT / CONFIG.OUTPUT_DIRNAME
    save_dir.mkdir(parents=True, exist_ok=True)
    if prefix:
        prefix = f"{prefix}_"

    # PC1/PC2 トップN
    tops = []
    for pc_name in ["PC1", "PC2"]:
        s = loadings_df[pc_name]
        order = s.abs().sort_values(ascending=False).head(top_n).index
        df_top = pd.DataFrame({
            "feature": order,
            "loading": s.loc[order].values,
        })
        df_top["abs_loading"] = df_top["loading"].abs()
        df_top["sign"] = np.sign(df_top["loading"]).astype(int)
        df_top["PC"] = pc_name
        tops.append(df_top)

        csv_path = save_dir / f"{prefix}pca_{pc_name}_top{top_n}.csv"
        df_top.to_csv(csv_path, index=False)
        print(f"[OK] {pc_name} top{top_n} saved → {csv_path}")

        if plot:
            plt.figure(figsize=(7, 6))
            plt.barh(df_top["feature"][::-1], df_top["loading"][::-1])
            plt.axvline(0, color="k", linewidth=0.8)
            plt.title(f"{pc_name} loadings (top {top_n})")
            plt.tight_layout()
            png_path = save_dir / f"{prefix}pca_{pc_name}_top{top_n}.png"
            plt.savefig(png_path, dpi=200)
            plt.close()
            print(f"[OK] {pc_name} barplot saved → {png_path}")

    top_report_df = pd.concat(tops, ignore_index=True)

    # 全体も保存
    loadings_df.to_csv(save_dir / f"{prefix}pca_loadings_all.csv")
    variance_df.to_csv(save_dir / f"{prefix}pca_variance.csv", index=False)
    print(f"[OK] All loadings saved → {save_dir / f'{prefix}pca_loadings_all.csv'}")
    return variance_df, loadings_df, top_report_df


# ======================================================================
# クラスタリング（PCA図・PCA情報の自動保存込み）
# ======================================================================

def run_clustering(
    df_features: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    method: str = "kmeans",      # 'kmeans' | 'gmm' | 'dbscan'
    n_clusters: int = 4,         # kmeans/gmm 用
    eps: float = 0.7,            # dbscan 用
    min_samples: int = 5,        # dbscan 用
    pca_dims: int = 2,
    save_dir: Optional[Path] = None,
    title_suffix: str = "",
) -> pd.DataFrame:
    """
    特徴量 → 欠損補完 → 標準化 → PCA(2D) → クラスタリング → 2D散布図PNG保存
    さらに PCA の寄与率・loading を CSV でも保存する。
    """
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import silhouette_score

    if feature_cols is None:
        feature_cols = [c for c in df_features.columns if c not in ("subject_index", "test_index", "csv_path")]

    X = df_features[feature_cols].astype(float).values
    Xs = _standardize_fillna(X)

    # PCA（可視化用）
    pca = PCA(n_components=pca_dims, random_state=0)
    Z = pca.fit_transform(Xs)

    # クラスタリング
    if method == "kmeans":
        model = KMeans(n_clusters=n_clusters, n_init="auto", random_state=0)
        labels = model.fit_predict(Xs)
    elif method == "gmm":
        model = GaussianMixture(n_components=n_clusters, random_state=0)
        labels = model.fit_predict(Xs)
    elif method == "dbscan":
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(Xs)  # -1 はノイズ
    else:
        raise ValueError("method must be 'kmeans', 'gmm', or 'dbscan'")

    # シルエット（DBSCANで全1クラスタ等はNaN）
    sil = np.nan
    try:
        if len(set(labels)) > 1 and (labels >= 0).any():
            sil = silhouette_score(Xs, labels if method != "dbscan" else labels.clip(min=0))
    except Exception:
        pass

    # 保存先
    if save_dir is None:
        save_dir = CONFIG.BASE_ROOT / "cluster_outputs"
    save_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{method}_{n_clusters if method!='dbscan' else 'dbscan'}{title_suffix}"

    # PCA寄与率のCSV
    var_ratio = pca.explained_variance_ratio_
    df_var = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(var_ratio))],
        "explained_variance_ratio": var_ratio
    })
    csv_var = save_dir / f"pca_variance{suffix}.csv"
    df_var.to_csv(csv_var, index=False)
    print(f"[OK] PCA variance saved → {csv_var}")

    # PCA loading（全特徴×PC）
    df_load = pd.DataFrame(
        pca.components_.T,
        index=feature_cols,
        columns=[f"PC{i+1}" for i in range(pca_dims)]
    )
    csv_load = save_dir / f"pca_loadings{suffix}.csv"
    df_load.to_csv(csv_load)
    print(f"[OK] PCA loadings saved → {csv_load}")

    # プロット保存（表示しない）
    png = save_dir / f"clustering{suffix}.png"
    plt.figure(figsize=(6, 5))
    sc = plt.scatter(Z[:, 0], Z[:, 1], c=labels, s=40, cmap="tab10",
                     alpha=0.9, edgecolors="k", linewidths=0.3)
    plt.xlabel("PCA1")
    plt.ylabel("PCA2")
    ttl = f"Clustering ({method})"
    if method != "dbscan":
        ttl += f"  k={n_clusters}"
    if not np.isnan(sil):
        ttl += f"  |  silhouette={sil:.3f}"
    plt.title(ttl)
    plt.tight_layout()
    plt.savefig(png, dpi=200)
    plt.close()
    print(f"[OK] Plot saved → {png}")

    out = df_features.copy()
    out["cluster"] = labels
    return out


# ======================================================================
# k 自動探索（silhouette）
# ======================================================================

def auto_k_sweep(
    df_features: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    k_min: int = 2,
    k_max: int = 8,
    method: str = "kmeans",   # 'kmeans' or 'gmm'
    save_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """
    k をスイープして silhouette を記録（目安の最適k探し）。
    CSV: {BASE_ROOT}/{OUTPUT_DIRNAME}/k_sweep_{method}.csv
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture

    if feature_cols is None:
        feature_cols = [c for c in df_features.columns if c not in ("subject_index", "test_index", "csv_path")]

    X = df_features[feature_cols].astype(float).values
    # 同じ前処理で
    col_means = np.nanmean(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(col_means, inds[1])
    Xs = StandardScaler().fit_transform(X)

    records = []
    for k in range(k_min, k_max + 1):
        if method == "kmeans":
            model = KMeans(n_clusters=k, n_init="auto", random_state=0).fit(Xs)
            labels = model.labels_
        else:
            model = GaussianMixture(n_components=k, random_state=0).fit(Xs)
            labels = model.predict(Xs)

        sil = np.nan
        try:
            if len(set(labels)) > 1:
                sil = silhouette_score(Xs, labels)
        except Exception:
            pass
        records.append({"k": k, "silhouette": sil})

    df = pd.DataFrame(records)
    if save_dir is None:
        save_dir = CONFIG.BASE_ROOT / CONFIG.OUTPUT_DIRNAME
    save_dir.mkdir(parents=True, exist_ok=True)
    out_csv = save_dir / f"k_sweep_{method}.csv"
    df.to_csv(out_csv, index=False)
    print(f"[OK] k-sweep saved → {out_csv}")
    return df
