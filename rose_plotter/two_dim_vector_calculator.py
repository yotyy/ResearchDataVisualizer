import numpy as np
import pandas as pd
import math
from typing import Tuple, Optional, Literal

# ====== 1) データ整形 ======
DimKind = Literal["xy", "zx", "zy", "right_xy", "left_xy"]

def dimensional_array(df: pd.DataFrame, dim: DimKind = "xy") -> np.ndarray:
    """
    DataFrameから (N,2) の位置配列を返す。
    - 列名は大小無視で探索
    - dimに応じて (x,y)/(z,x)/(z,y) や right/left を優先
    - 見つからなければ数値列の先頭2列にフォールバック
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"expected DataFrame, got {type(df)}")

    d = df.copy()
    d.columns = [str(c).strip().lower() for c in d.columns]

    if dim == "xy":
        candidates = [("x", "y"), ("rightx", "righty"), ("leftx", "lefty")]
    elif dim == "zx":
        candidates = [("z", "x"), ("rightz", "rightx"), ("leftz", "leftx")]
    elif dim == "zy":
        candidates = [("z", "y"), ("rightz", "righty"), ("leftz", "lefty")]
    else:
        raise ValueError(f"unknown dim: {dim}")

    for a, b in candidates:
        if a in d.columns and b in d.columns:
            return d[[a, b]].to_numpy(dtype=float)

    # フォールバック：数値列の先頭2列
    num = d.select_dtypes(include=["number"])
    if num.shape[1] >= 2:
        return num.iloc[:, :2].to_numpy(dtype=float)

    raise KeyError(f"2次元座標列が見つかりません。候補: {list(d.columns)[:10]}")

def _center_of_mass(two_dim_array: np.ndarray) -> np.ndarray:
    return np.nanmean(two_dim_array, axis=0)

# ====== 2) 角度算出（速度ベクトル → 角度） ======
def velocity_angles(two_dim_array: np.ndarray, dt: Optional[float]=None, smoothing: int=1) -> np.ndarray:
    """
    two_dim_array: (N,2) 位置系列。中央差分で速度→角度（ラジアン）。
    smoothing: 窓幅（奇数推奨）。>1なら移動平均で位置を平滑化。
    中央値の5%未満しか動いていない点は NaN（向き未定義）
    """
    P = np.asarray(two_dim_array, dtype=float).copy()

    if smoothing and smoothing > 1:
        k = int(smoothing)
        ker = np.ones(k) / k
        P[:, 0] = np.convolve(P[:, 0], ker, mode="same")
        P[:, 1] = np.convolve(P[:, 1], ker, mode="same")

    V = np.zeros_like(P)
    V[1:-1] = 0.5 * (P[2:] - P[:-2])  # 中央差分
    V[0]    = P[1] - P[0]              # 前進差分
    V[-1]   = P[-1] - P[-2]            # 後退差分

    # ★ arctan2は (y, x)
    ang = np.arctan2(V[:, 1], V[:, 0])

    speed = np.linalg.norm(V, axis=1)
    thr = np.nanmedian(speed) * 0.05 + 1e-9
    ang[speed < thr] = np.nan
    return ang

# ====== 3) 円統計（平均角、集中度R、Rayleigh近似p） ======
def circular_stats(a: np.ndarray) -> Tuple[float, float, float]:
    """
    a: 角度（ラジアン）の1次元配列（NaN可）
    return: (平均角, 集中度R, Rayleigh近似p)
    """
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return (np.nan, np.nan, np.nan)

    C = np.sum(np.cos(a))
    S = np.sum(np.sin(a))
    n = a.size
    R = np.hypot(C, S) / n
    mean_angle = math.atan2(S, C)

    # Rayleigh 近似（z = n R^2、一般的な補正式）
    z = n * (R**2)
    p = np.exp(-z) * (1 + (2*z - z**2) / (4*n) - (24*z - 132*z**2 + 76*z**3 - 9*z**4) / (288*(n**2)))
    p = float(np.clip(p, 0.0, 1.0))
    return (mean_angle, R, p)
