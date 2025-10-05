# rose_graph_plotter.py
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Sequence, Tuple
from .two_dim_vector_calculator import circular_stats
import pathlib


def plot_rose(angles_rad: np.ndarray, bins: int = 18, title: str = "",
              expected_dirs: Optional[Sequence[float]] = None,
              outfile: Optional[str] = None, normalize: bool = False) -> Tuple[float, float, float]:
    a = np.asarray(angles_rad, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        raise ValueError("有効な角度がありません。")

    a2 = np.mod(a, 2*np.pi)
    hist, edges = np.histogram(a2, bins=bins, range=(0, 2*np.pi))
    widths = np.diff(edges)
    centers = edges[:-1] + widths/2

    if normalize and hist.max() > 0:
        hist = hist / hist.max()
    rmax = float(hist.max()) or 1.0

    fig = plt.figure(figsize=(5, 5))
    ax = plt.subplot(111, projection="polar")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.bar(centers, hist, width=widths, align="center", edgecolor="k", alpha=0.8)
    ax.set_title(title, va="bottom")

    if expected_dirs is not None:
        for th in expected_dirs:
            th = float(th) % (2*np.pi)
            ax.plot([th, th], [0, rmax * 1.05], linewidth=2)

    mu, R, p = circular_stats(a)
    ax.plot([mu, mu], [0, rmax * 0.9], linewidth=3)

    ax.set_rlabel_position(135)
    ax.grid(True)

    if outfile:
        plt.tight_layout()
        plt.savefig(outfile, dpi=200)
        plt.close(fig)
    else:
        plt.close(fig)  # 表示しない

    return mu, R, p


def save_rose_to_subject_folder(angles_rad: np.ndarray,
                                subject_index: int,
                                test_index: int,
                                base_out_dir: pathlib.Path,
                                bins: int = 18,
                                title: str = "",
                                normalize: bool = False,
                                dim: str = "xy"):
    """rose_plotをSubjectフォルダ＋dimサブフォルダに保存"""
    out_dir = base_out_dir / f"Subject{subject_index}" / dim
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"Subject{subject_index}_Test{test_index}_rose.png"

    mu, R, p = plot_rose(angles_rad, bins=bins, title=title, outfile=out_png, normalize=normalize)
    return mu, R, p, out_png
