🌀 Polar Histogram Analyzer（ローズヒストグラム解析ツール）

このリポジトリは、手や物体の動作データから運動方向を算出し、ローズ図（極座標ヒストグラム）として可視化するPythonツールです。
Leap Motionなどのモーションキャプチャ装置で記録した手の動きを解析し、方向性や動きのばらつきを定量的に評価することができます。

🌍 概要

被験者が手を動かす実験では、動作の方向分布を解析することが重要です。
このツールは以下の処理を自動で行います：

各被験者・各試行（テスト）の3D動作データ（CSV）を読み込み

各フレームでの速度ベクトルから運動方向角を算出

方向角の分布をローズ（極座標）ヒストグラムとして描画

各被験者・各試行ごとにPNG画像を保存

すべての被験者・試行をまとめたサマリーExcelファイルを自動生成

各ローズ図から特徴量を抽出し、クラスタリングを自動で実行

📁 ディレクトリ構成
polarhistogram/
│
├── main.py                      # メインスクリプト（解析の実行）
├── rose_plotter/
│   ├── two_dim_vector_calculator.py  # 速度ベクトル・角度計算
│   ├── rose_graph_plotter.py         # ローズ図作成・保存
│
├── clustering/
│   └── features_and_clustering.py    # 特徴量抽出・クラスタリング
│
├── excel_summary.py              # 画像をまとめたExcel出力
├── csv_reader.py                 # CSVの検索・読み込み
├── config.py                     # 実験パスなどの設定
├── pyproject.toml                # Poetry設定ファイル
└── README.md                     # 本ファイル

⚙️ 動作環境

Python 3.10以上

依存パッケージは Poetry または pip でインストール可能

Poetryを使用する場合
poetry install

pipを使用する場合
pip install numpy pandas matplotlib xlsxwriter pillow scikit-learn

🚀 使い方
① 設定ファイル（config.py）の編集
from dataclasses import dataclass
import pathlib

@dataclass
class Config:
    BASE_ROOT: pathlib.Path = pathlib.Path("/Users/username/My Drive/実験データ/250922_予備実験").resolve()
    TEST_DATE: str = "250922"
    NUM_SUBJECTS: int = 7
    TESTS_PER_SUBJECT: int = 8
    OUTPUT_DIRNAME: str = "rose_plots"

CONFIG = Config()

実験データの構成例
/250922_予備実験/
 ├── 250922-1/
 │   ├── 250922-1_Test0_20250922_160756.csv
 │   ├── 250922-1_Test1_20250922_161012.csv
 │   └── ...
 ├── 250922-2/
 │   ├── 250922-2_Test0_...
 │   └── ...

② 解析の実行
poetry run python main.py


または：

python main.py


このコマンドで、以下の処理が自動で行われます：

各被験者・テストのCSVを読み込み

xy, zx, zy の各平面ごとにローズ図を生成

結果（画像＋統計CSV）を保存

出力例
rose_plots/
 ├── Subject1/
 │   ├── xy/Subject1_Test0_rose.png
 │   ├── zx/Subject1_Test0_rose.png
 │   ├── zy/Subject1_Test0_rose.png
 │   └── ...
 ├── Subject1_summary.csv
 ├── Subject2_summary.csv
 └── ...

③ Excelサマリーの作成

すべての被験者の結果をまとめたExcelファイルを生成します：

poetry run python -m excel_summary


出力：

rose_plots/rose_summary.xlsx


このファイルには：

シート xy, zx, zy

各シートに「縦軸＝テスト番号」「横軸＝被験者番号」で
ローズ図画像が1:1比率で整列配置（行の高さ300pt、列幅50pt）

📊 出力例
シート: xy	シート: zx	シート: zy
<img src="example_xy.png" width="250">	<img src="example_zx.png" width="250">	<img src="example_zy.png" width="250">
🧠 計算の仕組み

速度ベクトル算出
各フレームの座標データ p(t) に対し、中央差分で速度を推定：

𝑣
𝑡
=
𝑝
𝑡
+
1
−
𝑝
𝑡
−
1
2
v
t
	​

=
2
p
t+1
	​

−p
t−1
	​

	​


角度計算
速度ベクトル (v_x, v_y) から方向角を求めます：

𝜃
=
arctan2
(
𝑣
𝑦
,
𝑣
𝑥
)
θ=arctan2(v
y
	​

,v
x
	​

)

円統計の算出

平均角 μ

集中度 R（分布の集中度）

Rayleigh検定による p値

🪶 解析対象の座標系
平面	主な視点	0°方向	備考
xy	上面図（俯瞰）	+X軸（右方向）	右手を真右に動かすと0°
zx	側面図（深度-横）	+Z軸（奥方向）	奥へ動かすと0°
zy	側面図（深度-縦）	+Z軸（奥方向）	奥へ動かすと0°、上へ90°
📦 出力フォルダ構成（例）
rose_plots/
├── Subject1/
│   ├── xy/
│   ├── zx/
│   ├── zy/
│   └── Subject1_summary.csv
├── Subject2/
│   ├── xy/...
│   └── ...
└── rose_summary.xlsx

🧪 コマンドラインオプション（クラスタリングだけ実行）

main.py は、フルパイプライン（ローズ図生成 → Excel サマリー → 特徴量 → クラスタリング） に加えて、
クラスタリングのみを実行するモードを備えています。
反復解析時に素早く試行するのに便利です。

🔧 前提（依存パッケージ）

クラスタリングで scikit-learn を使用します。未導入の場合は一度だけインストールしてください。

# Poetry
poetry add scikit-learn

# または pip
pip install scikit-learn

💡 オプション一覧
オプション	既定値	説明
--cluster-only	なし	クラスタリングのみ実行（ローズ図・Excel出力をスキップ）
--recompute-features	なし	features.csv が存在しても特徴量を再計算
--method {kmeans,gmm,dbscan}	kmeans	クラスタリング手法の選択
-k, --n-clusters <int>	4	k-means / GMM のクラスタ数（DBSCANでは無視）
⚙️ 実行例
# 1) 通常のフルパイプライン（ローズ図→Excel→特徴量→クラスタ）
poetry run python main.py

# 2) クラスタリングだけ（既存 features.csv を利用）
poetry run python main.py --cluster-only

# 3) クラスタリングだけ（特徴量を再計算してから）
poetry run python main.py --cluster-only --recompute-features

# 4) 手法やパラメータを変更
#   GMM（k=5）
poetry run python main.py --cluster-only --method gmm -k 5

#   DBSCAN
poetry run python main.py --cluster-only --method dbscan

📂 出力ファイル

特徴量テーブル：{BASE_ROOT}/{OUTPUT_DIRNAME}/features.csv

クラスタリング結果：{BASE_ROOT}/cluster_outputs/cluster_result.csv

可視化（PCA 2D 散布図）：{BASE_ROOT}/cluster_outputs/clustering_<method>_<k>_*.png

例：

cluster_outputs/clustering_kmeans_4_cli.png

📄 ライセンス

MIT License © 2025 Youtaro Sakamoto