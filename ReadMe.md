# Polar Rose Plot Tool

`polar_rose.py` は、手の動作軌跡を **極座標ヒストグラム（ローズダイアグラム）** で可視化し、  
**期待する方向（横・縦・円周）** と **実際の動作方向** のずれを定量化するための Python スクリプトです。

---

## 必要環境
- Python >= 3.10  
- 依存ライブラリ  
  - numpy  
  - pandas  
  - matplotlib  

### インストール（Poetry 利用の場合）
```bash
poetry install
```

### pip 利用の場合
```bash
pip install numpy pandas matplotlib
```

---

## 入力データ
CSV ファイルに、少なくとも **x, y** の座標が必要です。  
例:
```csv
time,rightX,rightY,rightZ
0.00,0.12,0.05,0.40
0.01,0.15,0.06,0.41
...
```

---

## 使い方
```bash
poetry run python polar_rose.py \
  --csv ./data/sample.csv \
  --mode horizontal \
  --out rose_h.png
```

### 引数
- `--csv` : 入力CSVファイルのパス  
- `--mode` : 刺激条件  
  - `horizontal` → 期待方向 0°（右方向）  
  - `vertical`   → 期待方向 90°（上方向）  
  - `radial`     → 中心からの放射方向  
- `--out` : 出力PNGファイル名  
- `--bins` : ヒストグラムの分割数（デフォルト: 18）  
- `--smooth` : 移動平均での平滑化幅（デフォルト: 3）  
- `--radial_center x y` : 円周条件のときの中心座標  

---

## 出力
1. **PNG画像**（ローズダイアグラム）  
   - 手の動作方向の分布を角度ごとに表示  
   - 期待方向（基準線）を重ね描画  
   - 平均方向ベクトルを矢印で表示  

2. **統計情報（標準出力）**  
   - `mean_angle_deg` : 期待方向からの平均角度差（度数法）  
   - `resultant_length_R` : 集中度（0 = ランダム, 1 = 完全一致）  
   - `rayleigh_p` : Rayleigh 検定の p値（方向性がランダムか否か）  

---

## 解釈の例
```
mean_angle_deg       -75.6
resultant_length_R     0.69
rayleigh_p             7.89e-17
```

- 実際の動作は **期待の0°方向ではなく -75°方向に集中**  
- R=0.69 → 方向性はそこそこ強い  
- p≪0.05 → ランダムではなく、有意に偏っている  

---

## ライセンス
MIT License
