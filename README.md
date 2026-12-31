# <img src="./docs/icon.svg" width="38" height="38" align="absmiddle" alt="OpenAirflow Studio icon"> OpenAirflow Studio

**PCケース内の風と熱をGPUで計算し、ファン設定と3Dプリント整流板を検討するためのオープンソースソフト（MIT）**

![OpenAirflow Studio Hero](./docs/hero.jpg)

AIエージェント（Claude Code / Gemini / Codex / Cursor など）と組み合わせることで、**自分のPCケースのモデル化 → ファンの向きと回転数の比較 → そのまま印刷できる整流板STLキットの設計**まで進められます。

![BEFORE vs AFTER Airflow](./docs/before_after.jpg)

---

## 主な特徴

- **ゼロ依存・超高速 OpenCL GPU 熱流体ソルバー v2.1**（`solver/`、MITライセンス）
  - D3Q19 ハイブリッド正則化-TRT（`Λ = 3/16`）LBM ＋ **Vreman (2004) SGS LES** 既定（`OAF_SGS=vreman|smag|wale`；3D厳密ユークリッド壁距離 EDT 連続 $y^+$ Van Driest 減衰 Smagorinsky / WALE も切替可、最大24個の熱交換器に対応）
  - **単一格子 AA-Pattern ストリーミング（`OAF_AA_PATTERN=1`）＋32チャンク並列 HX 縮約＋ロックフリー境界診断**により、従来2面方式比で **ポピュレーション VRAM 50% 削減**（RTX 5090 `dx=4mm` で FP32 `268→134 MB` / FP16 `134→67 MB`）・最終計測（`runs/final_v21_accuracy_bench.json`）で **FP32 `6,063.5 MLUPS` / `921.7 GB/s` [理論帯域比 `51.4%`]、オプトイン Shifted-FP16 `--fp16` で `9,540.1 MLUPS` / `725.0 GB/s` [理論帯域比 `40.5%`, `1.57×`]**（`cl_khr_fp16` 自動検出＆フォールバック対応）
  - ファンは9ノット単調 Hermite（Fritsch-Carlson）P-Q 特性曲線とランキン渦コア旋回流で表現し、背圧に応じた実風量を計算
  - フィルター（材質プリセット対応）、メッシュ、フィンは3軸異方性 Darcy-Forchheimer 抵抗（貫流法線速度基準 `OAF_HX_MODE=normal`）で表現し、壁密着ファンでもパネルフィルター抵抗を厳密保護
  - 質量流束整合の3次精度 Koren TVD 温度移流拡散、半陰解法による無条件安定な熱交換器・パネル放熱、Boussinesq 浮力、およびオプトイン内部熱放射（`OAF_RAD=1`）・異方性基板熱伝導（`OAF_PCB=1`）に対応
- **3D可視化＆インタラクティブ設計デスクトップアプリ v2.1**（`studio/`、npm不要・ゼロ外部依存 WebGL2）
  - 最大50万粒のGPU流線、X/Y/Z温度断面ヒートマップ、**不確かさ閾値（±1.5℃ / ±3.0℃）と自己相関考慮 Batch Means ±95%CI・LES-IQ を明示する「計算値」A/B比較 HUD**
  - **格子プリセット `4mm / 3mm / 2.5mm / 極限 2.0mm`**、実行中ライブ進捗・ソルバーログ表示、**ワンクリック「プロファイル密閉・開口・水密STL検査」（`/api/validate`）**
  - **ファン自由デザイナー**：ファンの追加・削除・位置移動・サイズ変更（`80〜200mm` プリセット）・風量/静圧/向き/回転数をリアルタイム 3D プレビュー付きで編集
  - **自由形状整流板デザイナー**：3軸回転傾斜板・ブロック/ダクト壁・Catmull-Rom 曲面リブ・M4ファンフランジを配置し、**210×210mmベッド対応・段付きラップジョイント自動分割の水密（2-manifold）STLキット**へ一括書き出し（`studio/stl_builder.py`）
  - **自動パレート最適化（`scripts/auto_optimize.py`）＆ Morris 感度解析（`scripts/sensitivity.py`）**：FP16 高速スクリーニング → FP32 厳密検証の冷却×静音パレート探索に対応
- **PCケースを1つのJSONで定義**（`profiles/`）
  - JSONから計算格子（1D/サブボックス高速化により 80〜170ms で構築）と3D表示メッシュを自動生成（外部CADデータ不要、任意のZ原点・`desk_gap` に対応）
  - PCケース3テンプレート（パノラマ360水冷・前面メッシュATX空冷・小型mATX水冷）を同梱

---

## 計算例

FRAME 4500X、RTX 5090（500W）、Ryzen 9 9950X3D2（131W）、2.5mm格子。温度は**室温との差**（℃）、かっこ内は現状との差です。

| 構成 | ケースファン合計 rpm | 騒音の目安 dB | GPU吸気 | GPUフィン | CPU水温 | VRM周辺の空気 | メモリ周辺の空気 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 現状（背面が吸気） | 10,242 | 25.7 | +16.8 | +31.4 | +13.2 | +21.7 | +33.4 |
| 背面ファンを排気に反転するだけ | 10,242 | 25.7 | +3.4 (−13.4) | +18.4 (−13.0) | +9.4 (−3.8) | +16.4 (−5.3) | +18.9 (−14.5) |
| 反転＋静音回転数（整流板なし） | 7,200 | 21.4 | +6.2 (−10.6) | +23.5 (−7.9) | +12.2 (−1.0) | +19.1 (−2.6) | +22.5 (−10.9) |
| 反転＋静音回転数＋整流板 | 7,200 | 21.4 | +3.4 (−13.4) | +21.6 (−9.8) | +10.8 (−2.4) | +16.5 (−5.2) | +21.9 (−11.5) |
| 反転＋冷却優先回転数＋整流板 | 8,650 | 25.5 | +2.7 (−14.1) | +18.4 (−13.0) | +8.7 (−4.5) | +12.5 (−9.2) | +18.3 (−15.1) |

- **一番効いたのは、背面ファンを排気に反転することでした。** 部品の追加は要りません。
- 同じ静音回転数で比べると、整流板の効果はGPU吸気で−2.8℃、GPUフィンで−1.9℃です。
- 静音構成ではGPUファンも 1,689 rpm から 1,500 rpm に下げています。

再計算：`python scripts/make_showcase.py`

> **これは計算値で、実測値ではありません。** 格子や時間刻みによるばらつきは、GPU吸気・フィン・水温で約±1.5℃、VRMとメモリ周辺の空気で約±3℃です。実機を十分に温めた状態での測定とは、まだ比較していません。確認した内容と限界は [docs/physics_and_validation.md](./docs/physics_and_validation.md) にまとめています。

---

## クイックスタート

```bash
# 1. 依存ライブラリをインストール（NumPy と SciPy のみ！）
pip install -r requirements.txt

# 2. ソルバーをビルド（OpenCL SDK不要。NVIDIA RTX 5090 / AMD Radeon GPU・Windows で動作確認済み）
#    ※Windows等で g++ / clang++ がない場合は `pip install ziglang` だけで自動ビルドできます
python solver/build.py

# ソルバー環境変数一覧の確認（任意）
# ./solver/bin/pc_cfd_gpu --help

# 3. 3Dデスクトップアプリを起動
python studio/server.py
```

### CLI から任意のPCプロファイルを検証・計算する
```bash
# プロファイルの密閉性・STL水密性を診断し、クーラー基準風速 u_ref を自動較正
python scripts/validate_profile.py --profile profiles/atx_mesh_aircooled.json --calibrate-uref --write

# 前面メッシュATX空冷テンプレートを4mm格子で計算（高速探索には --fp16 で約1.5〜1.6倍高速・VRAMさらに半減）
python scripts/run_benchmark.py --profile profiles/atx_mesh_aircooled.json --dx 4 --seconds 10 --tag atx_base
python scripts/run_benchmark.py --profile profiles/atx_mesh_aircooled.json --dx 2.5 --seconds 10 --tag atx_fine --fp16

# 自動パレート最適化（FP16で高速探索 → 上位をFP32で厳密検証）
python scripts/auto_optimize.py --profile profiles/atx_mesh_aircooled.json --dx 4 --seconds 6 --verify-fp32 2 --export-air
```

5mm格子はGPU吸気が約4℃ずれることがあるため、最終判断には4mm以下を使ってください。

### 計算と精度・不確かさを自分で確かめる
```bash
python tests/run_tests.py                                                # 解析解・STL2多様体・GCI・BatchMeans・Server APIなど全33項目の自動テスト
python scripts/accuracy_bench.py                                         # Poiseuille/TRT/LES/Koren-TVD解析ベンチ＆GPU帯域効率計測
python scripts/fan_bench.py                                              # 仮想試験機でファンの特性曲線を確認（全36点 最大偏差 ~6.9%）
python scripts/convergence.py --profile profiles/atx_mesh_aircooled.json --dx 4.5,3.3,2.5  # Celik(2008) GCI ＋ Batch Means 95%CI ＋ LES-IQ
python scripts/sensitivity.py --profile profiles/atx_mesh_aircooled.json --method morris --trajectories 3 --fp16  # Morris感度ランキング
python scripts/compare_measurement.py --profile profiles/my_custom_pc.json --hwinfo-csv run1.csv,run2.csv --fit-ua  # 実測比較・LOO-CV較正（手順: docs/real_pc_calibration.md）
```

---

## AIエージェントで自分のPCに合わせる

本リポジトリには [AGENTS.md](./AGENTS.md) と [`prompts/`](./prompts/) が同梱されています。お持ちのAIエージェント（Claude Code / Gemini / Codex / Cursor 等）にこのフォルダを開かせ、以下のプロンプトを順に渡してください。寸法や風量にはAIの推定が入るので、わかる値は自分で確認してください。

1. [prompts/01_create_my_pc.md](./prompts/01_create_my_pc.md) — ケース型番・パーツ構成・写真から自分のPC用JSONプロファイルを作成＆自動較正
2. [prompts/02_optimize_airflow.md](./prompts/02_optimize_airflow.md) — ファンの向き・回転数・整流板をGPUで比較
3. [prompts/03_design_baffle_stl.md](./prompts/03_design_baffle_stl.md) — 3Dプリンター（210×210mm自動分割・M4ネジ穴・2多様体）でそのまま印刷できるSTLキットを書き出し

---

## ライセンス & 作成者

- License: [MIT License](./LICENSE) — 個人利用・改変・商用利用・再配布すべて自由です。
- GitHub: [keita321/OpenAirflowStudio](https://github.com/keita321/OpenAirflowStudio)
- X (Twitter): [@sara_jp811](https://x.com/sara_jp811)
