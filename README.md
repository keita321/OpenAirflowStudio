# <img src="./docs/icon.svg" width="38" height="38" align="absmiddle" alt="OpenAirflow Studio icon"> OpenAirflow Studio

**PCケース内の風と熱をGPUで計算し、ファン設定と3Dプリント整流板を検討するためのオープンソースソフト（MIT）**

![OpenAirflow Studio Hero](./docs/hero.jpg)

AIエージェント（Claude Code / Gemini / Codex / Cursor など）と組み合わせることで、**自分のPCケースのモデル化 → ファンの向きと回転数の比較 → そのまま印刷できる整流板STLキットの設計**まで進められます。

![BEFORE vs AFTER Airflow](./docs/before_after.jpg)

---

## 主な特徴

- **独自実装のGPU熱流体ソルバー**（`solver/`、MITライセンス）
  - D3Q19 ハイブリッド正則化-TRT（`Λ = 3/16`）LBM＋**3D厳密ユークリッド壁距離（EDT）連続 $y^+$ Van Driest 壁面減衰** Smagorinsky LES（最大24個の熱交換器／発熱部品に対応）
  - 対称ペアモーメント縮約＋ワープコアレス 3D ワークグループ（`64×2×1`）＋オプトイン **Shifted-FP16 モード（`--fp16` / `OAF_FP16=1`）** で **約2.0倍高速・VRAM半減**（既定は厳密 FP32）
  - ファンは静圧と風量の特性曲線（P-Q）とランキン渦コア付き旋回流で表現し、背圧に応じた実風量を計算
  - フィルター、メッシュ、フィンは3軸方向別の圧力損失（Idelchik多孔質モデル）で表現（壁密着ファンでもフィルター抵抗を厳密保護）
  - 質量流束整合の3次精度 Koren TVD 温度移流拡散、半陰解法による安定な熱交換器・パネル放熱、浮力を計算
  - RTX 5090 で FP32 時に 4mm 格子が数十秒〜、Shifted-FP16（`--fp16`）で約 2× 高速化（2.5mm 超微細格子や大量スイープに最適）
- **3D可視化＆インタラクティブ設計アプリ**（`studio/`、ブラウザーで動作）
  - 最大50万粒の流線、X/Y/Z温度・流速断面、2つの結果のA/B瞬間比較
  - **ファン自由デザイナー**：ファンの追加・削除・位置移動・サイズ変更（`80〜200mm` プリセット）・風量/静圧/向き/回転数をリアルタイム 3D プレビュー付きで編集
  - **自由形状整流板＆エアロデザイナー**：3軸回転傾斜板・ブロック/ダクト壁・Catmull-Rom 曲面リブ/翼・M4ファンフランジを好きな場所に配置し、**220×220mmプリンター対応の水密（2-manifold）STLキット**へ自動分割・一括書き出し（`studio/stl_builder.py`）
  - **汎用3D風洞モード（車・バイク・任意 `.stl` インポート対応）**：PCケース以外にも、車・バイク・ウイング・ヘルメット等の `.stl` 3Dモデルを読み込んで風速（km/h）・抗力係数 `Cd`・ダウンフォース `Cl`・後流減速をGPUで可視化＆比較
  - **多点 P-Q ファン曲線（9ノット単調 Hermite スプライン）＋自動パレート最適化（`scripts/auto_optimize.py`）**：メーカー実測 P-Q 曲線（ストール屈曲点含む）と、FP16 高速スクリーニング→FP32 厳密検証の冷却×静音パレート探索に対応
- **PCケースも汎用風洞も1つのJSON（＋任意STL）で定義**（`profiles/`）
  - JSONから計算格子と3D表示を自動生成（CADデータ不要、任意のZ原点・`desk_gap` に対応）
  - PCケース3テンプレート（パノラマ360水冷・前面メッシュATX空冷・小型mATX水冷）＋ **風洞空力2テンプレート（スポーツカー1/10・スポーツバイク1/5）** を同梱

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

# 使用するOpenCLデバイスを指定したい場合（任意）
# OAF_DEVICE=AMD python scripts/run_benchmark.py ...

# 3. 3Dアプリを起動
python studio/server.py
```

### CLI から任意のPCプロファイルを検証・計算する
```bash
# プロファイルの密閉性・STL水密性を診断し、クーラー基準風速 u_ref を自動較正
python scripts/validate_profile.py --profile profiles/atx_mesh_aircooled.json --calibrate-uref --write

# 前面メッシュATX空冷テンプレートを4mm格子で計算（高速探索には --fp16 を付与すると約2倍高速・VRAM半減）
python scripts/run_benchmark.py --profile profiles/atx_mesh_aircooled.json --dx 4 --seconds 10 --tag atx_base
python scripts/run_benchmark.py --profile profiles/atx_mesh_aircooled.json --dx 2.5 --seconds 10 --tag atx_fine --fp16

# 自動パレート最適化（FP16で高速探索 → 上位をFP32で厳密検証）
python scripts/auto_optimize.py --profile profiles/atx_mesh_aircooled.json --dx 4 --seconds 6 --verify-fp32 2 --export-air
```

5mm格子はGPU吸気が約4℃ずれることがあるため、最終判断には4mm以下を使ってください。

### 計算を自分で確かめる
```bash
python tests/run_tests.py                                                # 流体・熱力学解析解、多点P-Q、STL2多様体、風洞空力など全24項目の自動テスト
python scripts/fan_bench.py                                              # 仮想試験機でファンの特性曲線を確認（全36点 最大偏差6.8%）
python scripts/convergence.py --profile profiles/my_custom_pc.json       # 格子の細かさによる差
python scripts/compare_measurement.py --profile profiles/my_custom_pc.json --measured my_measurement.json --fit-ua  # 実測比較・ua較正（手順: docs/real_pc_calibration.md）
```

---

## AIエージェントで自分のPCに合わせる

本リポジトリには [AGENTS.md](./AGENTS.md) と [`prompts/`](./prompts/) が同梱されています。お持ちのAIエージェント（Claude Code / Gemini / Codex / Cursor 等）にこのフォルダを開かせ、以下のプロンプトを順に渡してください。寸法や風量にはAIの推定が入るので、わかる値は自分で確認してください。

1. [prompts/01_create_my_pc.md](./prompts/01_create_my_pc.md) — ケース型番・パーツ構成・写真から自分のPC用JSONプロファイルを作成＆自動較正
2. [prompts/02_optimize_airflow.md](./prompts/02_optimize_airflow.md) — ファンの向き・回転数・整流板をGPUで比較
3. [prompts/03_design_baffle_stl.md](./prompts/03_design_baffle_stl.md) — 3Dプリンター（220×220mm対応・M4ネジ穴・2多様体）でそのまま印刷できるSTLキットを書き出し

---

## ライセンス & 作成者

- License: [MIT License](./LICENSE) — 個人利用・改変・商用利用・再配布すべて自由です。
- GitHub: [keita321/OpenAirflowStudio](https://github.com/keita321/OpenAirflowStudio)
- X (Twitter): [@sara_jp811](https://x.com/sara_jp811)
