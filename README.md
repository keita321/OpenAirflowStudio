# <img src="./docs/icon.svg" width="38" height="38" align="absmiddle" alt="OpenAirflow Studio icon"> OpenAirflow Studio

**PCケース内の風と熱をGPUで計算し、ファン設定と3Dプリント整流板を検討するためのオープンソースソフト（MIT）**

![OpenAirflow Studio Hero](./docs/hero.jpg)

AIエージェント（Claude Code / Gemini / Codex / Cursor など）と組み合わせることで、**自分のPCケースのモデル化 → ファンの向きと回転数の比較 → 整流板STLの設計**まで進められます。

![BEFORE vs AFTER Airflow](./docs/before_after.jpg)

---

## 主な特徴

- **独自実装のGPU熱流体ソルバー**（`solver/`、MITライセンス）
  - D3Q19 正則化LBM＋Smagorinsky LES
  - ファンは静圧と風量の特性曲線（P-Q）と旋回流で表現し、背圧に応じた風量を計算
  - フィルター、メッシュ、フィンは方向別の圧力損失で表現
  - 浮力、温度の移流と拡散、風速で変わるヒートシンクの冷却能力、ケース表面からの放熱を計算
  - RTX 5090 で約 3,900〜4,050 MLUPS（4mm格子・10秒分で約50秒、2.5mm格子・約825万セル・12秒分で約6分半）
- **3D可視化アプリ**（`studio/`、ブラウザーで動作）
  - 最大50万粒の流線、温度断面、2つの結果のA/B比較
  - ファンの向き、回転数、発熱量、整流板を変えて、その場で再計算
  - 整流板をSTLで書き出し
- **PCを1つのJSONで定義**（`profiles/`）
  - JSONから計算格子と3D表示を自動生成（CADデータ不要）
  - 3種類のテンプレート：パノラマケース＋360mm水冷、前面メッシュATX＋空冷、小型mATX＋240mm水冷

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
>
> 以前掲載していた「GPU吸気 −11.4℃」などの数値は、ファンの推力や抵抗が約半分しか効かない不具合を含んでいたため、差し替えました。

---

## クイックスタート

```bash
# 1. 依存ライブラリをインストール（NumPy と SciPy のみ！）
pip install -r requirements.txt

# 2. ソルバーをビルド（OpenCL対応GPU用。OpenCL SDKは不要。NVIDIA RTX 5090 / AMD Radeon GPU・Windows で動作確認済み）
python solver/build.py

# 使用するOpenCLデバイスを指定したい場合（任意）
# OAF_DEVICE=AMD python scripts/run_benchmark.py ...

# 3. 3Dアプリを起動
python studio/server.py
```

### CLI から任意のPCプロファイルを計算する
```bash
# 例: 前面メッシュATX空冷テンプレートを4mm格子で計算（約50秒）
python scripts/run_benchmark.py --profile profiles/atx_mesh_aircooled.json --dx 4 --seconds 10 --tag atx_base
```

5mm格子はGPU吸気が約4℃ずれることがあるため、最終判断には4mm以下を使ってください。

### 計算を自分で確かめる
```bash
python tests/run_tests.py                                                # 理論解、ファン特性、時間刻み安定性、収支など全12項目の自動テスト
python scripts/fan_bench.py                                              # 仮想試験機でファンの特性曲線を確認
python scripts/convergence.py --profile profiles/my_custom_pc.json       # 格子の細かさによる差
python scripts/compare_measurement.py --profile profiles/my_custom_pc.json --measured my_measurement.json --fit-ua  # 実測比較・ua較正（手順: docs/real_pc_calibration.md）
```

---

## AIエージェントで自分のPCに合わせる

本リポジトリには [AGENTS.md](./AGENTS.md) と [`prompts/`](./prompts/) が同梱されています。お持ちのAIエージェント（Claude Code / Gemini / Codex / Cursor 等）にこのフォルダを開かせ、以下のプロンプトを順に渡してください。寸法や風量にはAIの推定が入るので、わかる値は自分で確認してください。

1. [prompts/01_create_my_pc.md](./prompts/01_create_my_pc.md) — ケース型番・パーツ構成・写真から自分のPC用JSONプロファイルを作成
2. [prompts/02_optimize_airflow.md](./prompts/02_optimize_airflow.md) — ファンの向き・回転数・整流板をGPUで比較
3. [prompts/03_design_baffle_stl.md](./prompts/03_design_baffle_stl.md) — 3Dプリンター（220×220mm対応）で印刷できる水密STLを書き出し

---

## ライセンス & 作成者

- License: [MIT License](./LICENSE) — 個人利用・改変・商用利用・再配布すべて自由です。
- GitHub: [keita321/OpenAirflowStudio](https://github.com/keita321/OpenAirflowStudio)
- X (Twitter): [@sara_jp811](https://x.com/sara_jp811)
