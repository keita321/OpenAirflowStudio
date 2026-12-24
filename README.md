# OpenAirflow Studio

**RTX 5090 / OpenCL GPU 熱流体連成シミュレーター × macOS風 3D可視化GUI × 3Dプリント整流板設計ツール（MIT Open Source）**

![OpenAirflow Studio Hero](./docs/hero.jpg)

AIエージェント（Claude Code / Gemini / Codex / Cursor など）と組み合わせることで、**自分のPCケースのエアフロー再現 → ファン向き・回転数の最適化 → 3Dプリント可能な整流板STLの設計**までを誰でも再現できるオープンソースプロジェクトです。

![BEFORE vs AFTER Airflow](./docs/before_after.jpg)

---

## 主な特徴

- **完全独自実装・MITライセンスの超高速GPU熱流体ソルバー** (`solver/`)
  - **D3Q19 Regularized LBM + Smagorinsky LES乱流モデル**
  - **全ファン P-Q静圧特性曲線＋旋回流（スワール）アクチュエータディスク**（風量固定ではなく背圧に応じて自己無撞着に動作点を決定）
  - **異方性多孔質媒体**（GPUヒートシンクフィン、水冷ラジエーター、空冷タワー、Idelchik多孔板式ダストフィルター＆メッシュ）
  - **Boussinesq浮力＋2次精度 Van Leer TVD 有限体積熱輸送＋実熱交換器結合**
  - RTX 5090 上で **3,550〜4,150 MLUPS**（5mm格子 23秒 / 4mm格子 60秒 / 2.5mm超精細 927万セル 約5分）
- **macOS風の洗練された 3D WebGL2 デスクトップアプリ** (`studio/`)
  - 最大 **50万粒のGPU流体パーティクル**・流線長・速度・発生源フィルター（7種）をリアルタイム制御
  - **3D 温度断面ヒートマップ**（X/Y/Z軸リアルタイムスキャン＋5℃等温線）
  - **基準ピン留め＆瞬間 A/B 比較**（現状 vs 最適化後を同じアングル・断面で切替比較）
  - GUI上から **全ファンの向き・回転数・3Dプリント整流板を自由編集 → 即時GPU計算 → 水密STL書き出し**
- **100%プロシージャル3Dモデル＆汎用JSONプロファイル** (`profiles/`)
  - 外部CADや非商用ライブラリを一切使用せず、1つのJSONプロファイルから **CFD格子** と **3D表示メッシュ** を自動生成。
  - 3種類のPCケーステンプレートを標準同梱（パノラマ水冷 / 前面メッシュATX空冷 / コンパクトmATX）。

---

## 実証結果（FRAME 4500X / RTX 5090 500W / Ryzen 9 9950X3D2 131W / 2.5mm・927万セル）

| 構成 | ケース合計RPM | 騒音目安 | CPU水温 ΔT | GPU吸気 ΔT | GPUフィン ΔT | VRM ΔT | メモリ ΔT | PCH ΔT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **現状（背面吸気）** | 10,242 | 25.7 dB | +14.2℃ | +13.7℃ | +31.7℃ | +19.5℃ | +29.7℃ | +30.5℃ |
| **背面排気のみ（0円改善）** | 10,242 | 25.7 dB | +10.7℃ (-3.6) | +3.6℃ (-10.1) | +21.0℃ (-10.7) | +9.9℃ (-9.6) | +21.6℃ (-8.1) | +20.9℃ (-9.6) |
| **★推奨静音＋C1整流板 (`F2`)** | **7,200 (-30%)** | **21.4 dB (-4.3)** | **+11.3℃ (-2.9)** | **+2.3℃ (-11.4)** | **+23.4℃ (-8.3)** | **+8.4℃ (-11.1)** | **+25.9℃ (-3.8)** | **+22.8℃ (-7.7)** |
| **極限冷却＋C1整流板 (`F3`)** | **8,650 (-16%)** | **25.5 dB (-0.2)** | **+9.5℃ (-4.7)** | **+1.8℃ (-11.9)** | **+20.6℃ (-11.1)** | **+7.1℃ (-12.4)** | **+22.6℃ (-7.1)** | **+19.8℃ (-10.7)** |

> 電源カバー上ファン2基を完全停止（0 rpm）し、さらに `F2` ではGPUファンも 1689→1500 rpm に静音化した上で全パーツが大幅に冷却されました。

---

## クイックスタート

```bash
# 1. 依存ライブラリをインストール（NumPy と SciPy のみ！）
pip install -r requirements.txt

# 2. OpenCL GPU ソルバーをビルド（NVIDIA / AMD / Intel GPU 対応）
python solver/build.py

# 3. macOS風 3D デスクトップアプリを起動
python studio/server.py
```

### CLI から任意のPCプロファイルを計算する
```bash
# 例: 前面メッシュATX空冷テンプレートを5mm格子で高速計算（約25秒）
python scripts/run_benchmark.py --profile profiles/atx_mesh_aircooled.json --dx 5.0 --seconds 9 --tag atx_base
```

---

## AIさえあれば誰でも自分のPCを最適化できる

本リポジトリには [AGENTS.md](./AGENTS.md) と [`prompts/`](./prompts/) が同梱されています。お持ちのAIエージェント（Claude Code / Gemini / Codex / Cursor 等）にこのフォルダを開かせ、以下のプロンプトを順に渡すだけで自分のPCに完全対応できます：

1. [prompts/01_create_my_pc.md](./prompts/01_create_my_pc.md) — ケース型番・パーツ構成・写真から自分のPC用JSONプロファイルを作成
2. [prompts/02_optimize_airflow.md](./prompts/02_optimize_airflow.md) — ファン向き・回転数・整流板の最適解をGPUで自動探索
3. [prompts/03_design_baffle_stl.md](./prompts/03_design_baffle_stl.md) — 3Dプリンター（220×220mm対応）で印刷できる水密STLを書き出し

---

## ライセンス & 作成者

- License: [MIT License](./LICENSE) — 個人利用・改変・商用利用・再配布すべて自由です。
- GitHub: [keita321/OpenAirflowStudio](https://github.com/keita321/OpenAirflowStudio)
- X (Twitter): [@sara_jp811](https://x.com/sara_jp811)
