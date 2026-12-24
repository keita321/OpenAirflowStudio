# プロンプト 1：自分のPC専用プロファイルを作成する

以下のプロンプトをAIエージェントに貼り付け、`[ ]` 内を自分のPC情報に書き換えて実行してください（ケース内の写真を添付するとさらに精度が上がります）。

---

```text
AGENTS.md と profiles/ の既存テンプレートを読んで、私のPC専用のプロファイルJSONを
`profiles/my_custom_pc.json` として作成してください。

■ 私のPC構成
- PCケース: [例: Fractal Design North / NZXT H6 Flow / Corsair 4000D]
- 内寸（分かる範囲で、またはメーカー仕様から推定）: 幅[ ]mm × 奥行[ ]mm × 高さ[ ]mm
- CPU & クーラー: [例: Ryzen 9 9950X / 360mm簡易水冷(上面排気) または 空冷デュアルタワー]
- GPU: [例: RTX 5080 (全長330mm, 厚さ65mm, 3連ファン, 発熱360W)]
- ケースファン配置と向き:
  - 前面: [例: 120mm × 3 吸気]
  - 背面: [例: 120mm × 1 排気]
  - 上面: [例: 120mm × 3 排気]
  - 底面/側面: [例: なし]
- 室温: [例: 22℃]

作成したら `python scripts/run_benchmark.py --profile profiles/my_custom_pc.json --dx 5.0 --seconds 9 --tag my_base`
を実行し、熱収支誤差が3%以内に収まること、および全ファンの風量が物理的に妥当であることを検証してください。
```
