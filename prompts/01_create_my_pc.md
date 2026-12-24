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

作成したら `python scripts/run_benchmark.py --profile profiles/my_custom_pc.json --dx 4 --seconds 10 --tag my_base`
を実行し、[profile warning] が出ないこと、熱と風量の収支が約3%以内であること、全ファンの風量が妥当であることを確認してください。
AGENTS.md の手順で hx.u_ref を設定し、推定した値（寸法、風量、発熱、UA）は一覧にして私に教えてください。
```
