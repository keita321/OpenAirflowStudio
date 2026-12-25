# プロンプト 3：最適化した整流板を3Dプリント用STLキットに書き出す

---

```text
最適化した整流板構成を `profiles/my_custom_pc.json` の `baffle_modules` に登録し、
`studio/stl_builder.py` の `export_printable_stl_kit`（またはアプリの `/api/export_stl`）を使って、
家庭用3Dプリンター（ビルドプレート 220×220mm、Z=0 ベッド接地・サポート不要配置）で
そのまま印刷できる2多様体（Non-manifold=0）水密バイナリSTLキットとして書き出してください。

■ 条件
- 推奨板厚: 2.8mm（PETG / ABS / ASA 印刷想定）
- 210mmを超える長いパーツは段付き重ね継ぎ（ラップジョイント）付きの2分割版として自動出力
- 必要に応じて `flange`（一体型L字固定フランジ）や `fan_flange`（120mmファン105mmピッチ M4ネジ穴ブラケット）を付与
- `check_manifold` で全パーツの `non_manifold == 0`・`bad_winding == 0`・体積・寸法（210mm以内）を検証して一覧表示してください。
```
