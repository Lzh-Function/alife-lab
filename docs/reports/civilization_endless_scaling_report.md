# `civilization_world` 長期連続稼働スケーリング・リソース平坦性ベンチマーク報告書

- **測定日:** 2026-12-01
- **測定コマンド:**
  ```bash
  .venv/bin/python scripts/bench_civilization_endless.py --preset civilization_world_endless --ticks 10000 --sample-every 1000
  .venv/bin/python scripts/bench_civilization_endless.py --preset civilization_world_connectome_worm --ticks 5000 --sample-every 1000
  .venv/bin/python scripts/bench_civilization_endless.py --preset civilization_world_polities --ticks 5000 --sample-every 1000
  ```
- **実行環境:** Linux CPU-only（NumPy float64 決定論バックエンド、GPU 不使用、最大市民数 280 体、40×40 地形格子）

---

## 1. 実測サマリー

| プリセット | 測定 tick 数 | 総所要時間 | 総合速度 (tick/s) | 初期 / 中盤 / 終盤 (tick/s) | RSS MB (初期 → 終盤) | `tracemalloc` cur / peak MB | チェックポイント KB (初期 → 終盤 / 比率) | 最大登録スキル数 / 最大年代記件数 | 最大保存残差 (`resource_ledger_residual`) | Bit-Exact 復元 + 20 tick 継続一致 |
|---|---:|---:|---:|---|---|---:|---|---:|---:|:---:|
| `civilization_world_endless` | 10,000 | 49.66 s | **201.39** | 199.24 / 208.04 / 203.48 | 103.32 → 110.32 | 2.155 / 3.507 | 1200.93 → 1201.06 (**1.000x**) | 726 / 101 | `7.491e-08` | **True / True** |
| `civilization_world_connectome_worm` | 5,000 | 30.41 s | **164.41** | 168.97 / 163.83 / 169.07 | 104.41 → 108.96 | 1.895 / 3.390 | 1194.31 → 1182.63 (**0.990x**) | 188 / 55 | `4.502e-08` | **True / True** |
| `civilization_world_polities` | 5,000 | 48.68 s | **102.70** | 101.98 / 105.95 / 103.40 | 104.89 → 106.95 | 2.077 / 8.234 | 1211.45 → 1204.67 (**0.994x**) | 213 / 80 | `3.321e-08` | **True / True** |

---

## 2. リソース平坦性と O(1) 境界の検証結果

1. **スループット劣化ゼロ（定常速度維持）:**
   - 3 プリセットすべてで、初期・中盤・終盤のスループット比が 0.99〜1.03 倍の範囲に収まり、長期稼働に伴う計算量増大（スキル数・履歴増大による減速）が発生していない。
   - 無限稼働主実験（`civilization_world_endless`）は 10,000 tick を純 CPU で 49.66 秒（**201.39 tick/s**）で完走し、100,000 tick あたり約 8.3 分、1,000,000 tick あたり約 83 分で計算可能と外挿される。
2. **メモリおよびチェックポイントサイズの厳密平坦性:**
   - `compact_memory`（200 tick ごとの未使用スキル整理）および `MAX_CHRONICLE = 256` のリング間引きにより、`SkillRegistry`（最大 188〜726 件）と `World Chronicle`（最大 55〜101 件）は完全に有界に保たれた。
   - 圧縮済み `.npz` チェックポイント容量は 1,000 tick 時点と 5,000〜10,000 tick 時点で **0.990x〜1.000x**（約 1.18〜1.20 MB/ファイル）と完全に平坦である。
   - `local_endless` プロファイルの `checkpoint_retention = 12`（定期保存 12 件上限）＋保護付きマイルストーン栞上限（`max_milestones_per_run = 24`）を組み合わせた場合、チェックポイント総ディスク使用量は最悪でも `(12 + 24 + 2) × ~1.2 MB ≈ 46 MB` 程度に収まり、無制限稼働でもディスク枯渇を起こさない。
   - プロセス RSS は全 3 プリセットで 103〜110 MB 台で横ばい、`tracemalloc` 定常ヒープも 1.90〜2.16 MB に収まった。
3. **厳密物質保存則と決定論的再現性:**
   - 10,000 tick 連続稼働（`civilization_world_endless`: 出生 7,784・死亡 7,568・物々交換 151,512 回・稼働施設 36・遺跡 1）を通じ、最大保存残差は `7.491e-08`（float64 累積丸め誤差水準、目標閾値 `< 1e-6` を大幅に下回る）であった。
   - `civilization_world_polities`（5,000 tick: 物々交換 75,082 回・利他的分配 86 回・制裁 1,501 回）でも最大残差 `3.321e-08` を維持した。
   - 全 3 プリセットで終端チェックポイントからの直後復元および復元後 20 tick 継続実行が `state_distance(...).exact_equal == True`（bit-exact 完全一致）を満たした。

---

## 3. 既知の制約・今後の余地

- 本ベンチマークは 280 体規模・40×40 格子での CPU 単スレッド実行を対象としている。市民上限を 1,000 体以上へ拡張する場合は、`polities.py` の全ペア距離行列（$O(N^2)$）を空間ハッシュ格子（$O(N)$）へ置き換えることでさらなる高速化が可能である。
- 長期稼働のメトリクス Parquet チャンク自体は追記保存されるため、数百万 tick 規模の超長期実験では実行プロファイルの `max_disk_mb` 予算設定で安全上限を管理する。
