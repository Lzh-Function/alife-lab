# ADR 0061: 長期放置向け異変検知ウォッチャー・自動マイルストーン栞・スケーリング検証（Slice 5）

- **ステータス:** 採択（2026-12-01）
- **背景:**
  Slice 1〜4（[ADR 0057](0057-endless-mode-and-civilization-world.md)・[ADR 0058](0058-connectome-civilization-hybrid.md)・[ADR 0059](0059-emergent-polities-and-norms.md)・[ADR 0060](0060-autonomous-research-agent.md)）により、無制限稼働の `civilization_world` とブラウザ完結の自律研究エージェントループが整備された。しかし数時間〜数日にわたる放置稼働では、人口崩壊・新時代転換・古代遺跡からの技術再発見・技術跳躍・文化圏変動・統計的指標異常といった重要局面を人間が常時監視し続けることはできない。さらに、ローリング・チェックポイント整理（`checkpoint_retention`）によって過去の定期保存が間引かれる中でも重要局面だけは確実に保護し、そこからワンクリックで Slice 4 の因果検証キャンペーンを起動できる仕組みと、長期稼働のリソース平坦性を実測で裏付けるベンチマークが必要である。

- **決定事項:**
  1. **受動型・有界メモリ異変検知ウォッチャー（`src/alife_lab/service/watcher.py`）:**
     - `LongHorizonWatcher(controller)` はワーカーからストリーム受信するメトリクス行を**完全に受動観測**する（シミュレーション状態・乱数ストリームを一切変更しない）。
     - Run ごとの観測状態は固定長リングバッファ（`deque(maxlen=60)`、追跡上限 128 Run）に制限し、O(1) メモリを保証する。
     - 以下の 6 種の相転移・異変検出器を実装し、`(run_id, kind)` ごとのクールダウン（既定 50 tick）でアラート洪水を防止する：
       - `population_collapse`: 直近ピーク（`>= 20`）から 40% 以上の人口急減（`warn`、推奨テンプレート `civ_norms_altruism`）
       - `era_transition`: 時代カウンタ `era` の増加（`info`、推奨テンプレート `civ_roads_corridors`）
       - `ruin_rediscovery`: 古代遺跡再発見数 `ruin_rediscoveries` の増加（`info`、推奨テンプレート `civ_roads_corridors`）
       - `tech_leap`: `improvement_depth` が既出最大値（`>= 1`）から `+2` 以上跳躍（`info`、推奨テンプレート `civ_norms_altruism`）
       - `polity_shift`: ウォームアップ 20 tick 以降に `polity_count` が `>= 2` 変動、または `cultural_polarization` が `>= 0.25` 急変（`info`、推奨テンプレート `civ_symbols_polarization`）
       - `metric_anomaly`: ウォームアップ 25 tick 以降に `mean_energy` / `brain_synchrony` / `alive_cell_count` / `mass` のロバスト z スコア（中央値＋MAD ベース）が `>= 4.0`（`warn`、`brain_synchrony` 時は `civ_connectome_synchrony` 推奨）
  2. **保護付き自動マイルストーン栞とローリング整理との協調（`worker.py`, `controller.py`）:**
     - `worker.py` の `checkpoint` コマンドで `reason` として `"manual"` に加え `"milestone"` を許可する。
     - アラート発生時、ウォッチャーはクールダウン（既定 50 tick）と Run あたりハード上限（`max_milestones_per_run = 24`）の範囲内でライブワーカーへ非同期に `checkpoint(reason="milestone")` を要求する。
     - コントローラの `_prune_periodic_checkpoints` は `reason='periodic'` のみを対象とし、かつ `watcher_alerts.checkpoint_id` 参照も明示保護するため、自動マイルストーン栞はローリング整理で絶対に削除されない。保存完了時に `on_checkpoint` が直近の未紐付けアラートへ `checkpoint_id` を自動リンクする。
  3. **SQLite Migration 7 と REST API・ワンクリック因果検証連携（`storage/db.py`, `api/app.py`）:**
     - Migration 7 で `watcher_alerts` テーブルおよび `watcher_alerts_run(run_id, tick DESC)` インデックスを追加する。
     - 4 エンドポイントを追加する：`GET /api/v1/alerts`、`GET /api/v1/experiments/{run_id}/alerts`、`POST /api/v1/experiments/{run_id}/alerts/{alert_id}/ack`（トークン保護）、`POST /api/v1/experiments/{run_id}/alerts/{alert_id}/investigate`（トークン保護・201）。
     - `investigate` は推奨テンプレートで Slice 4 の自律研究キャンペーンを起動し、発行された `campaign_id` をアラート行へ紐付けて返却する。
  4. **長期スケーリング・リソース平坦性ベンチマーク（`scripts/bench_civilization_endless.py`, `docs/reports/civilization_endless_scaling_report.md`）:**
     - 純 CPU で 10,000 tick（`civilization_world_endless`）および 5,000 tick（`civilization_world_connectome_worm`, `civilization_world_polities`）を実測し、スループット・RSS・`tracemalloc`・チェックポイント容量・保存残差・bit-exact 復元を報告書へ記録する。

- **帰結と実測:**
  - `civilization_world_endless`（10,000 tick）は **201.39 tick/s**（初期 199.24 → 終盤 203.48）・チェックポイント容量比 **1.000x**（1200.93 → 1201.06 KB）・最大保存残差 `7.491e-08`・bit-exact 復元 `True/True` を達成した。
  - `civilization_world_connectome_worm`（5,000 tick）は **164.41 tick/s**・容量比 **0.990x**・残差 `4.502e-08`、`civilization_world_polities`（5,000 tick）は **102.70 tick/s**・容量比 **0.994x**・残差 `3.321e-08` でいずれも bit-exact 復元 `True/True` を達成した。
  - ウォッチャー検出器 6 種すべてとクールダウン・マイルストーン紐付け・ワンクリック因果検証（`validated / E3`）の統合動作を確認した。
  - 既知の制約: マイルストーン自動保存は非同期コマンドのため、高頻度稼働時は検出 tick と実保存 tick が数 tick 前後することがある（`on_checkpoint` のウィンドウ紐付けで吸収する）。
