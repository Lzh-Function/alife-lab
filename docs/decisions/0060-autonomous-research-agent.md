# ADR 0060: ブラウザ管理型・自律研究エージェントループ（§9.5 / Slice 4）

- **ステータス:** 採択（2026-12-01）
- **背景:**
  Slice 1〜3（[ADR 0057](0057-endless-mode-and-civilization-world.md)・[ADR 0058](0058-connectome-civilization-hybrid.md)・[ADR 0059](0059-emergent-polities-and-norms.md)）により、`civilization_world` は地形・気候・道路・共有施設・遺跡・コネクトーム脳・創発文化圏と社会規範・複数の因果介入を備えた。次の柱 B（§9.5 自律研究ループ）として、研究者がブラウザ GUI から**仮説提案 → ペア対照実験 → 中間因果介入 → ノンパラメトリック統計検定 → 発見台帳（`DiscoveryLedger` E1–E3）への自動登録/棄却記録**までを、厳格な予算上限と安全境界のもとで自動実行・監視・閲覧できる基盤を構築する必要がある。

- **決定事項:**
  1. **任意コード実行禁止・宣言的テンプレート設計（`src/alife_lab/service/research_agent.py`）:**
     - `eval`/`exec` やシェルコマンド生成を一切禁止し、検証済みカタログのプリセット・宣言済みメトリクス・許可済み tick 境界因果介入のみを組み合わせる宣言的キャンペーン仕様を採用する。
     - 標準 5 テンプレートを提供する：
       - `civ_norms_altruism`（規範あり vs 規範除去、`altruistic_transfers`、中間介入 `abolish_norms`）
       - `civ_symbols_polarization`（紋章あり vs 中立紋章、`cultural_polarization`、中間介入 `shuffle_symbols`）
       - `civ_connectome_synchrony`（線虫コネクトーム vs シャッフル配線、`brain_synchrony`、中間介入 `shuffle_wiring`）
       - `civ_roads_corridors`（道路あり vs 道路なし、`road_coverage`）
       - `civ_null_sanity_check`（陰性対照自己比較：`no_norms` vs `no_norms` — 偽陽性防止の正直な `rejected` 検証用）
     - テンプレート以外のカスタム対照仮説（同一基質の任意プリセット対・宣言済みメトリクス・方向・任意介入）も同一の検証ゲートを通して起動可能とする。
  2. **SQLite マイグレーション 6 と単一ライター境界（`src/alife_lab/storage/db.py`）:**
     - `research_campaigns` および `research_trials`（`research_trials_campaign` インデックス付き）を Migration 6 として追加する。
     - 各トライアルの数値実行は `asyncio.to_thread` でイベントループをブロックせずに実行し、SQLite 書き込みはコントローラのメイン非同期ループのみが行う（単一ライター原則）。
     - コントローラ再起動時に残留していた `queued`/`running` キャンペーンは安全に `cancelled`（`controller_restart`）へ遷移させ、部分的な偽判定を公開しない。
  3. **厳格な予算上限と安全停止:**
     - シード数（2〜12）、水平線 tick 数（20〜2000）、壁時計時間上限（`max_walltime_seconds <= 1800`）、総試行回数上限（`max_runs <= 36`）を事前検証する。
     - 試行間およびステップ実行中にキャンセルフラグと壁時計期限を監視し、上限超過時は例外クラッシュせず `status = "budget_exceeded"` として安全停止する。
  4. **統計評価・証拠レベル（E1–E3）・チェリーピッキング防止（`discoveries.py`）:**
     - `alife_lab.analysis.stats.compare`（パーミュテーション検定、Cliff's delta、パーセンタイルブートストラップ 95% CI）を用いて Treatment vs Control および Treatment vs Midpoint-Intervention を評価する。
     - 判定規則：
       - Treatment vs Control が方向・効果量・p 値条件を満たさない場合 → `verdict = "rejected"`, `evidence_level = "E1"`。
       - 対照比較のみ通過（介入アームなし） → `verdict = "validated"`, `evidence_level = "E2"`。
       - 対照比較＋中間因果介入アームの両方が通過 → `verdict = "validated"`, `evidence_level = "E3"`。
       - 対照比較は通過したが中間因果介入が仮説方向を支持しない場合 → `verdict = "inconclusive"`, `evidence_level = "E2"`。
     - `DiscoveryService.register_research_campaign` により、**検証成功（`validated`）だけでなく棄却（`rejected`）・判定保留（`inconclusive`）も必ず `DiscoveryLedger` へ自動登録**し、プロベナンスアンカー Run（`runs(id)` 外部キー整合＋`manifest.json` 永続化）と構造化レポート（Observations / Hypothesis / Limitations / Next Experiment）を残す。
  5. **REST API エンドポイント（`src/alife_lab/api/app.py`）:**
     - `GET /api/v1/research-agent/templates`
     - `GET /api/v1/research-agent/campaigns`
     - `POST /api/v1/research-agent/campaigns`（セッショントークン保護、201）
     - `GET /api/v1/research-agent/campaigns/{campaign_id}`
     - `POST /api/v1/research-agent/campaigns/{campaign_id}/cancel`（セッショントークン保護）

- **帰結と実測:**
  - `civ_norms_altruism`（3 シード・140 tick・中間 `abolish_norms`）は `validated / E3`（`treatment_mean=10.33`, `control_mean=0.0`, `intervention_mean=2.0`, `cliffs_delta=1.0`, `causal_cliffs_delta=1.0`, 保存残差 `1.91e-11`）を自動検証・台帳登録した。
  - `civ_symbols_polarization`（2 シード・60 tick・中間 `shuffle_symbols`）は `validated / E3`（`treatment_mean=0.481`, `control_mean=0.0`, `intervention_mean=0.143`, 保存残差 `6.37e-12`）を自動検証した。
  - `civ_null_sanity_check`（`no_norms` vs `no_norms`）は偽陽性ゼロで `rejected / E1` として正直に棄却され、かつ `DiscoveryLedger` に棄却記録が永続化された。
  - 既知の制約: 現段階では CPU ローカルスレッドによる逐次トライアル実行であり、複数 GPU やクラスタ並列ディスパッチは今後の拡張対象とする。また独立再実装検証（E4）は自動キャンペーン範囲外である。
