# ALife Lab マルチモデル全体レビュー統合レポート＆Phase 2 改修記録（2026-12）

- **作成日:** 2026-12-03
- **レビュー参加モデルと透明性注記:**
  - **Gemini 4 Carbon（`@carbon-auditor`）:** リポジトリ全体の科学的厳密性・アーキテクチャ・UX コピーの独立監査を実施。
  - **GPT-6.2-Astra（Codex 経由、モデルスラッグ `gpt-6.2-astra`）:** 統計設計・保存則ゲート・スイープ予算・グラフシャッフル・チェックポイント整合性の独立監査を実施。
  - **Claude Opus 5.5（`claude-opus-5-5-high`）:** レビュー実行時にプロバイダ側 429 `RESOURCE_EXHAUSTED` が返却されたため、本フェーズでは Gemini 4 Carbon と GPT-6.2-Astra の強く収斂した指摘を優先採択した（Opus 5.5 の未完了は事実として明記）。

---

## 1. 両レビューで収斂した P0 / P1 課題と採択した改修

| 優先度 | 指摘事項（Carbon / GPT-6.2-Astra 収斂） | 採択した実装・修正箇所 |
|---|---|---|
| **P0** | **`DiscoveryLedger` での `autonomous_hypothesis` クラッシュ・生識別子露出・ゴースト Run 汚染:** `plan` に `seeds`/`checks`/`max_evidence_level` が欠落し詳細画面がクラッシュ、`start_assay` で `KeyError`、アンカー Run がライブラリ一覧を汚染していた。 | `service/discoveries.py` で `plan` に `seeds` / `checks` / `max_evidence_level="E3"` / `scoring_rule_version="v2_paired_conservation_gated"` を完全出力し、`start_assay` に安全なガードを追加。`service/controller.py` の `list_runs` で既定 `include_internal=False` により `research_campaign:*` アンカー Run を除外（`get_run` / `provenance` は維持）。UI 側（`Discoveries.tsx` / `i18n.ts`）で安全描画と日本語化を完了。 |
| **P0** | **同種比較の交絡（Confounded Control）:** `civ_connectome_synchrony` が線虫（ギャップ結合 11 本）とハエ・シャッフル（ギャップ結合 0 本）を比較していた。また `brain.py` の化学シナプスシャッフルが小規模 16 細胞グラフで自己ループや多重辺を作り得た。 | `configs/presets/civilization_world_connectome_worm_shuffled.yaml`（線虫 `celegans_command` の同種シャッフル対照）を新設し、`civ_connectome_synchrony` の対照を差し替え。`brain.py` に化学・ギャップ結合双方の厳密な単純グラフ Maslov-Sneppen 次数保存辺交換シャッフルを実装（辺数・入次数・出次数・Dale 符号＆重み多重集合を完全保存、自己ループ 0・重複辺 0）。 |
| **P1** | **自律研究ループの統計・保存則ゲート・日英二言語レポート:** 同一シード対なのに非対応検定を使っており、累積カウンタで介入前の値が介入後の効果を希釈していた。保存則破綻時や少数シード時の昇格ガード、日本語 UI への英語レポート漏れも課題だった。 | `service/research_agent.py` を `v2_paired_conservation_gated` へ刷新：シード厳密結合（`paired_count`, `missing_*_seeds`, `seed_pairs`）、対応付き符号反転パーミュテーション検定＋対応付きブートストラップ 95% CI、累積指標の介入後増分 `val(T) - val(mid)` 比較、全 tick 保存残差監視（`max_conservation_residual <= 1e-6`, `conservation_ok`, `first_violation_tick`）、`paired_count < 3` または保存則違反時の E2/E3 昇格ブロック、日英 `report_i18n` 生成、および `source_checkpoint_id` / `base_spec_override` による履歴分岐反事実キャンペーン対応を実装。 |
| **P1** | **無限稼働プリセットでのスイープ予算破綻:** `max_steps = 0` のプリセットをスイープへ渡すと終了せず予算計算も 0 tick になっていた。 | `core/sweep.py` に省略時非出力（既存ハッシュ不変）の `observation_horizon` を追加し、`service/sweeps.py` で `max_steps == 0` かつ `observation_horizon` 未指定を明示拒否、指定時は全派生 Run の `max_steps` へ伝播し正確な総 tick 予算を算出。 |
| **P1** | **ウォッチャーの栞紐付け・文脈乖離・他基質カバレッジ不足:** マイルストーン栞が tick 窓頼みで、追試起動時に対象 Run の `ExperimentSpec` と `checkpoint_id` を引き継いでいなかった。 | `service/watcher.py` で明示的 FIFO 待機キュー（`pending_milestone_batches`）による決定的 ID 紐付け（`detected_tick` / `checkpoint_tick` 記録）を実装し、`investigate_alert` から対象 Run の `ExperimentSpec` と `alert.checkpoint_id` を `ResearchAgentService` へ連携。さらに `bff`（`higher_order_entropy`）・`cultural_world`（`division_of_labor_index`）・`fly_world`（`signal_mi_bits`）の軽量検出器を追加。 |
| **P1** | **遺跡知識のみの因果分離と `seed_migrants` 時代インクリメント:** 遺跡崩壊テストに石材質量を残したまま知識のみ消す介入がなく、生存中への移住追加でも `era` が増えていた。 | `substrates/civilization_world/interventions.py` / `adapter.py` に `erase_ruin_inscriptions`（遺跡の質量・位置を 100% 保持したまま刻印スキルのみ消去）を追加。`seed_migrants` は絶滅時（`n == 0`）または明示 `new_era=True` 時のみ `era` を進め、`era_started` 詳細に `climate` を含めるよう修正。 |

---

## 2. 追加した新実験プリセット・自律研究テンプレート

1. **新プリセット（既存 8 プリセットの `spec_hash` は 100% 不変を確認）:**
   - `civilization_world_connectome_worm_shuffled`: 線虫 16 細胞指令回路の同種 Maslov-Sneppen 次数保存シャッフル対照。
   - `civilization_world_neuro_polities`: 線虫コネクトーム脳 × 創発文化圏・紋章・4 社会規範 × 変動気候時代の統合世界。
2. **自律研究テンプレート（5 種 → 8 種へ拡充、基質横断対応）:**
   - `civ_connectome_synchrony`: 対照を同種 `civilization_world_connectome_worm_shuffled` へ修正。
   - `civ_ruins_renaissance`（新規）: 遺跡発掘と知識再興（`civilization_world_endless` vs `civilization_world_no_ruins`、中間介入 `erase_ruin_inscriptions`）。
   - `civ_neuro_polities_survival`（新規）: コネクトーム脳×社会規範の生存優位性（`civilization_world_neuro_polities` vs `civilization_world_connectome_worm_shuffled`、中間介入 `abolish_norms`）。
   - `cultural_division_of_labor`（新規・基質横断）: `cultural_world` の交易と分業創発（`cultural_world_exchange` vs `cultural_world_no_exchange_control`、中間介入 `forbid_exchange`）。

---

## 3. 実測・検証サマリー（バックエンド）

- 既存 `civilization_world_*` 8 プリセットの `spec_hash`：**8/8 完全不変**。
- `brain.py` Maslov-Sneppen シャッフル（`celegans_command` / `drosophila_mb` 双方）：辺数・出次数・入次数・ギャップ結合次数・対称性・自己ループ 0・重複辺 0 を全項目確認。
- `civ_norms_altruism`（3 シード・120 tick・中間 `abolish_norms`）：`v2_paired_conservation_gated` にて `validated / E3`、`DiscoveryLedger` 自動登録（`seeds`/`checks` 完備）、`list_runs()` のゴースト Run **0 件**。
- `cultural_division_of_labor`（3 シード・60 tick・中間 `forbid_exchange`）：`validated / E3`、最大保存残差 `3.41e-13`。
- 2 シード実行時の昇格ブロック：`civ_symbols_polarization`（2 シード）が `inconclusive / E1` となり、E2/E3 への早計な昇格を正しく防止。
- 無限スイープ保護：`civilization_world_endless` に対する `observation_horizon` 未指定スイープを拒否し、`observation_horizon=120` 指定時に正確な `total_ticks=240` を算出。
- 静的検証：`.venv/bin/ruff check src`、`.venv/bin/ruff format --check src`、`.venv/bin/mypy` をすべて通過。
