# ALife Lab マルチモデル全体レビュー統合レポート・改修記録（2026-12）

- **作成日:** 2026-12-03
- **レビュー参加モデルと経緯の注記:**
  - **Gemini 4 Carbon（`@carbon-auditor`）:** リポジトリ全体の科学的妥当性・設計・UI の日本語表現を独立監査しました。
  - **GPT-6.2-Astra（Codex 経由、モデル識別子 `gpt-6.2-astra`）:** 統計判定・保存則チェック・まとめて比較（スイープ）の予算管理・グラフシャッフル・チェックポイント整合性を独立監査しました。
  - **Claude Opus 5.5（`claude-opus-5-5-high`）:** レビュー実行時にプロバイダ側の 429 `RESOURCE_EXHAUSTED` が返されたため、今回の改修では Gemini 4 Carbon と GPT-6.2-Astra の両方で一致した重要指摘を優先して採択しました（Opus 5.5 が未完了だった点は事実として明記します）。

---

## 1. 両レビューで一致した重要課題と採択した改修

| 優先度 | 指摘事項（Carbon / GPT-6.2-Astra で一致） | 採択した実装・修正内容 |
|---|---|---|
| **P0** | **`DiscoveryLedger` での `autonomous_hypothesis` クラッシュ・内部識別子露出・ダミー実行の混入:** `plan` に `seeds`/`checks`/`max_evidence_level` が欠けており詳細画面がクラッシュし、`start_assay` で `KeyError` が発生。さらに台帳用のダミー実行が実験ライブラリ一覧に紛れ込んでいた。 | `service/discoveries.py` で `plan` に `seeds` / `checks` / `max_evidence_level="E3"` / `scoring_rule_version="v2_paired_conservation_gated"` をすべて出力し、`start_assay` に安全なガードを追加しました。`service/controller.py` の `list_runs` では既定 `include_internal=False` で `research_campaign:*` の内部アンカー実行を一覧から除外します（`get_run` と来歴追跡は維持）。UI 側（`Discoveries.tsx` / `i18n.ts`）でも安全表示と日本語化を完了しました。 |
| **P0** | **比較対象の交絡（種と構造の違いが混在）:** `civ_connectome_synchrony` が線虫（ギャップ結合 11 本）とハエのシャッフル配線（ギャップ結合 0 本）を比べていた。また `brain.py` の化学シナプスシャッフルが 16 細胞の小規模グラフで自己ループや多重辺を作り得た。 | `configs/presets/civilization_world_connectome_worm_shuffled.yaml`（線虫 `celegans_command` の同種シャッフル比較用）を新設し、`civ_connectome_synchrony` の比較対象を差し替えました。`brain.py` には化学シナプス・ギャップ結合の両方で次数・辺数・符号と重みを厳密に保つ単純グラフ辺交換シャッフル（Maslov-Sneppen 法）を実装し、自己ループ 0・重複辺 0 を保証しました。 |
| **P1** | **自律研究ループの統計・資源保存チェック・日英レポート:** 同じシード対なのに非対応検定を使っており、累積指標では途中操作前の値が後半の変化を薄めていた。資源ズレ発生時や少数シード時の昇格防止、日本語画面への英語レポート混入も課題だった。 | `service/research_agent.py` を `v2_paired_conservation_gated` へ刷新しました。同じシード同士の厳密結合（`paired_count`, `missing_*_seeds`, `seed_pairs`）、対応のある符号反転検定と 95% 信頼区間、累積指標の操作後増分 `val(T) - val(mid)` の比較、全ステップの資源ズレ監視（`max_conservation_residual <= 1e-6`, `conservation_ok`, `first_violation_tick`）、3 組未満や資源ズレ時の E2/E3 昇格保留、日英 `report_i18n` 生成、保存場面からの分岐比較（`source_checkpoint_id` / `base_spec_override`）に対応しました。 |
| **P1** | **無制限稼働プリセットでの「まとめて比較」予算破綻:** `max_steps = 0` のプリセットをまとめて比較へ渡すと終了せず、予定計算量も 0 ステップになっていた。 | `core/sweep.py` に省略時非出力（既存ハッシュ不変）の `observation_horizon` を追加しました。`service/sweeps.py` では `max_steps == 0` かつ `observation_horizon` 未指定を明示的に拒否し、指定時は派生する全実行の `max_steps` へ反映して正確な総ステップ数を算出します。 |
| **P1** | **見守りアラートのしおり紐付け・文脈の引き継ぎ・他世界への対応:** 自動しおりがステップ幅頼みで、追試起動時に元の実行設定（`ExperimentSpec`）や保存地点（`checkpoint_id`）を引き継いでいなかった。 | `service/watcher.py` で明示的な待機キュー（`pending_milestone_batches`）による確実な ID 紐付け（`detected_tick` / `checkpoint_tick` 記録）を実装し、`investigate_alert` から元の実行設定と `alert.checkpoint_id` を自律研究サービスへ渡すようにしました。あわせて `bff`（`higher_order_entropy`）・`cultural_world`（`division_of_labor_index`）・`fly_world`（`signal_mi_bits`）の軽量検知器も追加しました。 |
| **P1** | **遺跡の知識だけを消す検証と `seed_migrants` の時代進行:** 遺跡実験で石材などの質量を残したまま知識だけを消す手段がなく、人口が残っている状態での移住追加でも `era` が増えていた。 | `substrates/civilization_world/interventions.py` / `adapter.py` に `erase_ruin_inscriptions`（遺跡の質量と位置を 100% 保ったまま刻印された技だけを消す操作）を追加しました。`seed_migrants` は絶滅時（`n == 0`）または明示的な `new_era=True` のときだけ時代を進め、`era_started` の詳細に `climate` を含めるよう修正しました。 |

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
