# 無限神経文化文明ワールド（`civilization_world`）＆ 自律研究エージェント（§9.5）統合設計書

- **文書種別:** 長期・大規模機能実装マスター設計書（Living Design Document — 各スライス完了ごとに更新）
- **初版作成:** 2026-11-29
- **位置付け:** ALife Lab の既存 25 基質・全プリセット・`spec_hash`・CPU-only CI を一切破壊せず、**2 本の大きな新柱**を縦割りスライス（`engine → service/API → UI → persistence → tests`）で段階実装する。
  1. **柱 A：無限時間稼働・神経文化文明ワールド（`civilization_world`）**
     - 無制限ステップ実行（`max_steps = 0`）＋自動メモリ/チェックポイント整理
     - 地形・気候時代（豊穣期・乾燥期・氷河期・鉱脈隆起）・生態サイクル
     - 物理的ニッチ構築：**踏み分け道/交易路（Roads）**・**共有施設（穀倉・工房・図書館）**・**崩壊後の古代遺跡（Ruins）と後世の発掘による技術再発見**
     - **コネクトーム脳 × 文明ハイブリッド**：実測生物コネクトーム由来モチーフによる意思決定 vs シャッフル配線比較
     - **創発する文化圏・紋章/記号・社会規範・文明年代記（World Chronicle）**
  2. **柱 B：ブラウザ管理型・自律研究エージェント（§9.5 Autonomous Research Loop）**
     - 既存の REST/WebSocket API・ジョブ実行系・因果分岐介入・`DiscoveryLedger`（E0–E4）を接続し、**「仮説提案 → ペア対照実験 → 中間因果介入 → 統計検定 → 発見台帳への検証登録または棄却記録」**を上限予算付きで自動実行・可視化する。
     - 無限稼働中の文明ワールドから相転移・遺跡再発見・崩壊などの異変を自動検知し、自動ブックマーク＋ワンクリック因果検証へ接続する。

---

## 0. 全体ロードマップと進捗トラッカー

| スライス | 対象 ADR | 内容 | 受け入れゲート | 状態 |
|---|---|---|---|---|
| **Slice 1** | [ADR 0057](../decisions/0057-endless-mode-and-civilization-world.md) | 基盤の無限稼働化（`max_steps = 0`・ローリング保存整理・`local_endless` プロファイル・日本語 Run 名許可）＋ `civilization_world` 中核（地形・気候時代・道路・共有施設・遺跡と発掘・文明年代記・厳密収支・因果介入・GUI パネル・プリセット＆対照） | 保存誤差 `<= 1e-9`、チェックポイント決定論一致、長期連続稼働メモリ安定、API/GUI 完結、UI クリーン性ガード合格 | **完了（2026-11-29）** |
| **Slice 2** | [ADR 0058](../decisions/0058-connectome-civilization-hybrid.md) | コネクトーム脳 × 文明ハイブリッド（実測ハエ/線虫由来神経モチーフ制御器 vs 次数保存シャッフル配線対照 vs MLP 比較、3層分離維持、途中シャッフル因果介入、脳活動×文明インスペクタ UI） | 配線シャッフル対照で行動・脳動態差を定量比較、保存誤差 `<= 1e-8`、CPU-only 高速動作、決定論再現 | **完了（2026-12-01）** |
| **Slice 3** | [ADR 0059](../decisions/0059-emergent-polities-and-norms.md) | 創発する文化圏・紋章/記号ベクトル・社会規範（分配/公共投資/見知らぬ個体への信頼/制裁）・文化圏マップ表示・分裂/統合年代記・規範除去/記号シャッフル介入 | 規範・記号アブレーション因果テスト、文化圏クラスタ指標、GUI 文化圏オーバーレイ | **完了（2026-12-01）** |
| **Slice 4** | [ADR 0060](../decisions/0060-autonomous-research-agent.md) | §9.5 自律研究エージェント（宣言的キャンペーン設計・予算上限・ペア対照自動実行・中間因果介入・E0–E4 発見台帳自動登録/棄却記録・構造化レポート UI） | 偽陽性防止（陰性結果の全記録）、予算超過強制停止、GUI から起動・監視・閲覧完結 | **完了（2026-12-01）** |
| **Slice 5** | [ADR 0061](../decisions/0061-long-horizon-watcher-and-scaling.md) | 長期放置向け異変検知ウォッチャー（自動チェックポイント栞・相転移アラート・ワンクリック因果検証連携）＋ 数十万 tick スケーリング＆リソース平坦性ベンチマーク報告書 | 10k+ tick 実測（メモリ平坦・ディスク上限内・再現検証）、スケーリング報告書確定 | **完了（2026-12-01）** |

---

## 1. 科学的原則と絶対に守る境界

1. **外部スコアなし・事前定義技術ツリーなし（Open-Endedness）:**
   - 市民個体の適応度は世界内の生存・代謝・繁殖のみから生じ、文明スコアを外部から最適化しない。
   - 技術手順は `eval`/`exec` を一切含まない安全な許可リスト DSL 演算列の合成・改良で生成される。
2. **厳密な物質保存則（Exact Mass Conservation）:**
   - 地形上の資源、個体の所持在庫、稼働中の施設（穀倉・工房・図書館）、そして崩壊後の**遺跡（Ruins）**に含まれる素材 A / B の総量は毎 tick で厳密に保存される：
     $$\text{initial} + \text{inflow} = \text{field} + \text{agent\_inv} + \text{structures} + \text{ruins} + \text{consumed} + \text{decayed}$$
   - 保存則の最大残差 `resource_ledger_residual <= 1e-9` を全ステップ・全介入・遺跡生成/発掘/風化を通じて不変条件としてテストする。
3. **3 層分離の厳格維持:**
   - **遺伝（Genotype）**・**生涯状態（Lifetime: 体力・在庫・生涯学習差分）**・**文化/社会（Culture: 獲得スキル・規範・紋章・外部記憶）**を分離し、出生時に生涯学習差分と文化スキルは自動継承されない（明示的な伝達チャネル経由でのみ伝達）。
4. **陰性対照と因果介入を第一級に扱う:**
   - 「遺跡発掘が文明復興を早めるか」「道路形成が交易圏を広げるか」「気候時代が多様性や移住を促すか」「生物コネクトーム配線がシャッフル配線と異なる社会動態を生むか」を、**同一環境乱数ストリームを共有する比較対照プリセット**と**実行中の中間因果介入**で検証可能にする。
5. **GUI-First ＆ クリーンなユーザー向け UI（AGENTS.md Boundary #11, #12）:**
   - 全機能・全アッセイ・全介入をブラウザ GUI から完結操作可能にする。
   - ユーザー向け GUI 文言・ガイド本文には一切の設計書番号（`Slice 1`, `ADR`, `§9.5`, `F*`, `S*`, `P*`, `H*` 等）や生の開発者識別子を出さない。

---

## 2. プラットフォーム基盤の無限時間稼働設計（Slice 1）

### 2.1 `max_steps = 0`（無制限モード）
- `RunnerSpec.max_steps` の下限を `ge=1` から `ge=0` に拡張する（`0` はステップ上限なしの**無制限稼働モード**を意味する）。
- 既存プリセット（すべて `max_steps >= 1`）の仕様ハッシュおよび挙動は一切変化しない。
- `worker.py` は `max_steps > 0 and self.tick >= max_steps` の場合のみ完了停止する。
- `controller.py` の `fork` / `paired_fork` および `executors.py` の検証ロジックも `max_steps == 0` を正当な無制限設定として扱う。

### 2.2 無限稼働時のディスク・壁時計時間管理
- 新規実行プロファイル `configs/execution_profiles/local_endless.yaml` を追加する：
  - `max_walltime_seconds: 0`（壁時計時間上限なし、`worker.py` で `> 0` のときのみ期限判定）
  - `max_disk_mb: 8192`
  - `checkpoint_retention: 12`（定期チェックポイントのローリング保持上限）
- **ローリング・チェックポイント整理（Rolling Checkpoint Retention）:**
  - `worker.py` が `reason == "periodic"` のチェックポイントを書き出す際、上限 `checkpoint_retention`（`> 0`）を超える古い定期チェックポイントファイルを安全に整理する。
  - **保護対象（絶対に自動削除しない）:** `initial`（tick 0）、`manual`（手動保存）、`milestone`（異変・時代転換の栞）、`final` / `shutdown`、および直近 `K` 件の `periodic` チェックポイント。
  - これにより数時間〜数日間の連続稼働でもディスク使用量が頭打ち（`O(1)`）になり、かつ最新状態からの確実な復元・分岐が可能となる。

### 2.3 Run 名の Unicode 対応（緊急品質修正）
- `core/spec.py` の `_NAME` 検証は従来 ASCII のみ（`^[A-Za-z0-9_.\- ]+$`）だったため、日本語化された世界カタログから実験を作成するとバリデーションエラーになる問題があった。
- 制御文字・パス区切り文字（`/`, `\`, NUL 等）のみを禁止する安全な Unicode 許可パターンへ緩和し、既存の全 ASCII プリセットの `spec_hash` を維持しつつ日本語タイトルでの実験作成を完全にサポートする。

---

## 3. 新基質 `civilization_world` の詳細設計

### 3.1 空間・地形・気候時代（Slice 1）
- **2D 連続空間＋格子地形**（既定 `40×40` 格子、`width=height=40.0`、周期境界）：
  - **標高マップ（`elevation`）:** シード決定論の多重調和地形（低地の肥沃な谷・中腹の森林/資源帯・高地の鉱脈尾根）。高地ほど移動コストが高いが素材鉱脈が豊富。
  - **踏み分け道・交易路（`road` 場、`[0, 1]`）:** 個体が移動したマスの `road` 値が上昇し、未利用の道は極めて緩やかに風化する。道が発達したマスでは移動エネルギー消費が最大 60% 軽減され、集落間に有機的な交易ハイウェイが刻まれる。
  - **気候時代（Climate Epochs）:** 複数の長期周期が重なる非単調な気候変動（`abundance` 豊穣 / `temperate` 温暖 / `drought` 乾燥 / `ice_age` 氷河 / `mineral_surge` 鉱脈隆起）。食料再生率・代謝負荷・資源分布の軸が時代とともに移り変わり、移住・集落衰退・復興を引き起こす。

### 3.2 共有施設・崩壊遺跡・考古学的発掘（Slice 1）
- 個体は手持ちの素材 A・B（および高度な構成的スキル）を用いて、マップ上に持続的な**建造物（`Structure`）**を建設できる：
  - **穀倉（`granary`）:** 余剰食料を備蓄し、飢饉・氷河期に近隣個体へ補給する。
  - **工房（`workshop`）:** 近傍での素材加工・合成効率を高める。
  - **図書館／記念碑（`library`）:** 保持している最高水準の DSL 技術手順（最大 3 件）を刻み、世代や死を超えて周囲の個体へ非同期に伝授する。
- **崩壊と古代遺跡（`Ruin`）への転化:**
  - 一定期間メンテナンス（近隣利用）が途絶えた施設、あるいは気候危機で放棄された集落の施設は、即座に消滅するのではなく**「古代遺跡（Ruin）」**へ転化する。
  - 遺跡は内蔵していた素材質量の一部を保持したまま数千 tick にわたり地形上に残り、**図書館に刻まれていた古代の DSL 技術タブレットを封印保持**する。
  - 後世の個体（あるいは絶滅後の移住再定住波）が遺跡の近くで採集・探索を行うと、**発掘（Excavation）**が成立し、失われていた古代技術を再発見（`ruin_rediscovery`）して文明が一気に再興する。遺跡は最終的に風化すると残余素材を厳密に土壌へ返還し、保存則残差 `0.0` を保つ。

### 3.3 絶滅からの再定住（Infinite-Horizon Reseeding）
- 無限稼働モードにおいて氷河期などの過酷な時代で人口が 0 になった場合、`allow_migration_reseed = True`（既定オン、対照実験ではオフ可能）であれば、一定待機期間後に少数の**新世代移住集団（素朴な初期スキルのみを持つ）**がマップ外縁から到着し、**先代文明が残した道路網と古代遺跡の上で新しい文明時代（Era + 1）**を開始する。
- これにより、文字通り無限時間にわたり「興隆 → 技術革新 → 気候危機・崩壊 → 遺跡化 → 再移住と発掘 → 次代文明の勃興」という壮大なサイクルが自律的に回り続ける。

### 3.4 境界付きメモリ圧縮と文明年代記（World Chronicle）
- **有界メモリ管理（Bounded Memory Compaction）:**
  - 死亡個体の補助辞書は死亡時に即時解放する。
  - `SkillRegistry` は定期的に（例：200 tick ごと）、現在どの生存個体・稼働施設・遺跡からも参照されず、かつアクティブスキルの祖先鎖にも含まれない絶滅スキルを整理し、統計サマリーのみを保持する。
  - `Chronicle`（文明年代記）と `trade_events` はリングバッファ（重要マイルストーンは最大 256 件を時代別に間引き保持）とし、100 万 tick 回してもメモリ・チェックポイントサイズが定数上限内に収まる。
- **自動検出される年代記イベント:**
  - `era_started`（新時代の開始・移住再定住）
  - `climate_shift`（気候時代の転換）
  - `settlement_founded`（施設集積による集落形成）
  - `tech_breakthrough`（過去最高の技術深さ・効率の更新）
  - `ruin_formed`（施設の遺跡化）
  - `ruin_rediscovered`（古代遺跡からの失われた技術の再発見）
  - `population_bottleneck` / `civilization_collapse`（人口急減・崩壊）

### 3.5 次期スライス拡張ポイント（Slice 2〜3 設計予約）
- **Slice 2（コネクトーム脳ハイブリッド）:** `controllers.py` の方策インターフェースをプラガブル設計とし、`mlp` に加えて `connectome_motif`（実測 *C. elegans* / *Drosophila* キノコ体由来モチーフ）および `connectome_shuffled`（次数保存シャッフル対照）を差し替え可能にする。
- **Slice 3（文化圏・紋章・規範）:** 個体配列に `symbol_vec (n, 4)` と `norms (n, 4)`（分配・公共投資・信頼・制裁）を追加し、空間クラスタリングで創発する文化圏（Polities）を可視化・介入可能にする。

---

## 4. §9.5 自律研究エージェント設計（Slice 4〜5）

### 4.1 ワークフロー契約
```text
Hypothesis Proposal (structured template + budget + null hypothesis + confounders)
  -> Paired Control Dispatch (treatment + negative control via standard worker/job queue)
  -> Midpoint Causal Intervention Fork (e.g., destroy_ruins / erase_culture / shuffle_wiring)
  -> Statistical Evaluation (multi-seed Cliff's delta, bootstrap 95% CI, permutation p)
  -> DiscoveryLedger Verdict (E1 / E2 / E3 validated OR explicit rejected / inconclusive record)
  -> Structured Report (Observations / Hypothesis / Limitations / Next Experiment + run_ids)
```
- 任意コード実行（`eval`/`exec`）は一切禁止し、検証可能な宣言的キャンペーン定義のみを許可する。
- 全試行（棄却された陰性結果を含む）を SQLite の専用テーブルと `DiscoveryLedger` に永続化し、都合のよい結果だけの切り取り（チェリーピッキング）を構造的に防止する。

---

## 5. 更新履歴
- **2026-11-29:** 初版策定（Slice 1〜5 マスター計画確定、Slice 1 着手）。
- **2026-11-29:** **Slice 1 完了** — 無制限稼働モード（`max_steps = 0`・`local_endless`・ローリングチェックポイント保持・Unicode Run 名対応）、`civilization_world` エンジン/プリセット 5 種（主実験＋対照 4 種）/因果介入 6 種/GUI（`CivilizationPanel`・年代記・無制限トグル・検査パネル）を実装し、CPU 単独 2,000 tick 実測（約 178 tick/s、保存則残差 `1.3e-11〜3.4e-9`、スキル登録数・年代記サイズ有界）および backend/frontend/ruff 全検証に合格。次は Slice 2（コネクトーム脳 × 文明ハイブリッド）へ進行予定。
- **2026-12-01:** **Slice 2 完了** — [ADR 0058](../decisions/0058-connectome-civilization-hybrid.md) に基づき、`brain.py` に 16 細胞コネクトーム再帰脳モチーフ（ハエ・キノコ体学習回路 `drosophila_mb` 37 化学シナプス、線虫・走化性/指令回路 `celegans_command` 24 化学＋11 双方向ギャップ結合）と `make_shuffled_csr` による次数保存シャッフル対照を実装。非遺伝膜電位 `brain_v` の 3 層分離、途中シャッフル因果介入 `shuffle_wiring`、新プリセット 3 種、GUI コネクトーム脳モニター＆個体ニューロン検査パネル、全検証（mypy/ruff/pytest/vitest/build）に合格。CPU 実測で約 230 tick/s（280 体）、保存残差 `<= 7.6e-11`、集団神経同期度は線虫 `0.029`・ハエ `0.017` vs シャッフル対照 `0.006`。次は Slice 3（創発する文化圏・紋章・社会規範）へ進行予定。
- **2026-12-01:** **Slice 3 完了** — [ADR 0059](../decisions/0059-emergent-polities-and-norms.md) に基づき、`polities.py` に 4 次元単位球面上の文化紋章ベクトル（中立新生児と直交する 4 象限正四面体プロト紋章＋有界信頼同化）・4 社会規範（分配・公共投資・外集団信頼・コスト付き制裁）・重心一貫型の空間文化クラスタリング（`polity_emerged` / `polity_split` / `polity_dissolved` 年代記記録）を実装。出生時の厳格 3 層分離（`norms=0.5`, `polity_id=-1`, `symbol_vec=[0.5]*4`）、途中因果介入 2 種（`abolish_norms` / `shuffle_symbols`）、新プリセット 3 種（主実験＋規範除去対照＋中立紋章対照）、9 指標、既存 8 プリセット `spec_hash` 100% 不変を確認。CPU 単独 300 tick 実測（280 体）で主実験 137 tick/s・保存残差 `6.2e-11`・3 文化圏創発・分極度 `0.644`・分配 32 回・制裁 143 回（規範除去対照は分配 0・制裁 0、中立紋章対照は分極度 `0.000`）。次は Slice 4（§9.5 自律研究エージェント）へ進行予定。
- **2026-12-01:** **Slice 4 完了** — [ADR 0060](../decisions/0060-autonomous-research-agent.md) に基づき、SQLite Migration 6（`research_campaigns` / `research_trials`）、`service/research_agent.py`（任意コード実行なしの宣言的 5 テンプレート＋カスタム対照仮説、予算上限・壁時計超過 `budget_exceeded`・途中キャンセル、`alife_lab.analysis.stats.compare` によるペア対照＋中間因果介入 E1–E3 判定、構造化レポート生成）、`DiscoveryService.register_research_campaign`（validated/rejected/inconclusive 全件の自動台帳登録・プロベナンスアンカー Run 連携）、および `/api/v1/research-agent/*` REST API 5 エンドポイントを実装。実測で `civ_norms_altruism`（3 シード・140 tick）および `civ_symbols_polarization`（2 シード・60 tick）が `validated / E3`（保存残差 `<= 1.9e-11`）、`civ_null_sanity_check` が偽陽性ゼロの `rejected / E1` として台帳登録されることを確認。次は Slice 5（異変検知ウォッチャー＆長期スケーリング報告書）へ進行予定。
- **2026-12-01:** **Slice 5 完了（全 5 スライス完遂）** — [ADR 0061](../decisions/0061-long-horizon-watcher-and-scaling.md) および[長期スケーリング報告書](../reports/civilization_endless_scaling_report.md)に基づき、SQLite Migration 7（`watcher_alerts`）、受動型 O(1) メモリ異変検知ウォッチャー `LongHorizonWatcher`（6 種相転移・異常検出＋クールダウン＋ローリング整理から絶対保護される自動 `milestone` 栞保存＋Slice 4 ワンクリック因果検証連携）、REST API 4 エンドポイント、LiveLab ウォッチャー UI、および CPU 単独長期ベンチマーク（`scripts/bench_civilization_endless.py`）を実装・実測。実測結果：`civilization_world_endless` 10,000 tick が **201.39 tick/s**・チェックポイント容量比 **1.000x**（1200.9 → 1201.1 KB）・最大保存残差 `7.49e-08`・bit-exact 復元一致、`connectome_worm` 5,000 tick が **164.41 tick/s**（0.990x・残差 `4.50e-08`）、`polities` 5,000 tick が **102.70 tick/s**（0.994x・残差 `3.32e-08`）。柱 A（無限神経文化文明ワールド）と柱 B（ブラウザ管理型・自律研究エージェントループ）の全 5 スライスを完了。
