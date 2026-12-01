# ADR 0059: 創発する文化圏・紋章ベクトル・社会規範（`civilization_world` Slice 3）

- **ステータス:** 採択（2026-12-01）
- **背景:**
  Slice 1（[ADR 0057](0057-endless-mode-and-civilization-world.md)）では無限稼働・地形・気候時代・道路・共有施設・遺跡発掘を構築し、Slice 2（[ADR 0058](0058-connectome-civilization-hybrid.md)）では実測コネクトーム由来 16 細胞再帰脳とシャッフル配線対照を導入した。次の研究柱として、市民集団が外部報酬関数なしで地域的な**文化的紋章（Symbol Vector）**と**4 次元の社会規範（分配・公共投資・外集団信頼・制裁）**を社会的相互作用のみから形成し、空間・文化クラスタとして**文化圏（Polities）**が自律的に興隆・分裂・消滅する機構と、その因果的検証のための陰性対照・途中介入を実装する必要がある。

- **決定事項:**
  1. **仕様拡張と後方互換性（`core/spec.py`）:**
     - `CivilizationWorldSocial`（`allow_polities`, `allow_norms`, `allow_symbols`, `norm_drift_rate`, `symbol_drift_rate`, `polity_cluster_threshold`, `sanction_cost`, `sharing_fraction`）を追加する。
     - `CivilizationWorldDynamics.social: CivilizationWorldSocial | None = None` とし、`None` 時はカスタムシリアライザでキー自体を省略する。これにより既存の Slice 1・Slice 2 全 8 プリセットの `spec_hash` および実行乱数ストリームを 100% 不変に保つ。
     - 9 つの受動観測指標（`polity_count`, `largest_polity_share`, `cultural_polarization`, `norm_generosity_mean`, `norm_trust_mean`, `norm_civic_mean`, `norm_sanction_mean`, `altruistic_transfers`, `sanction_events`）を `CivilizationWorldMetric` およびマニフェストへ追加する。
  2. **厳格な 3 層分離（Genotype / Lifetime / Culture）:**
     - `CivAgents` の文化層へ `symbol_vec (n, 4)`、`norms (n, 4)`（`[sharing, civic, trust, sanction]`）、`polity_id (n,)`（未所属 `-1`）を追加する。
     - `make_offspring` で誕生する次世代個体は、親の規範・文化圏 ID・紋章を**絶対に自動継承しない**（常に `norms = 0.5`, `polity_id = -1`, `symbol_vec = [0.5, 0.5, 0.5, 0.5]` で初期化）。文化圏への帰属や規範・紋章は出生後の局所的な社会的交流を通じてのみ獲得される。
     - tick 0 初期化では、`allow_symbols=True` の場合に中立ベクトル `[0.5, 0.5, 0.5, 0.5]` と直交する正四面体プロト紋章（4 象限で対称・ペア内積 `-1/3`）＋ノイズを単位正規化して配置する。
  3. **外部報酬なし・厳密物質保存下の規範および文化ダイナミクス（`polities.py`, `model.py`）:**
     - **分配規範（Sharing）:** 余剰エネルギー個体（`energy > 7.5`）が近隣の飢餓個体（`energy < 3.5`）へエネルギーを自発分配する（紋章類似度と外集団信頼で確率ゲート、物質保存則に非干渉・個体エネルギー総量保存）。
     - **外集団信頼（Out-group Trust）:** 異文化圏間の物々交換および水平技術伝達の成立確率をゲートし、異集団交易の成功で緩やかに上昇する。
     - **公共投資規範（Civic）:** 穀倉への自発備蓄、施設建設のエネルギー閾値低下（建設コスト `build_cost_a/b` は 100% 厳密保存消費）、および近傍施設の自発保守を促進する。
     - **制裁規範（Sanction）:** 高制裁規範個体が自身のコスト（`sanction_cost`）を払って近傍の低分配フリーライダーへペナルティを与え、相手の分配規範を上方修正する。
     - **有界信頼（Bounded-Confidence）文化同化と境界形成:** 未所属の新生児は近傍コミュニティの紋章を迅速に学習し、既所属個体は類似紋章（`cos > 0.25`）と同化しつつ対立紋章（`cos < 0`）との境界を維持することで、単一の灰色平均への自明な拡散を防ぎながら長期の分裂・統合を可能にする。
  4. **重心一貫型・空間文化クラスタリングと年代記連携:**
     - 20 tick ごと（および初期化・記号シャッフル介入時）に、空間近接（半径 `5.5`）かつクラスタ平均紋章とのコサイン類似度 `>= polity_cluster_threshold`（最小 5 体）で文化圏を抽出する。単連結チェイニングによる異文化誤結合を防止しつつ、前 tick 文化圏とのメンバー重複・重心/紋章一致で `polity_id` の連続性を維持し、`polity_emerged` / `polity_split` / `polity_dissolved` を文明年代記へ記録する。
  5. **因果介入と陰性対照プリセット:**
     - tick 境界因果介入として `abolish_norms`（規範の有効/無効切替と無効化時の全個体 `0.5` リセット、`norms_abolished` 記録）および `shuffle_symbols`（生存個体間で紋章ベクトルをランダム置換し文化圏を再計算、`symbols_shuffled` 記録）を追加する。
     - 3 プリセット（`civilization_world_polities`, `civilization_world_no_norms`, `civilization_world_random_symbols`）を追加し、規範除去・中立紋章とのペア比較を可能にする。
  6. **可視化と検査 API（`codecs.py`, `adapter.py`）:**
     - 文化圏有効時に地形・道路・施設・遺跡を遮らない控えめな領土オーラと市民外枠アクセントで紋章色を描画する。
     - `inspect()` に `social` サマリー（文化圏一覧・4 規範平均・分極度・分配/制裁回数）および `civ_agent` 内の `polity_id` / `emblem_hex` / `norms` を返却し、チェックポイント直列化で bit-exact 復元と過去チェックポイント互換を保証する。

- **帰結と実測:**
  - CPU 単独 300 tick 実測（280 体規模）において、`civilization_world_polities` は約 137 tick/s・保存残差 `6.2e-11` で 3 つの鮮明な文化圏（最大シェア `54.3%`、文化分極度 `0.644`、分配 `32` 回、制裁 `143` 回、`polity_emerged/split/dissolved` 全発生）を創発した。
  - 陰性対照 `civilization_world_no_norms` は分配 `0`・制裁 `0`・全規範 `0.500` を維持し、`civilization_world_random_symbols` は文化分極度 `0.000` を維持した。
  - 既知の制約: 文化圏クラスタは重心一貫型アルゴリズムで 20 tick 間隔に更新されるため、極めて短命な（20 tick 未満の）一時的集まりは年代記に記録されない。また紋章空間は 4 次元単位球面であり、任意長言語・記号文法の発達は今後の拡張対象とする。
