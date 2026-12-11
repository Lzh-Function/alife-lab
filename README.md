# ALife Lab — ブラウザで動かす人工生命の実験室

<p align="center">
  <img src="docs/images/civ_diorama_3d.jpg" alt="終わりのない小さな文明を WebGL2 3D ジオラマで観察する様子" width="900">
</p>

**ALife Lab** は、人工生命（Artificial Life, ALife）のさまざまな「世界」を、手元のパソコンで作って・動かして・手を加えて・記録して・比べるための実験室です。操作はすべてブラウザから行い、計算は自分のマシン（CPU、対応環境では GPU）で実行します。

- **多彩な人工生命を 1 か所に（26 種類・169 プリセット）**：ライフゲーム、Lenia、Flow-Lenia、粘菌、自己複製プログラムのスープ（BFF）、ニューラルセルオートマトン、化学反応、プロトセル、エージェント、群れ、物理ボディを持つ生き物（MuJoCo）、**実測データに基づくショウジョウバエや線虫などの脳・体・生態箱・自律進化ワールド**、**文化の積み上がる世界**、そして**終わりのない小さな文明**まで幅広く収録しています。
- **見て直感的に分かる 3D / 2D 表現**：値をそのまま色にした 2D 表示に加えて、建物・街道・住民・文化圏が動く **3D ジオラマ**、3D 地形、時間の積み重ね、光る表示、3D 光る脳、CT スキャン形状の 3D ハエと脳の 2 画面同時表示、3D の生き物と歩容図（歩き方の記録）に対応しています。
- **科学的に確かめられる**：途中保存（チェックポイント）、正確なリプレイ（巻き戻し再生）、分岐比較、まとめて比較（条件 × 乱数の統計比較）、ブラウザ完結の**おまかせ仮説検証（自律研究ループ）**、**長期見守りアラートと自動しおり**、発見台帳と証拠レベル（E0〜E4）を備えています。
- **探せる・進化させられる**：CMA-ES、MAP-Elites、新規性探索（Novelty Search）、IMGEP、ASAL（CLIP を使った探索）、さらに外部スコアなしの自律進化ワールドまで試せます。
- **初めてでも迷わないやさしい日本語 UI**：専門用語をかみ砕いた日本語を既定とし、ガイド・用語集・各設定や計測値の「?」ヘルプを用意しています（英語表示への切り替えにも対応）。

> 研究用の道具として作っています。「見た目が面白いこと」と「科学的に確かめられたこと」は明確に分けて扱います（[証拠レベルと正直な記録](#証拠レベルと正直な記録)）。

---

## 目次

- [終わりのない小さな文明と、文化が積み上がる世界](#終わりのない小さな文明と文化が積み上がる世界)
- [ブラウザで完結する「おまかせ仮説検証」と長期見守り](#ブラウザで完結するおまかせ仮説検証と長期見守り)
- [実データで動かす生き物の脳・体・群れ・人工生命](#実データで動かす生き物の脳体群れ人工生命)
- [何ができるか](#何ができるか)
- [収録している人工生命の世界（全 26 種類）](#収録している人工生命の世界全-26-種類)
- [これまでに確かめたこと](#これまでに確かめたこと)
- [はじめかた](#はじめかた)
- [使い方の流れ](#使い方の流れ)
- [コマンドライン](#コマンドライン)
- [設計の考え方](#設計の考え方)
- [テスト](#テスト)
- [ディレクトリ構成とドキュメント](#ディレクトリ構成とドキュメント)
- [現状と今後](#現状と今後)
- [参考文献・ライセンス](#参考文献ライセンス)

---

## 終わりのない小さな文明と、文化が積み上がる世界

### 1. 小さな文明の世界（`civilization_world`）と WebGL2 3D ジオラマ

| 3D ジオラマ（地形・建物・街道・文化圏・住民・出来事） | 2D マップとリアルタイム計測・文明パネル |
|---|---|
| <img src="docs/images/civ_diorama_3d.jpg" alt="小さな文明の 3D ジオラマ表示" width="440"> | <img src="docs/images/civ_map_2d_panel.jpg" alt="小さな文明の 2D 表示と計測値パネル" width="440"> |

- **終わりなく動く世界**：終了ステップ上限なし（`max_steps = 0`）で長時間回し続けられる設計です。CPU のみでも 10,000 ステップを約 50 秒（約 201 ステップ/秒）で計算でき、メモリ使用量や保存ファイルサイズが増え続けないことを実測で確認しています。
- **地形・気候・街づくり・古代遺跡**：山や平地・肥沃な土地の上で住民が暮らし、よく歩く場所には黄金の街道ができ、穀物倉・工房・図書館が建ちます。気候が干ばつや寒冷期へ移り変わると集落が衰えて施設が**古代遺跡**となり、のちの時代の住民が発掘して過去の技を再発見することがあります。
- **生き物の脳 × 創発するグループと社会のルール**：実測コネクトーム由来の小さな神経回路（線虫・ショウジョウバエ）を住民の脳に載せたり、シンボル色と 4 つの社会ルール（分け合い・公共投資・外集団への信頼・ルール違反への制裁）からグループ（文化圏）が自然に生まれ、分裂・解散していく流れを観察できます。
- **見て楽しい 3D ジオラマ**：WebGL2 / Three.js による立体地形の上に、住民・建物・文化圏リング・物々交換の光のアーチ・分け合いの光・遺跡発掘の波紋をリアルタイム描画します。年代記やグループをクリックするとカメラがその場所へ滑らかに移動します。
- **手を加えて原因を確かめる**：気候の急変、遺跡の碑文だけを消す（石材質量は残す）操作、社会のルールをなくす操作、シンボル色のシャッフル、脳配線のシャッフルなどを途中で実行して変化を比べられます。

### 2. 文化の積み上がる世界（`cultural_world`）

<img src="docs/images/cultural_world_lab.jpg" alt="文化の積み上がる世界：分業と物々交換のライブ観察" width="900">

- **遺伝・一生の学習・伝え合いの 3 層分離**：生まれつきの性質（遺伝）、一生のあいだに覚える経験（生涯学習）、仲間や石碑・道具を通じて引き継がれる技（文化）を明確に分けて扱います。
- **技の改良と外在化、分業と物々交換**：複数の素材から技を組み合わせて改良し、石碑や道具として場に残すことで、発明者が亡くなったあとも次の世代へ技が受け継がれます。得意分野に特化した住民どうしの物々交換や分業が自然に生まれる様子を観察し、「覚えた技だけ消す」「石碑・道具を撤去する」「教え合いを止める」などの操作で因果関係を確かめられます。

---

## ブラウザで完結する「おまかせ仮説検証」と長期見守り

<img src="docs/images/research_agent_campaign.jpg" alt="おまかせ仮説検証の結果画面：シード別ペア比較グラフ、資源バランス確認、統計まとめ、日本語レポート" width="900">

- **ワンクリックで仮説を自動検証（研究ツール → おまかせ仮説検証）**：あらかじめ用意された 8 種類の検証テンプレート（社会ルールと助け合い、シンボル色と分極、コネクトーム配線と同調、街道と移動、古代遺跡の知識再興、脳×社会ルールでの気候危機生存、文化世界での交易と分業、差が出ないはずの健全性チェック）や、自分で組んだ比較仮説をブラウザから実行できます。
- **厳密なペア比較・途中操作・資源チェック**：
  - 同じ乱数シードごとに「試す条件」「比較用の条件」「途中で条件を変えた世界」を厳密にペアで比較し、**シード別のペア比較グラフ**と統計サマリー（平均差・95% 信頼区間・効果量・p 値）を表示します。
  - 累積カウント型の指標では、途中操作のあとに増えた分だけを正しく比較します。
  - 全ステップを通して資源バランスのズレを監視し、ズレやシード数不足があれば自動的に判定を保留して早計な結論を防ぎます。
  - 検証結果は「裏付けあり」だけでなく「裏付けなし（棄却）」「判定保留」も含めて**発見台帳**へ自動登録され、日本語・英語の構造化レポートが残ります。
- **長期見守りアラートと消えない自動しおり**：長時間動いている世界を裏側で静かに見守り、人口の急減・新しい時代への移行・遺跡からの技の再発見・技術の飛躍・グループの変動・分業や合図の急成長などを検知すると、ローリング削除で消えない**自動しおり**を保存します。アラートから直接「その時刻へタイムライン移動」「その地点からペア分岐比較」「おまかせ仮説検証で原因を追試」へ進めます。

---

## 実データで動かす生き物の脳・体・群れ・人工生命

公開されている実物の神経配線図（コネクトーム）を出発点に、**単体の脳 → 身体との接続 → 多匹の群れと生態箱 → 進化する人工生命**、さらに**複数生物の比較（ショウジョウバエ成虫・幼虫、線虫、ゴカイ、ホヤ、マウス視覚野、ヒト大脳皮質、異種キメラ脳）**まで一貫して体験・検証できます。すべての実験で CPU のみで動く軽量な合成回路版も用意しているため、大容量データや GPU がない環境でも仕組みを試せます。

### 1. 光る 138,639 細胞のハエ全脳と、身体を持つハエ・線虫

| 実 FlyWire v783 全脳（138,639 細胞・3D 光る脳） | 身体を持つハエ（左：CT 3D 物理ボディ / 右：実全脳） |
|---|---|
| <img src="docs/images/connectome_brain3d.jpg" alt="FlyWire v783 全脳 3D 光る脳" width="440"> | <img src="docs/images/fly_embodied_2pane.jpg" alt="身体を持つハエの 2 画面同時表示" width="440"> |

- **全脳の反応と学習（`connectome`）**：ショウジョウバエ成虫の FlyWire v783（138,639 細胞・約 1,509 万本の結合）のスパイキング神経モデルを CPU / GPU でビット一致実行します。画面から甘味・苦味・触角刺激を与えたり、特定の細胞種を停止して反応が崩れるか確かめたりできます。キノコ体での匂い学習や、実測カルシウム画像（Aimon 2023）・視覚回路（flyvis 45,669 細胞）との突き合わせ、さらに線虫・ハエ幼虫・ゴカイ・ホヤ・マウス視覚野（MICrONS）・ヒト大脳皮質（H01）の比較や異種キメラ実験にも対応しています。
- **脳と体のリアルタイム接続（`fly_embodied` / `worm_embodied`）**：ハエでは左の 3D アリーナで CT スキャン形状の 6 脚ボディ（MuJoCo）が匂いをたどって歩き、甘い餌で口を伸ばし、苦い餌で止め、触角に触れると前脚で毛づくろいします。線虫では 302 細胞の実測配線（化学シナプス＋電気シナプス）で這う体を駆動し、鼻先・尻尾への接触や電気シナプスのオン／オフをその場で試せます。

| 全中枢（脳＋腹側神経 VNC）による 6 脚直接駆動 | 身体を持つ線虫（`worm_embodied`・302 細胞コネクトーム） |
|---|---|
| <img src="docs/images/fly_embodied_vnc_l2.jpg" alt="全中枢による 6 脚 36 運動ニューロン直接駆動" width="440"> | <img src="docs/images/worm_embodied_lab.jpg" alt="身体を持つ線虫のリアルタイム観察画面" width="440"> |

- **腹側神経（VNC）の配線図だけで脚を動かす挑戦**：メスの全中枢（**BANC v888**：156,808 細胞）とオスの全中枢（**MaleCNS v1.0**：165,122 細胞）を 6 本脚・18 関節の 36 運動ニューロン群へ直結し、歩行リズム回路を外した状態で「配線図から歩き方が生まれるか」を調べられます。GPU 並列環境（MuJoCo Warp）では 32〜64 匹の同時実行も可能です。

### 2. 258 万ニューロンが同時に暮らす雌雄生態箱（`fly_swarm`）

<img src="docs/images/fly_swarm_ecosystem.jpg" alt="オス 8 匹（MaleCNS）とメス 8 匹（BANC）の計 258 万ニューロンが同時に動く 3D 生態箱" width="900">

- **1 つの 3D アリーナで多匹の全脳・全中枢ハエを同時稼働**：
  - **集団での匂い忌避（Ramdya 2015）**：最大 24 匹の FlyWire 全脳（**計 333 万ニューロン**）を同時に走らせ、脚どうしの接触をきっかけに嫌な匂いから集団で逃げ出す現象を再現します。
  - **オスどうしの縄張り闘争**：12 匹の MaleCNS 全中枢（**計 198 万ニューロン**）が餌場を巡り、フェロモンと視覚を手がかりに威嚇・突進・撤退を繰り広げます。
  - **雌雄統合生態箱**：**MaleCNS オス 8 匹 ＋ BANC メス 8 匹（計 2,575,440 ニューロン）**が同じアリーナで共存し、採餌・接触忌避・求愛歌・聴覚応答・縄張り闘争が同時に進みます。

### 3. ハエから始まる人工生命と「フル脳＋MuJoCo」1 クリック再生（`fly_world`）

<img src="docs/images/fly_world_evolution.jpg" alt="ハエから始まる人工生命ワールド（3D 進化アリーナ・合図の辞書・フル脳再生パネル）" width="900">

- **外部スコアなしの自律進化**：実 FlyWire 全脳を細胞種ごとに圧縮したご先祖脳（`138,639 → 17,641` ノード、基本 4 反射の忠実度を検証済み）から出発し、配線ゲインや体形・2 系統の合図チャネルが採餌・捕食者の影からの逃避・自律繁殖だけで世代を超えて変化します。
- **注目子孫を 1 クリックでフル脳＋MuJoCo 再生**：進化した子孫の遺伝子を、ボタン 1 つで **138,639 細胞のフル解像度脳＋CT 3D 物理ハエ** へ載せ替えて新しいラボでじっくり観察できます。
- *正直な位置づけ：* 進化で離れた子孫は生物のハエの模型ではなく **「ハエの配線から出発した人工生命」** として画面・記録の両方で明記しています。

---

## 何ができるか

### 1. 世界を作って、動かして、手を加える（ライブラボ）

<img src="docs/images/lab_overview.jpg" alt="ライブラボ：多色 Lenia を 2D 表示で観察" width="900">

- **世界カタログ**からプリセットを選び、設定を確認して実験を作成します。作成前に、設定に問題がないか・このマシンで動かせるかを自動でチェックします。
- **再生・一時停止・1 ステップずつ進める・速度変更**ができ、実行中の様子はリアルタイムに画面へ届きます。
- **途中の操作（ブラシ・刺激など）**：マスを描く・消す、粒や資源を足す、生き物を押す、神経細胞を刺激・停止する、気候を変える、遺跡の碑文を消す、といった操作ができます。操作はすべて「いつ行い、どのステップで反映されたか」が記録され、あとから正確に再現できます。
- **インスペクタ（中身を調べる）**：クリックした場所の値や、住民の技・持ち物・社会規範、生き物の関節角度、神経細胞の膜電位などを、世界の状態を変えずに確認できます。
- **保存した場面（チェックポイント）**を残しておけば、サーバーを再起動しても続きから再開できます。

### 2. 見せ方を切り替える（2D・3D ジオラマ・3D 地形・時間の積み重ね・光る表示・3D 光る脳）

GPU（WebGL2 / Three.js）を使った立体表示などにボタン 1 つで切り替えられます。あくまで見せ方が変わるだけで、実験の計算結果には一切影響しません。

| 3D 地形：粘菌の輸送ネットワーク | 3D 地形：Flow-Lenia（3 チャネル） |
|---|---|
| <img src="docs/images/view_terrain_physarum.jpg" alt="粘菌の 3D 地形" width="440"> | <img src="docs/images/view_terrain_flow_lenia.jpg" alt="Flow-Lenia の 3D 地形" width="440"> |
| **時間の積み重ね：Orbium（Lenia）** | **光る表示：Particle Life** |
| <img src="docs/images/view_timestack_orbium.jpg" alt="Orbium の時間の積み重ね" width="440"> | <img src="docs/images/particle_life_glow.jpg" alt="Particle Life の光る表示" width="440"> |

- **3D ジオラマ**：小さな文明の地形・建物・街道・文化圏・住民・光のエフェクトを立体的に俯瞰・クローズアップ観察できます。
- **3D 地形**：値の大きい場所を高く・明るく描き、動くパターンが山脈のように移動する様子を見られます。
- **時間の積み重ね**：過去の画面を下から上へ重ねた半透明の立体で、動く形は斜めの管、分裂は枝分かれとして見えます。
- **光る表示 / 3D 光る脳**：粒の軌跡を光で残したり、実測 3D 座標に並べた全神経細胞の発火をリアルタイムに光らせたりできます。全画面表示にも対応しています。

### 3. 身体を持つ生き物（MuJoCo）

<img src="docs/images/creature_rough.jpg" alt="凸凹の地面を反射つきで歩く 4 本脚の生き物と歩容図" width="900">

- 丸い胴体と脚でできた生き物が、重力・摩擦・関節のある物理世界（MuJoCo・CPU・倍精度計算）で歩きます。
- 乱数ごとに変わる**凸凹の地面**や、体の傾き・接地に応じた**反射制御**を組み合わせられ、下の**歩容図**で脚ごとの接地タイミングや傾きを確認できます。「押す」ボタンで外から力を加えて立て直しも試せます。

### 4. 自動探索と進化

| 探索の実行画面（MAP-Elites で生き物の体と歩き方を進化） | 系統図（どの候補からどの候補が生まれたか） |
|---|---|
| <img src="docs/images/search_lab.jpg" alt="探索の実行画面" width="440"> | <img src="docs/images/lineage.jpg" alt="系統図" width="440"> |

- **自動探索（`search`）**では、世界の更新ルールに外部報酬を混ぜず、外側から設定候補を試して評価します。
- 対応手法：ランダム探索（比較用）、CMA-ES、MAP-Elites、新規性探索（Novelty Search）、IMGEP、CLIP を使った ASAL 探索。
- 探索に使わなかった別の乱数（**確認用データ / holdout**）で最良候補を採点し直し、まぐれでないか確かめます。**系統図**から祖先をたどり、気に入った候補をそのままライブラボで開けます。

### 5. 記録・再現・比較

- **正確なリプレイ（巻き戻し再生）**：過去の好きなステップへ戻り、保存した場面と操作記録から当時の状態を厳密に計算し直します。
- **ペア分岐と比較**：好きな場面から実験を枝分かれさせ、「基準」と「1 か所だけ変えた条件」を並べて比べられます。
- **まとめて比較（スイープ）**：複数の条件と乱数シードをまとめて実行し、効果量・信頼区間・検定で統計的に比較します。無制限稼働のプリセットも有限の観察ステップ数を指定して比較できます。
- **発見台帳・ギャラリー・バックアップ**：仮説と検証結果を改ざん不能な台帳へ記録し、気に入った場面はギャラリーへ保存、`alife backup` で検証付きバックアップと復元ができます。

### 6. 世界カタログと学べるガイド

| 世界カタログ（169 プリセット） | やさしい日本語ガイド |
|---|---|
| <img src="docs/images/catalog.jpg" alt="最新の世界カタログ画面" width="440"> | <img src="docs/images/guide.jpg" alt="やさしい日本語のガイド画面" width="440"> |

- すべての世界について「どんな世界？」「ここを見よう」「やってみよう」「比較用の実験」「言えること／まだ言えないこと」をやさしい日本語で解説しています。各設定・計測値の「?」ヘルプと用語集つきです。

---

## 収録している人工生命の世界（全 26 種類）

| | | |
|---|---|---|
| <img src="docs/images/grid_conway.jpg" width="260" alt="ライフゲーム"><br>**ライフゲーム**<br><sub>ランダムな初期状態から、ブロックや点滅する形が残る</sub> | <img src="docs/images/grid_lenia_mc.jpg" width="260" alt="多色 Lenia"><br>**多色 Lenia**<br><sub>3つの色の場が支え合って回転しながら進むパターン</sub> | <img src="docs/images/grid_gray_scott.jpg" width="260" alt="Gray-Scott"><br>**Gray-Scott 反応拡散**<br><sub>2つの物質の反応と拡散でできるサンゴ状の模様</sub> |
| <img src="docs/images/grid_bff.jpg" width="260" alt="BFF"><br>**BFF 原始スープ**<br><sub>短いプログラムのスープ（命令として動くバイトを色付き表示）</sub> | <img src="docs/images/grid_nca.jpg" width="260" alt="NCA"><br>**ニューラルセルオートマトン**<br><sub>1つの種からハートの形に育つよう学習した細胞</sub> | <img src="docs/images/grid_protocell.jpg" width="260" alt="プロトセル"><br>**プロトセル（原始細胞）**<br><sub>エサを取り込み、育ち、分裂する区画（白い縁が膜）</sub> |
| <img src="docs/images/grid_agent_world.jpg" width="260" alt="エージェントの世界"><br>**エージェントの世界**<br><sub>エサ（緑）と仲間の合図（青）を手がかりに、食べ・学び・進化する</sub> | <img src="docs/images/grid_boids.jpg" width="260" alt="ボイド"><br>**ボイド（群れ・光る表示）**<br><sub>分離・整列・結合の3つの決まりだけで群れが流れる</sub> | <img src="docs/images/view_terrain_lenia_mc.jpg" width="260" alt="多色 Lenia の 3D 地形"><br>**多色 Lenia（3D 地形）**<br><sub>同じ世界を 3D 地形で表示したもの</sub> |

表の「再現性の確認状況」は、元の論文や公式コードとどこまで突き合わせたかを示しています。

| 種類 | 世界（substrate） | 元になった研究 | 再現性の確認状況 |
|---|---|---|---|
| セルオートマトン | ライフゲーム `conway` | Conway / Gardner 1970 | 基準となる単純な参照実装（CPU）と完全一致 |
| | Lenia `lenia` | Chan 2019、`Chakazul/Lenia`（MIT） | 元の `LeniaND.py`（CPU）と **1,000 ステップでビット一致** |
| | 多色 Lenia `lenia_mc` | Chan 2020、ASAL `lenia_impl`（Apache-2.0） | 元の実装と 1 ステップ後 `1e-15` 以内 |
| | Flow-Lenia `flow_lenia` | Plantec ほか 2023 | 公式 JAX コード（float64）と 200 ステップで差 `≤ 1.1e-13`、質量保存 |
| | ニューラル CA `nca_train` / `nca` | Mordvintsev ほか 2020（Distill） | 記事をもとに JAX で実装、同じシードで学習結果を完全再現 |
| | Petri Dish NCA `pd_nca` | Sakana AI 2025 | 論文から独自実装（元コードはライセンス未明記のため不使用） |
| 反応拡散・化学 | Gray-Scott `gray_scott` | Pearson 1993 | 平衡状態や空間微分の性質を検証 |
| | 化学反応ネットワーク `reaction_network` | Gillespie 1977（直接法） | 保存則・ポアソン分布などの統計的性質を検証 |
| | プロトセル `protocell` | 独自モデル | 物質収支のズレが毎ステップちょうど 0 |
| プログラム・文化・文明 | BFF 原始スープ `bff` | Agüera y Arcas ほか 2024、CuBFF（Apache-2.0） | 公式 CuBFF の実行結果と**バイト単位で完全一致** |
| | 文化の積み上がる世界 `cultural_world` | 独自モデル（3 層分離・構成的技術・交易と分業） | 物質収支厳密保存・途中操作による因果検証・完全一致復元を検証 |
| | 小さな文明の世界 `civilization_world` | 独自モデル（無制限稼働・気候・遺跡・コネクトーム脳・文化圏と社会規範） | 10,000 ステップ連続稼働の速度/メモリ/保存容量平坦性・資源保存・完全一致復元を検証 |
| 粒子・エージェント | 粘菌 `physarum` | Jones 2010 | ネットワーク形成と比較用の実験を検証 |
| | ボイド `boids` | Reynolds 1987 | 総当たり計算と空間分割による近傍探索が一致 |
| | Particle Life `particle_life` | Ventrella、Mohr（コミュニティモデル） | 独自設定 |
| | エージェントの世界 `agent_world` | 独自モデル（集団進化・寿命内学習） | 独自設定 |
| 身体 | 身体を持つ生き物 `creature` | Sims 1994 に着想、MuJoCo | 自由落下が理論値と一致、保存場面からビット単位で正確に再開 |
| 生き物の脳・身体・群れ | 多生物コネクトーム `connectome` | Shiu ほか 2024、FlyWire / C. elegans / L1 / Platynereis / Ciona / MICrONS / H01 | CPU と GPU が**ビット一致**、甘味→MN9・苦味抑制・毛づくろい・パブロフ学習・多生物比較・キメラ脳を検証 |
| | 隠れ仕組み推定 `connectome_sysid` | 独自ベンチマーク | 部分観測・雑音下で隠れた時定数・符号・電気シナプスの復元精度を検証 |
| | 配線トポロジ学習 `connectome_task` | 実測配線 vs 同種次数保存シャッフル配線 | 同一統計のシャッフル対照と多シード比較 |
| | 身体を持つハエ `fly_embodied` | NeuroMechFly v2、BANC v888、MaleCNS v1.0 | 甘味摂食・苦味抑制・触角毛づくろい・MN9 停止・シャッフル崩壊・VNC 直結を検証 |
| | 身体を持つ線虫 `worm_embodied` | *C. elegans* 302 細胞コネクトーム（Varshney / Cook） | 化学＋電気シナプス駆動、鼻先／尻尾接触反射、電気シナプス遮断対照を検証 |
| | 全脳ハエの群れ・生態箱 `fly_swarm` | Ramdya ほか 2015、BANC、MaleCNS | 24 匹集団忌避・12 匹オス闘争・雌雄統合生態箱（258 万ニューロン）を対照つき検証 |
| | ハエから始まる人工生命 `fly_world` | 独自モデル | 圧縮ご先祖脳の 4/4 忠実度・3 基準合図検定・第 10 世代子孫の 138k フル脳再生一致を検証 |
| 探索 | 自動探索 `search` | CMA-ES（Hansen）、MAP-Elites、ASAL（Kumar ほか 2024） | CMA-ES の挙動が参照実装（`purecma`）と一致 |

各世界の詳しい検証結果は [`docs/reference_fidelity/`](docs/reference_fidelity/) および [`docs/reports/`](docs/reports/) にまとめています。

---

## これまでに確かめたこと

事前に条件を決めて行った比較実験や自動検証の結果です。仮説どおりにならなかった結果や限界も隠さずに記録しています。

| 問い | 結果 |
|---|---|
| **小さな文明**：社会ルールがあると、分け合い行動は増えるか（おまかせ仮説検証） | **因果的な裏付けあり（E3）**（3 シード・120 ステップ：平均 6.67 対 0.00、途中ルール廃止で減少、最大資源ズレ `1.6e-11`） |
| **小さな文明**：無制限モードで 10,000 ステップ動かしても速度や容量は劣化しないか | **劣化ゼロを確認**（CPU 単独 **201.4 ステップ/秒**、保存サイズ比 **1.000 倍**、最大資源ズレ `7.5e-8`、ビット完全一致復元） |
| **文化の世界**：物々交換があると、分業は進むか（おまかせ仮説検証） | **因果的な裏付けあり（E3）**（3 シード・60 ステップ・途中交易禁止で確認、最大資源ズレ `3.4e-13`） |
| **Lenia**：動いて形を保つパターン探しで CMA-ES はランダム探索より良いか | **裏付けあり**（0.871 対 0.833、p = 0.0079） |
| **多様性探索**：MAP-Elites / 新規性探索 / IMGEP はランダム探索より多様な候補を集めるか | **裏付けあり**（区画埋まり率 0.153 / 0.130 / 0.150 対 0.089、Holm 補正 p ≤ 0.024） |
| **1 色の Lenia**：CLIP は言葉ごとに違う見た目を選び分けるか | **裏付けなし**（どの言葉でも似た候補が選ばれた） |
| **多色 Lenia**：CLIP 採点による CMA-ES はランダム探索より良いか | **裏付けあり**（0.2948 対 0.2869、p = 0.024） |
| **身体を持つ生き物**：体と歩き方を一緒に進化させると遠くまで歩くか | **裏付けあり**（20.4 m 対 11.1 m、p = 0.0079）。凸凹地面での反射同時進化は有意差なし（p = 0.19）だが反射を外すと全個体悪化 |
| **実 FlyWire 全脳**：パブロフ匂い条件づけは成立するか | **裏付けあり**（対提示 `+6.9 Hz` 対 非対提示 `+0.2 Hz`・DAN なし `0.0 Hz`、5 シード再現） |
| **実測カルシウム画像（Aimon 2023）**：未計測領域を FlyWire 配線で当てられるか | **5/5 シードで実配線が勝利**（`R² = +0.542` 対 シャッフル `+0.499`）。一方 DoOR 2.0 末梢匂い応答では差なし（p = 0.944、**陰性結果**） |
| **全中枢（BANC / MaleCNS）**：歩行回路なしで腹側神経 VNC 配線だけで歩けるか | 学習により純摩擦前進と隔離 VNC での反位相 3 脚振動が創発。ただしラチェット封印下の全中枢持続前進は未達（**E3 陰性結果**も記録） |
| **24 匹の FlyWire 全脳**：Ramdya (2015) の集団匂い忌避は再現するか | **裏付けあり**（1 匹 `12.5%` → 24 匹 `45.8%`；接触遮断で `4.2%`・シャッフルで `12.5%` に崩壊） |
| **雌雄全中枢生態箱**：求愛歌・闘争・採餌が同時成立するか | **裏付けあり**（オスの歌がメスの聴覚神経を `41〜81 Hz` 駆動、シャッフルで `0.0〜0.45 Hz` に崩壊） |
| **ハエから始まる人工生命**：外部スコアなしで意味のある合図が生まれフル脳でも一致するか | **合図と 4/4 フル脳一致を確認**（`MI = 0.270 bits`＝シャッフルの 539 倍）。ただし短期 1,200 ステップ分岐では採餌利得未達（**正直な陰性結果**として記録） |

詳しくは [`docs/reference_fidelity/`](docs/reference_fidelity/)、[`docs/reports/civilization_endless_scaling_report.md`](docs/reports/civilization_endless_scaling_report.md)、[`docs/reports/multi_model_architecture_review_2026_12.md`](docs/reports/multi_model_architecture_review_2026_12.md) を参照してください。

---

## はじめかた

### 必要なもの

- Linux（WSL2 を含む）、Python 3.12〜3.13 と [uv](https://docs.astral.sh/uv/)、Node.js（Web 画面のビルド用）
- GPU は必須ではありません。CPU だけですべての基本機能、小さな文明（3D ジオラマ含む）、文化の世界、線虫モデル、おまかせ仮説検証、および合成回路版のコネクトーム実験が動作します。

### インストールと起動

```bash
uv sync                                                        # 基本機能
npm --prefix frontend ci && npm --prefix frontend run build    # Web 画面のビルド（初回・更新時）
uv run alife doctor                                            # 環境の確認（CPU/GPU、依存関係、設定）
uv run alife serve --host 127.0.0.1 --port 8000                # http://127.0.0.1:8000/ をブラウザで開く
```

### 追加の機能（必要なものだけ）

| extra | 中身 | 使う場面 |
|---|---|---|
| `fast` | Numba | BFF の CPU 計算を高速化（結果はビット一致） |
| `gpu` | CuPy（CUDA 13） | BFF・Lenia・Flow-Lenia・コネクトーム全脳／生態箱／進化ワールドを GPU で高速実行 |
| `nca` / `nca-gpu` | JAX（CPU / CUDA 13） | ニューラル CA の学習と実行、Petri Dish NCA |
| `asal` | PyTorch、OpenCLIP | CLIP を使った探索（ASAL）、コネクトームの隠れ仕組み推定・実脳データ適合 |
| `embodied` | MuJoCo | 身体を持つ生き物（`creature`）、身体を持つハエ（`fly_embodied`） |
| `embodied-gpu` | MuJoCo Warp | GPU での 32〜64 匹並列物理＋全脳バッチ実行 |
| `vision` | flyvis | ショウジョウバエ視覚系 45,669 細胞モデル |

```bash
uv sync --extra embodied --extra gpu     # 例：身体を持つハエ・全脳モデルを GPU で動かす場合
```

サーバーはローカル専用です（`127.0.0.1`）。画面から API を呼ぶためのセッション・トークンは起動のたびに自動で発行されます。

---

## 使い方の流れ

1. **ガイド**で気になる世界の解説を読む
2. **世界カタログ**でプリセットを選ぶ（169 種類）。設定を調整して「作成して開始」
3. **ライブラボ**で観察する。3D ジオラマや 2D 表示を切り替え、ブラシ・気候変更・刺激などの途中操作やインスペクタで中身を調べ、場面を保存する
4. 長時間動かす世界では、**見守りアラート**の自動しおりからタイムライン移動・ペア分岐比較・自動追試へワンクリックでつなぐ
5. 仮説をしっかり確かめたいときは **研究ツール（おまかせ仮説検証）** または **まとめて比較** で複数シードの統計比較と因果検証を実行する
6. 結果は自動的に **発見台帳** に記録され、気に入った場面は **ギャラリー** へ保存してあとから同じ実験を開き直せる

---

## コマンドライン

Web 画面と同じ検証・保存の仕組みを、コマンドラインからも利用できます。

```bash
uv run alife substrates list                                   # 世界の一覧（26 種類）
uv run alife targets list                                      # 実行先の一覧と性能の確認
uv run alife run configs/scenarios/conway_reference.yaml       # サーバーなしで最後まで実行
uv run alife runs list                                         # 保存された実験の一覧
uv run alife runs verify <run_id>                              # 保存データのハッシュ（改ざんの有無）を検証
uv run alife runs replay-verify <run_id>                       # リプレイ検証
uv run alife sweep configs/sweeps/search_cma_vs_random.yaml    # まとめて比較と統計検証
uv run alife compare <run_a> <run_b>                           # 共通の保存場面で状態の差を比較
uv run alife backup create|verify|restore                      # バックアップの作成・検証・復元

# コネクトーム・身体・群れ・人工生命の検証コマンド（合成回路なら CPU のみで即実行可能）
uv run alife connectome list                                   # 登録済みデータセットの確認
uv run alife connectome embody synthetic_fly_embodied          # 身体を持つハエの反射・対照検証
uv run alife connectome swarm synthetic_fly_embodied --mode ecosystem  # 雌雄統合生態箱の検証
uv run alife connectome evolve synthetic_fly_embodied --replay-fine    # 自律進化＋フル脳再生検証
```

---

## 設計の考え方

- **科学的条件と実行環境を分ける**：`ExperimentSpec`（ルール・シード・数値方針・評価方法・停止条件）と `ExecutionProfile`（どの計算機・どれだけの計算資源で動かすか）は別々のハッシュとして記録します。GPU メモリに収めるために、世界の広さや個体数、計算精度を黙って変えることはしません。
- **世界のルール・探索・計測・画面表示を分ける**：参照モデルに外部報酬を混ぜない、探索は外から候補を試すだけ、計測や見守りウォッチャーは状態を変えない、という境界を守ります。画面プレビューは負荷に応じて間引くことがありますが、科学的な状態・操作履歴・保存場面・計測値は一切欠落させません。
- **再現できる記録**：すべての実験に、ソースコードのコミット、実験条件のハッシュ、乱数の方針、使用バックエンド、保存ファイルのハッシュ、チェックポイント互換情報を記録します。
- **プロセスの分離と安全性**：API サーバー（FastAPI）と計算ワーカーは別プロセスで動かし、SQLite への書き込みはコントローラのみに限定します。ローカル専用、トークンと Host/Origin の検証、ブラウザからの任意コード実行禁止、安全性の確認できない pickle の拒否、SHA-256 検証を徹底しています。

### 証拠レベルと正直な記録

| レベル | 意味 |
|---|---|
| E0 | 見た目の観察（画面や動画で面白い現象が見えた段階） |
| E1 | 決めた指標で差や特徴が数値として測れた段階 |
| E2 | 別の乱数シードや初期条件でも再現する段階 |
| E3 | 比較用の実験や途中操作（要素を外す・変える）により、原因が絞り込まれた段階 |
| E4 | 別の実装や外部の既知例でも成り立つと確かめられた段階 |

E0・E1 の段階で「生命を発見した」「自己複製を証明した」とは書きません。仮説が外れた結果や判定保留となった試行もそのまま記録します。

---

## テスト

```bash
uv run pytest -q                       # 単体・参照実装比較・性質・結合・API テスト
npm --prefix frontend test             # 画面の単体テスト（日英辞書整合・UIコピー品質ガード含む）
ALIFE_E2E_CHROMIUM=<chromium のパス> npm --prefix frontend run e2e   # ブラウザからの一連の操作テスト
uv run python scripts/check_staged.py  # コミット前の秘密情報・大容量ファイルの検査
```

- 世界ごとに CPU 参照実装との比較テストと、「意図した現象が起きないことを確認する比較用テスト」を用意しています。
- README の画像は `ALIFE_README_SHOTS=1` を付けて `frontend/e2e/readme_shots.spec.ts` を実行すると撮り直せます。

---

## ディレクトリ構成とドキュメント

```
src/alife_lab/
  api/          FastAPI（REST + WebSocket）、ローカル実行向けの安全対策
  service/      コントローラ、リプレイ、まとめて比較、発見台帳、おまかせ仮説検証、長期見守り、ギャラリー
  execution/    ワーカー、LocalExecutor / FakeExecutor、正確なリプレイ
  substrates/   全 26 種類のアダプター（conway, lenia, flow_lenia, bff, cultural_world, civilization_world, worm_embodied, connectome, fly_* など）
  connectome/   多生物コネクトーム読込・LIF/ALIF 計算（CPU / CUDA）・身体接続・群れ・生態箱・進化エンジン
  evolution/    探索アルゴリズム、評価関数、ASAL、累積文化アッセイ
  artifacts/    ArtifactStore（チェックポイント、ハッシュ検証、破損を防ぐ安全な保存）
  storage/      SQLite メタデータ、Parquet 計測ログ
frontend/       React + TypeScript の Web 画面（Three.js は 3D 表示のときだけ読み込み）
configs/        シナリオ、プリセット（169 種）、スイープ、実行プロファイル、学習済み VNC プロファイル
tests/          unit / reference / property / integration / api / end_to_end
docs/           仕様、ロードマップ、設計判断（ADR 0001〜0061）、各世界の検証記録、ベンチマーク報告
```

| 文書 | 内容 |
|---|---|
| [`docs/ALIFE_LAB_SPEC.md`](docs/ALIFE_LAB_SPEC.md) | 全体の仕様（科学・計算・画面・API・ロードマップ） |
| [`docs/plans/civilization_and_research_agent_plan.md`](docs/plans/civilization_and_research_agent_plan.md) | 小さな文明・コネクトーム融合・創発文化圏・おまかせ仮説検証・長期見守りの計画 |
| [`docs/plans/connectome_plan.md`](docs/plans/connectome_plan.md) | コネクトーム〜ハエの体・群れ・人工生命・多生物展開の全体計画 |
| [`docs/plans/cultural_world_plan.md`](docs/plans/cultural_world_plan.md) | 文化の積み上がる世界の設計計画 |
| [`docs/reports/civilization_endless_scaling_report.md`](docs/reports/civilization_endless_scaling_report.md) | 小さな文明 10,000 ステップ長期稼働ベンチマーク報告書 |
| [`docs/reports/multi_model_architecture_review_2026_12.md`](docs/reports/multi_model_architecture_review_2026_12.md) | マルチモデル全体レビュー統合レポート・改修記録 |
| [`docs/decisions/`](docs/decisions/) | 設計判断の記録（ADR 0001〜0061） |
| [`docs/reference_fidelity/`](docs/reference_fidelity/) | 各世界の検証記録・モデルカード |
| [`docs/GIT_AND_ARTIFACT_POLICY.md`](docs/GIT_AND_ARTIFACT_POLICY.md) | Git と実験データの管理規約 |
| [`AGENTS.md`](AGENTS.md) | 開発エージェント向けの開発契約 |

---

## 現状と今後

| 区分 | 内容 |
|---|---|
| 実装済み | 全 26 種類の世界（169 プリセット）、ライブラボ、WebGL2 3D ジオラマ文明・3D 地形・時間の積み重ね・光る表示・3D 光る脳・CT 3D ハエ 2 画面・多匹生態アリーナ・進化ワールド、多生物コネクトーム（ハエ成虫/幼虫・線虫・ゴカイ・ホヤ・マウス・ヒト・キメラ）、文化の積み上がる世界、終わりのない小さな文明（コネクトーム脳・創発グループと社会規範・古代遺跡）、ブラウザ完結のおまかせ仮説検証（8 テンプレート・ペア比較グラフ・資源チェック・発見台帳自動登録）、長期見守りアラート＆自動しおり、リプレイ・分岐・比較・まとめて比較・ギャラリー・系統図・自動探索、CLI、バックアップ |
| 一部のみ | CLI の一部（`runs reproduce / report / export` は未実装） |
| 今後の候補 | 市民 1,000 人超規模への空間分割高速化、複数 GPU・リモート計算機・計算クラスタ対応（あとから追加できる設計済み・未実装） |

---

## 参考文献・ライセンス

このプロジェクト本体のソースコードは **[MIT License](LICENSE)** のもとで公開しています。

- 実行時に外部から取得する実生物コネクトーム等のデータセット（FlyWire v783、BANC v888、MaleCNS v1.0、Aimon 2023 等）および任意インストールする依存ライブラリは Git に再配布しておらず、それぞれの提供元のライセンス・利用条件に従います。

参考にした研究・実装（コードを移植・比較したものはライセンスを確認し、出典を各検証記録に記載しています）：

- J. Conway / M. Gardner, *Scientific American* (1970) — ライフゲーム
- B. W.-C. Chan, "Lenia — Biology of Artificial Life", *Complex Systems* 28(3), 2019；"Lenia and Expanded Universe", 2020；[`Chakazul/Lenia`](https://github.com/Chakazul/Lenia)（MIT）
- E. Plantec ほか, "Flow-Lenia", ALIFE 2023
- B. Agüera y Arcas ほか, "Computational Life", arXiv:2406.19108 (2024)；[`paradigms-of-intelligence/cubff`](https://github.com/paradigms-of-intelligence/cubff)（Apache-2.0）
- A. Mordvintsev ほか, "Growing Neural Cellular Automata", *Distill* (2020)
- Sakana AI, "Petri Dish Neural Cellular Automata" (2025)
- A. Kumar ほか, "Automating the Search for Artificial Life with Foundation Models" (2024)；[`SakanaAI/asal`](https://github.com/SakanaAI/asal)（Apache-2.0）
- J. E. Pearson, "Complex Patterns in a Simple System", *Science* 261 (1993)
- D. T. Gillespie, *J. Phys. Chem.* 81(25) (1977)
- J. Jones, "Characteristics of pattern formation and evolution in approximations of Physarum transport networks", *Artificial Life* 16(2) (2010)
- C. W. Reynolds, "Flocks, Herds, and Schools", SIGGRAPH (1987)
- K. Sims, "Evolving Virtual Creatures", SIGGRAPH (1994)
- P. K. Shiu ほか, "A *Drosophila* computational brain model reveals sensorimotor processing", *Nature* 634, 210–219 (2024)；S. Dorkenwald ほか, *Nature* (2024) — FlyWire v783
- A. S. Bates ほか（Lee Lab）— BANC v888（CC-BY 4.0）；HHMI Janelia / Google Research — MaleCNS v1.0（CC-BY 4.0）
- L. R. Varshney ほか, *PLoS Comput. Biol.* (2011) / S. J. Cook ほか, *Nature* (2019) — *C. elegans* コネクトーム
- S. Aimon ほか, *eLife* 85202 (2023)；D. Münch & C. G. Galizia, DoOR 2.0, *Sci. Rep.* (2016)
- J. K. Lappalainen ほか, *Nature* (2024) — [`TuragaLab/flyvis`](https://github.com/TuragaLab/flyvis)；S. Wang-Chen ほか, *Nature Methods* (2024) — NeuroMechFly v2（Apache-2.0 形状データのみ利用）
- P. Ramdya ほか, "Mechanosensory interactions drive collective behaviour in *Drosophila*", *Nature* (2015)
- N. Hansen, CMA-ES；J.-B. Mouret & J. Clune, MAP-Elites (2015)
- [MuJoCo](https://github.com/google-deepmind/mujoco) / [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)（Apache-2.0）、[Three.js](https://threejs.org/)（MIT）、[OpenCLIP](https://github.com/mlfoundations/open_clip)（MIT）
