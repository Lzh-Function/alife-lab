# Git・データ・実験成果物の管理規約

## 目的と原則

Git はソースコード・実験プロトコル・設定ファイルの履歴を追うための仕組みであり、実験のたびに増え続ける状態ファイル・動画・モデル重み・イベント時系列の保管庫ではありません。研究の再現性は、Git のコミット履歴・実験マニフェスト・独立した ArtifactStore の対応関係によって保ちます。

| 対象 | 管理先 | 代表例 |
|---|---|---|
| ソースコード・仕様書・Web GUI・スキーマ・テスト | Git | `.py`, `.ts`, `.tsx`, `.md`, マイグレーション, CI |
| 実験条件・プリセット・実行プロファイル・依存ロック | Git | YAML, `uv.lock`, `package-lock.json` |
| 小さな固定リファレンスデータ・権利確認済みの静的素材 | Git（サイズを確認） | 基準 JSON / PNG |
| 再利用する大型の固定データセット・学習済み重み | DVC / データレジストリ + 外部保存先 | 整理済みデータセット, ベンチマーク, 基準チェックポイント |
| チェックポイント、Zarr / Parquet、大規模ログ・動画・系統履歴 | ArtifactStore | 実行ごとの数値状態, MP4 |
| 稼働中の DB・WAL、コンパイルキャッシュ、一時ファイル | ローカル実行環境 | `.alife/`, キャッシュ, tmp |
| トークン、秘密鍵、資格情報、署名付き URL | OS の秘密情報管理 | `.env`, SSH 鍵, リモートトークン |

## 必須ルール

1. 各実験（1 run）に永続的な `run_id` を割り当て、`git_commit`, `git_dirty`, `source_digest`, `spec_digest`, `execution_digest`, `seed`, `backend`, `input_digests`, `artifact_checksums`, `target_capabilities` を記録します。
2. 科学条件の正本である `ExperimentSpec` と、計算資源や配置の正本である `ExecutionProfile` は、別々のハッシュとして保存します。大規模環境に合わせて世界の広さや個体数を変えた場合は、別の科学条件・別の実験として扱います。
3. `runs/`, `.alife/`, `data/raw/`, `models/weights/`, `scratch/` などは `.gitignore` に登録し、ログ・動画・チェックポイント・稼働中の SQLite ファイルはコミットしません。
4. DVC は、環境をまたいで共有する不変の大容量研究資産にだけ導入します。Git には DVC ポインタとロックファイルのみを置き、実体は外部ストレージに保存します。個々の実験結果をすべて DVC 管理する必要はありません。
5. Git LFS は、更新頻度が低く少数の大容量配布素材に限って例外的に利用します。ホスティング側の保存・転送課金と容量上限を事前に確認します。
6. ArtifactStore への書き込みは `stage → sha256 verify → atomic finalize → manifest/index publish` の手順を踏み、途中失敗や欠損したファイルを完了扱いしません。
7. 重要なチェックポイントは定期的に独立ストレージへバックアップし、空の環境へ復元できることを試験します。Git のコミットだけでは実験生成物を復元できません。
8. コミット前に `git status --short` と `git diff --cached --stat` を確認し、機密情報や想定外の大容量ファイルが含まれていないか点検します。一度 Git に追跡された機密情報は、あとから `.gitignore` に追加しても保護されません。
9. 外部コード・実装・研究素材・学習済み重みを取り込む際はライセンスと出典を記録し、再配布可能なものだけを同梱します。
10. CI の通常ジョブは CPU のみで完結させます。共有 GPU の self-hosted runner は、未信頼の PR や権限のないユーザーには開放しません。
11. 成果物の削除は、`pinned` 保護・参照チェック・ドライラン・明示的な承認を経て行います。大規模な一括削除を無断で実行しません。
12. 未コミット変更がある作業ツリーから実験を動かした場合は、安全なソーススナップショットのダイジェストを記録します。重要な再現実験はクリーンなコミットから実行することを推奨します。

## 実験マニフェストの最小構成例

```json
{
  "schema_version": 1,
  "run_id": "run_example",
  "source": {"git_commit": "<commit-sha>", "git_dirty": false, "source_sha256": "<sha256>"},
  "science": {"experiment_spec_sha256": "<sha256>", "seed": 42, "numeric_policy": "exact_integer"},
  "execution": {"target_id": "local", "profile_sha256": "<sha256>", "backend": "numpy"},
  "artifacts": [{"kind": "checkpoint", "sha256": "<sha256>", "storage_uri": "artifact://run_example/checkpoints/step_1000.npz"}]
}
```

上記 JSON は論理スキーマの例であり、`<...>` は実際の値に置き換えます。秘密情報や一時的な署名付き URL は保存しません。

## ローカル・研究用 GPU・クラスタ間の移行

- 実行先は `local_interactive`, `remote_compute`, `multi_gpu`, `cluster_batch` のような役割（ロール）で表現し、VRAM 容量や GPU 型番をロール名に埋め込みません。
- リモート実行の前に、環境プローブ・権限・必要なバックエンド・入力ハッシュ・ソースダイジェストを照合します。リモート側で無条件の `git pull main` は行いません。
- メタ情報 DB へ書き込めるのはコントローラのみとし、ワーカーはハートビートや成果物、署名付きメッセージを通じて通信します。成果物はコントローラから認証済み経路で回収します。
- バッチ実行環境ではライブの一時停止ができる前提を置かず、対応する世界では「チェックポイント保存して終了 → 再投入」の仕組みを使います。
- 同じ科学条件を異なるハードウェアへ移行したときは、性質に応じて `bitwise` / `numerically_close` / `statistically_consistent` を選んで一致を確認します。
- 実測していない GPU 高速化倍率・VRAM 余裕・スケジューラ待ち時間・課金見積もりを事実のように表示しません。

## 公式ドキュメント

- GitHub large files: https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github
- GitHub LFS: https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage
- DVC remote storage: https://doc.dvc.org/user-guide/data-management/remote-storage
- Slurm: https://slurm.schedmd.com/sbatch.html
- JAX GPU memory: https://docs.jax.dev/en/latest/gpu_memory_allocation.html
