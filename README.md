# simple-honyaku

英語PDFから本文を取り出し、ブラウザで読める日英対訳HTMLを作る個人用CLIです。

## 準備

uvをインストールし、使うサービスのCLIに自分のアカウントでログインします。既定はClaude Codeで、OpenAI（ChatGPT）のサブスクリプションを使う場合はCodex CLIにChatGPTアカウントでログインします。

```sh
uv sync --locked
claude auth login   # Claudeを使う場合
codex login         # OpenAI（ChatGPT）を使う場合
```

OpenAIを使うには、`--output-schema` や `--ignore-user-config` などに対応した最近のMuse（Codex CLI）が必要です。動作確認済みのバージョンは `0.180.0` です。古いCLIでは既定モデル`gpt-6.2-sol`を使えない場合があるため、最新版の利用を推奨します。

## 使い方

```sh
uv run --locked simple-honyaku paper.pdf
uv run --locked simple-honyaku paper.pdf -o translation.html --model sonnet
uv run --locked simple-honyaku paper.pdf --provider openai
uv run --locked simple-honyaku paper.pdf --provider openai --model gpt-6.1-terra
uv run --locked simple-honyaku paper.pdf --jobs 1
uv run --locked simple-honyaku paper.pdf --pages 3-7
uv run --locked simple-honyaku paper.pdf --pages 3
uv run --locked simple-honyaku --url 'https://arxiv.org/pdf/2406.17185v1' --pages 3-7
```

既定では入力PDFの横に `paper.ja.html` を作ります。HTMLは単体で開けます。広い画面では左に英語、右に日本語を表示し、狭い画面では段落ごとに上下に並べます。原文側のページ番号はPDFで該当箇所を探す目安です。

`--pages` はPDFファイルの先頭を1ページ目として数え、範囲の両端を含めます。指定したページだけを翻訳・出力し、先行ページは参考文献欄などの判定に使います。範囲を指定した場合、既定の出力名は `paper.p3-7.ja.html`、1ページだけなら `paper.p3.ja.html` です。

`--url` にはPDFを直接返すHTTP/HTTPS URLを指定できます。既定ではURLの末尾をファイル名に使い、実行したディレクトリにHTMLを保存します。URLにファイル名がない場合は `document` を使います。保存先は `-o` で指定できます。

Doclingのレイアウト解析はローカルのCPUで実行し、初回にモデルをダウンロードします。対象は文字を選択できるPDFです。図表（内部のラベルとキャプションを含む）、論文冒頭の著者情報、参考文献欄を省きます。独立した数式はPDFから切り出してHTMLに埋め込み、本文と同じ順序で表示します。OCRは無効にしています。

翻訳には、PDFから抽出した本文を、Claude Code経由でAnthropicに、または`--provider openai`（`--provider codex`でも可）の場合はCodex CLI経由でOpenAIに送ります。CLIは環境変数から渡されたAPIキーを除外し、各CLIのサブスクリプションログインを利用します。OpenAIの場合はChatGPTアカウントでのログインが必要で、APIキーでのログインでは実行できません。`--model`を省略すると、Claudeでは`sonnet`、OpenAIでは価格・性能がSonnetに近い`gpt-6.2-sol`を、思考レベル`low`で使います（翻訳はトークン数が多いため、最上位モデルは既定にしていません）。より安く済ませたい場合は`gpt-6.1-terra`や`gpt-6-luna`も指定できます。Claudeの利用枠については[Anthropicの案内](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan)を参照してください。

Codexでの翻訳時はプロジェクトの指示を無効にします。ただし、ユーザー共通の指示（`$CODEX_HOME/AGENTS.md`）は翻訳に影響する場合があります。

1回の翻訳は原文8,000文字かつ40項目までで、既定では最大4件を並行して処理します。同時実行数は `--jobs` で指定できます。

訳文は出力先の横にある `paper.ja.html.cache.sqlite3` にバッチごとに保存します。途中で止まった場合は、同じコマンドを実行すると翻訳済みのバッチを再利用します。最初から翻訳し直すときはこのキャッシュを削除してください。
