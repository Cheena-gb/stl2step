# stl2step

CAD由来のSTLを読み込み、STEPソリッドを作るツールです。「面を保ってSTEP出力」は、隣り合う同一平面を統合し、曲面部分をSTLの分割に沿った平面群として出力します。直方体には、選択した基準面から6面の箱を再構成する専用モードもあります。

[Egoist62・Unicell42の上下ケースのSTEP（4件、ZIP）](examples/case-step-mm.zip) は、リポジトリ直下のSTLの単位をmmとして生成しました。Unicell42の上ケースのみ微小な開口を修復しています。修復と検証の記録は [進捗台帳](docs/PROGRESS.md) にあります。

## Windows 11での起動

64ビット版Python 3.12を用意し、リポジトリ直下のPowerShellで実行します。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m stl2step
```

1. 「STLを開く」でファイルと元データの長さ単位（mm／inch）を指定します。
2. ケースなどの部品には「面を保ってSTEP出力」を選びます。基準面の指定は不要です。対象は1個の連結した閉じた殻です。開口や辺の共有異常を検出した場合は、コピー上で局所修復を試すかを選択できます。閉じたソリッドとして読み戻し、体積・座標範囲を照合してから保存します。
3. 直方体の専用モードでは、面積順のリストまたは3D表示の右クリックで面片を選び、「基準面に指定」→「直方体をSTEP出力」を選びます。リストの上位割合を100%にすると全ての面片が表示されます。

## 作業の保存と再開

「ファイル」→「プロジェクトを保存」（Ctrl+S）でJSONを保存し、「プロジェクトを開く」で再開します。入力単位、確定した基準面、リストの絞り込み、基準面の変更履歴を復元します。基準面の変更はCtrl+Zで取り消し、Ctrl+YまたはCtrl+Shift+Zでやり直せます。表示条件の変更はUndo履歴に入りません。

JSONは元のSTLを相対パスで参照します。別のフォルダやPCへ移す際は両方を同じ位置関係で移動してください。開くときにSTLのSHA-256を照合し、別のSTLへ選択を誤って適用するのを防ぎます。

## コマンドラインでケースを変換する

```powershell
.\.venv\Scripts\python.exe -m stl2step.convert Egoist62-top-case.stl egoist.step --unit mm
.\.venv\Scripts\python.exe -m stl2step.convert Unicell42-top-case.stl unicell.step --unit mm --repair-small
```

入力単位は `mm` または `inch`、出力単位はmmです。出力には新しいファイル名を指定します。`--repair-small` は重複面の除去、小さい余分な面の除去、直径0.5 mm以内の三角形・四角形の開口の補完を許可します。穴を残したい部品では、修復を選ぶ前にメッシュを確認してください。

## 開発時の確認

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

初期検証はLinux・Python 3.12で実施しました。Windows用wheelの解決は確認済みで、Windows 11での3D表示・マウス選択は確認待ちです。次の作業と検証記録は [開発計画](docs/IMPLEMENTATION_PLAN.md) と [進捗台帳](docs/PROGRESS.md) にあります。
