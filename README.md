# stl2step

CAD由来のSTLを表示し、面片を選んで直方体のSTEPを生成する初期版です。回転・平行移動した箱を元の位置と向きで出力します。現在の変換対象は、向きの揃った三角形で閉じた6面の直方体です。他の形状も面片を表示できます。

## Windows 11での起動

64ビット版Python 3.12を用意し、リポジトリ直下のPowerShellで実行します。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m stl2step
```

1. 「STLを開く」でファイルと元データの長さ単位（mm／inch）を指定します。
2. 面積順のリストまたは3D表示上の右クリックで面片を選び、「基準面に指定」を押します。初期状態では上位30%の面片がリストに出ます。すべて表示するには上位割合を100%にします。
3. 「直方体をSTEP出力」で保存先を選びます。6面の配置と体積が直方体に合う場合にソリッドを生成し、一時ファイルのSTEPを読み戻してから保存します。出力寸法はmmです。

## 開発時の確認

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

初期検証はLinux・Python 3.12で実施しました。Windows用wheelの解決は確認済みで、Windows 11での3D表示・マウス選択は確認待ちです。次の作業と検証記録は [開発計画](docs/IMPLEMENTATION_PLAN.md) と [進捗台帳](docs/PROGRESS.md) にあります。
