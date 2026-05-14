# 数据目录（本地自用）

本仓库**不附带**任何实测测井数据。请在你自己的机器上：

1. 将训练井、测试井、外推井的 CSV 放到本目录（或任意路径）。
2. 在 `configs/ddgntoc.json` 中把 `well_a`、`well_b`、`well_c` 改成**你的文件路径**（默认占位文件名：`train_well.csv`、`test_well.csv`、`external_well.csv` 仅为示例名，不含真实井号）。

**勿将** `.csv` 提交到公开 Git 远程：`.gitignore` 已忽略 `data/` 下所有 CSV。
