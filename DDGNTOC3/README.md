# DDGNTOC3 — 主模型代码（公开用精简包）

本目录仅包含论文中的 **DDGNTOC 主网络 + SAC 结构学习 + 测井预处理与评估**，不含基线模型、消融网格、统计检验与作图脚本。

**本仓库不包含数据集。** 测井与 TOC 数据由使用者在本地提供；配置中的路径为占位示例，不涉及真实井名。

## 数据与隐私（公开代码前必读）

| 项 | 说明 |
|----|------|
| **不要上传 `outputs/`** | 运行后会写入预测结果、`tables/preprocess_bundle.json`（含仅用 A 井估计的统计量）等，可能间接反映你的工区信息。`.gitignore` 已忽略整个 `outputs/`。 |
| **不要上传 `data/*.csv`** | 自建数据目录中的 CSV 不应进入公开仓库。`.gitignore` 已忽略 `data/` 下所有 `.csv`（含子目录）。 |
| **Git / 公开配置** | 请保留仓库内的 `configs/ddgntoc.json` 为**通用占位路径**（如 `data/train_well.csv`）；你本地可另建 `configs/local.json`（并加入 `.gitignore`）指向真实路径，或仅在本地修改 `ddgntoc.json` 且**不要提交**含真实井名、绝对路径或工区标识的改动。 |

详见 [`data/README.md`](data/README.md)。

## 运行

```bash
pip install -r requirements.txt
```

将你的 CSV 放到 `data/`（或任意目录），编辑 `configs/ddgntoc.json` 中的 `well_a` / `well_b` / `well_c` 为实际路径后执行：

```bash
python run.py --config configs/ddgntoc.json
```

也可使用仅本地的配置文件，例如：

```bash
python run.py --config configs/local.json
```

（请自行创建 `configs/local.json` 并将其加入 `.gitignore`，以免误提交。）

## 目录结构

| 路径 | 说明 |
|------|------|
| `run.py` | 入口：A 井训练 → B/C 预测与指标 |
| `src/preprocess.py` | 排序、异常、插值、RPCA、归一化（统计仅来自 A 井） |
| `src/rpca.py` | RPCA（ALM / PCP） |
| `src/models/ddgntoc_core.py` | DAG 超网络、算子库、NBF |
| `src/models/ddgntoc.py` | `DDGNTOC` 轨迹前向 |
| `src/models/sac.py` | SAC 策略与 Q 网络 |
| `src/ddgn_trainer.py` | 训练循环、经验回放、论文式 (19) 深度奖励 |
| `src/metrics.py` | R²、RMSE、MAE、MAPE |
| `src/utils.py` | 随机种子、配置加载、状态向量 |

完整实验（基线、图表、表格）见上级目录中的 **`DDGNTOC`** 工程。

## 许可证

见 [LICENSE](LICENSE)（MIT）。
