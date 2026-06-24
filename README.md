# Finomaly Pattern Miner

基于无监督学习（MiniBatchKMeans 字段值聚类）的清账规则挖掘引擎。
人工审核确认的规则可持续积累，迭代优化。

## 整体流程

```
[新数据] → 挖掘 → 输出结果Excel(含待审核规则)
                     → 人工审核字段级条件 → approved/rejected
                     → 导入到 master_rules.xlsx 持续积累
                     → 下次挖掘自动复用历史规则
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `finomaly_miner.py` | 核心挖掘引擎（ML 聚类 → 零和配对 → 评分） |
| `run_miner.py` | **快捷运行脚本**（自动映射列名、输出结果 Excel） |
| `import_review.py` | 导入人工审核结果到 `master_rules.xlsx` |
| `master_rules.xlsx` | 已确认规则库（持久化累积） |
| `*_result.xlsx` | 每次挖掘输出的结果文件 |

## 使用方式

### 1. 首次挖掘新数据

```bash
python run_miner.py 数据文件.xlsx -o 结果文件.xlsx
```

自动处理常见的列名变体（`Account` → `G/L Account` 等）。

### 2. 人工审核

打开结果 Excel 的 **「待审核规则」** sheet，每条规则按字段拆分。对每个字段条件填写：

| 列 | 填写 |
|------|------|
| `审核状态` | `approved` 或 `rejected` |
| `审核备注` | 可选，说明原因 |

审核示例：

```
规则ID  科目      字段            字段值      审核状态
ML-001 25320000  profit_center   PDF-CB228  approved
ML-001 25320000  trading_partner 00488D     approved
ML-001 25320000  document_type               rejected  ← 空值约束无用
```

### 3. 导入已确认规则

```bash
python import_review.py 审核后的结果.xlsx --master master_rules.xlsx
```

只有 `approved` 的字段会组合成最终规则存入 `master_rules.xlsx`，自动去重。

### 4. 后续迭代

```bash
python run_miner.py 新数据.xlsx -o 新结果.xlsx --master master_rules.xlsx
```

- 先应用 `master_rules` 中的所有已确认规则匹配
- 已匹配的行不进入 ML
- ML 只在剩余数据中挖掘新模式
- `master_rules` 中规则的 `times_used` 和 `last_match_date` 自动更新

## 命令行参数

### run_miner.py

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `input` | (必填) | 输入 Excel 文件 |
| `-o` / `--output` | `{input}_result.xlsx` | 输出文件路径 |
| `-s` / `--sheet` | 自动选择第一个 | Sheet 名称 |
| `--master` | 无 | Master rules 文件路径 |
| `--model` | `nmf_model.joblib` | ML 模型文件路径 |
| `-n` / `--top-n` | 15 | 显示 Top N 规则 |
| `--partial` | 无 | 增量训练 |

### import_review.py

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `review_file` | (必填) | 已审核的结果 Excel 文件 |
| `--master` | `master_rules.xlsx` | Master rules 输出路径 |
| `--sheet` | `待审核规则` | 审核 sheet 名称 |

## 引擎原理

1. **文本聚类**：对 `Text` 字段做 TF-IDF → MiniBatchKMeans/DBSCAN 聚类
2. **特征工程**：字段值 one-hot 编码 → 稀疏特征矩阵
3. **模式发现**：MiniBatchKMeans 聚类 → 从每个聚类提取高频共享字段作为候选规则
4. **零和配对**：对每条规则过滤出的分录做金额正负配对（支持 1:1、1:2、2:1）
5. **评分**：按匹配率、金额覆盖率、紧凑度、零和率综合打分

## 规则示例

```
profit_center=PDF-CB228|trading_partner=00488D
```

含义：同一科目下，Profit Center 为 PDF-CB228 且 Trading Partner 为 00488D 的分录之间可能存在清账关系。
