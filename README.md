# Qwen Data Agent Demo · 本地数据分析工作台原型

> 面向结构化数据分析任务的课程原型项目：包含 **DataMind-12K 轨迹筛选管线**、**Qwen3.5-0.8B Ray Train 小样本微调冒烟测试**，以及基于 **Gradio** 的本地数据分析工作台。  
> 个人主页展示：[hangnanchen.me/projects/data-agent.html](https://hangnanchen.me/projects/data-agent.html)

![Qwen Data Agent UI](assets/demo-ui.png)

## 主要内容

### 1. 本地 Data Agent 工作台 (`demo/app.py`)
- **多格式数据接入**：支持上传 `.csv`、`.tsv`、`.xlsx`/`.xls`、`.json`、`.jsonl`、`.parquet`、`.sqlite`/`.db` 文件。
- **自动数据画像**：上传后自动解析行列数、字段类型、Top 缺失值、SQLite 表清单与样例预览行。
- **分析执行闭环**：自然语言提问 → 生成 Python/SQL 分析代码 → 本地受限环境执行 → 报错时自动把错误信息反馈给模型重生成（最多重试 2 次） → 汇总文字回答并在右侧展示代码、结果表、图表与运行日志。
- **开发模式解耦**：支持 `--mock`（仅前端演示）、`--cpu-only` 与加载本地/官方 Qwen checkpoint。

### 2. 轨迹数据筛选 (`data_selection/`)
- 参考质量（DEITA）、复杂度（WizardLM）与多样性标签（#InsTag）思路，对 **11,707** 条 DataMind-12K 轨迹做规则校验、打分、近重复去重（去除 79 条，余 11,628 条）与任务/工具平衡采样，筛选出 **2,000 条训练 + 500 条验证**样本。
- 汇总统计见 `data_selection/selection_summary.json`；原始大数据集（~133 MB）未提交至仓库，可从 [Hugging Face DataMind-12K](https://huggingface.co/datasets/zjunlp/DataMind-12K) 获取。

### 3. Ray Train 微调冒烟测试 (`training/ray_train_sft_smoke_test.ipynb`)
- 将筛选后的 `messages` 数据接入 Qwen3.5-0.8B + Ray Train，包含 assistant-only loss masking、train/valid loss 记录与按验证集 loss 保存 checkpoint 逻辑。

## 目录结构

```text
qwen-data-agent-demo/
├── assets/
│   └── demo-ui.png                        # Gradio 工作台界面截图
├── data_selection/
│   ├── build_datamind_selection.py        # 生成数据筛选 Notebook 的脚本
│   ├── datamind_selection.ipynb           # DataMind-12K 筛选流程 Notebook
│   └── selection_summary.json             # 筛选与标签覆盖汇总统计
├── demo/
│   └── app.py                             # Gradio 本地 Data Agent 工作台
├── docs/
│   └── data_selection_methods.md          # 三种轨迹数据选择方法说明
├── training/
│   └── ray_train_sft_smoke_test.ipynb     # Ray Train CPU 小样本微调流程
├── requirements.txt
└── .gitignore
```

## 快速运行

```bash
pip install -r requirements.txt

# 1. 前端界面快速预览（无需下载模型权重）
python demo/app.py --mock --inbrowser

# 2. 使用本地 CPU + 官方 Qwen 权重运行
python demo/app.py --cpu-only -c Qwen/Qwen3-0.6B --inbrowser
```

## 项目范围与局限说明

- **训练验证边界**：受课程服务器无 GPU 限制，`training/ray_train_sft_smoke_test.ipynb` 仅在 CPU 上用 **8 条训练 / 4 条验证样本**完成了流程冒烟测试，未完成全量 2,000 条 GPU 微调与正式性能基准评测。
- **运行定位**：`demo/app.py` 为本地个人演示原型，尚未经过生产级并发压测或容器级强沙箱隔离。
