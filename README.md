# pytorch-template

这是一个用于 PyTorch 项目的轻量模板，包含常用的数据加载、模型、训练器与工具函数，便于快速初始和复现训练流程。

项目目录（基于当前仓库内容）：

```bash
├── config
│   ├── cfg.py               # 配置类：配置加载/保存与管理
│   ├── __init__.py
│   └── logger.py            # 日志工具：记录训练信息（info/debug）
├── config.json              # 全局可配置项（训练超参、路径等）
├── data                     # 数据相关模块
│   ├── dataloader.py        # 自定义数据加载器（未使用 torch.utils.data）
│   ├── dataset.py           # 使用 torch.utils.data 的数据集实现
│   ├── dataloader.py
│   ├── export_xlsx.py       # 导出为 xlsx 的辅助脚本
│   ├── irdataset.py         # IR 数据集的读取/封装
│   └── preprocess.py        # 数据预处理脚本
├── dataset                  # 训练/测试数据目录（示例或实际数据）
├── logs                     # 运行日志目录（info.log / debug.log）
├── model                    # 模型定义
│   ├── base_model.py        # 模型基类
│   └── unet.py              # UNet / 相关模型实现
├── saved_models             # 默认模型保存目录（包含 model_best.pt 等）
│   └── model_best.pt
├── samples                  # 存放样例输出或可视化结果
├── trainer                  # 训练逻辑封装
│   ├── trainer.py           # 基类训练器
│   └── unet_trainer.py      # UNet 专用训练器实现
├── utils                    # 通用工具函数
│   ├── metrics.py
│   ├── mykeyboard.py
│   ├── tensor_cal.py
│   ├── tensor_plot.py
│   └── util.py
├── train.py                 # 训练入口脚本（解析参数、构建模型与训练流程）
└── README.md                # 本文件
```

主要说明：

- 配置：请在 `config.json` 中调整路径和超参数，`train.py` 会读取并传入训练流程。
- 数据：将原始/预处理后的数据放在 `dataset` 或在 `config.json` 中指定的路径下；可通过 `data/preprocess.py` 做预处理。
- 模型：`model/unet.py` 提供了主用模型 `UNetResNet`（示例）；训练器 `trainer/unet_trainer.py` 封装了训练、验证和保存逻辑。

如何快速开始

1) 创建并编辑配置（如果需要）：
```bash
# 编辑 config.json 中的路径与超参
vim config.json
```

2) 运行训练（示例）：
```bash
python train.py
```

常见检查命令

- 查看配置加载是否正确：在 `train.py` 中会调用 `Config` 和 `Logger`，运行后会打印配置并保存到日志目录。
- 如果你担心解压或文件覆盖（例如之前运行过 `unzip GOD-Video.zip`），建议先用 `git status` / `git diff` 检查被修改的跟踪文件，或将压缩包解到临时目录再检查。

如需我把 README 再微调（例如加入更详细的运行参数说明、示例输出截图或常见问题排查步骤），告诉我需要的内容或想要强调的部分。 
