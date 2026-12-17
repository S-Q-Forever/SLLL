# SLLL · 独立单语语料中的语义结构能否支持互译？

如果模型分别阅读英语和德语新闻，训练时从未见过原文和译文配成的句对，它能学会英德互译吗？

以 *The dog chased the cat.* 为例。译成德语时，*Die Katze wurde vom Hund gejagt.*（猫被狗追）把猫放在句首，仍保留了原意。*Die Katze jagte den Hund.*（猫追了狗）用到了相似的词，却把追逐关系颠倒了。我们想检验模型能否跨语言保留**谁对谁做了什么**。

## SLLL V5.1 如何学习

我们从 2023 年 News Crawl 中分别抽取英语和德语新闻各 1,000 万句。模型从随机初始化开始训练，不使用平行句、双语词典、回译或预训练权重。

英语和德语各有自己的分词器、编码器、私有分支和解码器，共用一个 Transformer 分支。训练时，模型遮蔽部分输入，再用原语言重建句子。我们分两步检验共享分支传递了什么。

1. 在**单语重建**时，移除私有分支中的句子信息，观察原语言解码器还能保留哪些事实。
2. 在**跨语言生成**时，把共享表示交给另一种语言的解码器，检查译文能否保留同一事件。

## 阶段性结果

联合训练三轮后，我们用每种语言各 32 句开发集样本，在相同遮蔽位置下比较两条重建路径。下表统计重建句保留输入中全部可见事实的句数。

| 语言 | 完整路径（共享与私有） | 仅共享路径 |
| --- | ---: | ---: |
| 英语 | 26/32 | 25/32 |
| 德语 | 24/32 | 22/32 |

样本由模型辅助复核，未经独立人工标注。两种语言的生成表现均未达到预设标准。**目前尚无英德双向翻译成绩。**

第 4 轮（625,000 步）复核中，英语完整路径与仅共享路径各保留了 26/32 句的全部可见事实，德语分别为 22/32 和 21/32。两种语言均通过了补词和语法检查，但都未通过句子重建检查。这些数字衡量单语重建，不能当作翻译准确率。[前四轮记录与训练参数](docs/joint-training.json) · [验收标准](research/scale_monolingual_20261214/capability_protocol_v1.json) · [语种过滤补充说明](research/scale_monolingual_20261214/capability_protocol_lid_addendum.json)

## 下一步

- 改进单语生成，在开发集和独立保留集上复核连贯性与事实保留情况。
- 待两种语言在同一检查点通过检查后，使用 FLORES-101 分别评测英译德和德译英。
- 用成对例句检查译文。主动句改成被动句时，事件应保持不变。交换动作双方、加入否定或修改数量时，译文应随之改变。

## 从源码运行

在 Python 3.11 虚拟环境中安装依赖。若使用 GPU，先安装与设备匹配的 PyTorch 构建。以下命令可在没有训练语料和权重的情况下运行：

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests -k "not test17_tokenizer and not test18_data_no_leak"
python scripts/train_v51.py --help
python scripts/translate_v51.py --help
```

两项未选中的检查分别需要早期实验的分词器和处理后的数据，放在 `data/tokenizers/` 与 `data/processed/`。有这些文件时可运行 `python -m pytest -q tests`。仓库提供源码、测试、评估协议和汇总结果，原始语料、分词器、权重与机器运行状态需在本地准备。

### 训练与生成

1. **准备单语数据。** [语料构建](research/prepare_scale_corpora.py)与[语种清洗](research/prepare_lid_corpora.py)分别处理两种语言。fastText 仅作语种过滤，模型不接收它的权重、表示或标签。每种语言在各自的训练集上拟合 8,192 词元的 BPE。详见[数据规模与划分](reports/V51_SCALE_VALIDATION_20261214.md)。
2. **训练原始 V5.1。** [模型定义](slll/model_v51.py)包含一个共享 Query、两个私有 Query 及各语言的融合和解码模块。把包含 `input_ids` 的 `en_train.jsonl`、`en_valid.jsonl`、`de_train.jsonl`、`de_valid.jsonl` 放入单独的数据目录。以下示例用小批量验证训练流程；全量实验用 [mmap 打包工具](scripts/pack_token_dataset.py)和[记录中的参数](docs/joint-training.json)。
3. **评价与推理。** [单语生成检查](research/evaluate_scale_denoising.py)和[跨语言生成评估](research/evaluate_original_generation.py)各自独立。单句推理见 [translate_v51.py](scripts/translate_v51.py)，需要双语训练检查点、两份匹配的分词器及数据清单。

```bash
python scripts/train_v51.py --task en_de --train-language both --encoder-position sinusoidal --data-dir data/processed --data-format jsonl --out runs/en_de --steps 100 --bs 8 --device cpu
```

[联合实验控制器](research/joint_full_20261216/campaign.py)记录了原 Windows 环境的调度、路径与资产校验，依赖本地任务和数据清单。新实验请直接使用上述命令行入口。

### 其他实验

`research/` 也保留了早期的[句子检索](research/REPRODUCE.md)、[甲骨文试验](reports/V51_ORACLE_PILOT_20261214.md)和[声音序列处理](reports/V51_OCR_DOG_SEQUENCE_20261214.md)。这些独立实验中的外部词向量和几何对齐没有参与本轮联合训练。历史检索基线所用 VecMap 的[来源](research/vendor/vecmap/PROVENANCE.json)与[许可证](research/vendor/vecmap/LICENSE.txt)随代码保留。
