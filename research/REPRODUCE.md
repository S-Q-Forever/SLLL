# 英德无配对句子检索：使用与复现

本轮主候选在固定 997 句集合上得到 EN→DE 92.28%、DE→EN 90.87%。评分是找参考译句的 R@1，不评价生成译文。候选集合中的 ID 仅供评分；检索接口只编码文本。

## 已验证环境与资源

- 工作目录：`D:\SLLL_V51`。
- Python：`D:\MinQwenWork\environment\venv\Scripts\python.exe`，3.11.9。
- PyTorch 2.11.0+cu128，NumPy 2.4.6，SciPy 1.17.1，scikit-learn 1.9.1；RTX 5090 Laptop GPU，CUDA 12.8。
- 原始单语训练文本：`D:\SLLL\data\processed\{en,de}_train.txt`。脚本按本项目训练 manifest 的文本 SHA 选出每语 50,000 句，排除本地 valid/test。
- 外部单语向量：`research/campaign_20261214/external_mono_vectors/wiki.{en,de}.top50000.vec`，各语言官方 Wikipedia fastText 前 50,000 行、300维。对应 `.provenance.json` 保存下载地址、许可、行数、SHA。它们并非跨语对齐版向量。
- 官方 VecMap 源码及 GPL 许可：`research/vendor/vecmap/`。外部词向量许可是 CC BY-SA 3.0。来源：[fastText](https://fasttext.cc/docs/en/pretrained-vectors.html)、[VecMap](https://github.com/artetxem/vecmap)。

现有环境可以直接使用；本轮没有安装或升级包。外部向量原始训练文本与 FLORES 的交叉未能核验。这个资源条件不能表述为只用了每语言 50,000 句。

## 使用已保存的模型

在项目目录运行。候选文件为 UTF-8 JSONL，每行包含 `text`，可选唯一的 `id`。

```powershell
$py = 'D:\MinQwenWork\environment\venv\Scripts\python.exe'
$ckpt = 'research/campaign_20261214/runs/geometric_clean10_s42/final.pt'
& $py -B -m research.retrieve_unpaired --ckpt $ckpt --direction en_to_de --query 'A woman is reading a book.' --candidates 'D:\path\german_candidates.jsonl' --top-k 5
```

换成 `--direction de_to_en`，提供德语 query 和英语 candidates 即可反向检索。默认 CPU，`--device cuda` 可使用 GPU。也可用 `--query-file` 读取 UTF-8 查询文本；`--out` 保存 JSON，拒绝覆盖已有结果。

较轻的冻结词向量基线也可直接检索：将 `--ckpt ...` 替换为 `--model-dir research/campaign_20261214/external_vecmap_seed42`。该基线在同一 997 候选上的 cosine R@1 为 92.48% / 90.77%，与 V51 接入结果接近。当前没有证据表明新增网络提高了冻结基线的检索能力。

主模型 SHA-256：`7820035472714c59be9249b791517b6b2098eca4bbfcd107d43959d121dc1f31`。它自带模型配置、两语词表、IDF、输入向量、模型权重及训练状态，推理不需要重新下载外部资源。

## 重做对齐与训练

以下使用新目录，避免覆盖已冻结证据。先完成一个命令再运行下一个，不同时占用 GPU。命令示例供复现，不代表额外训练已自动开始。

```powershell
& $py -B -m research.align_external_mono --source-vec research/campaign_20261214/external_mono_vectors/wiki.en.top50000.vec --target-vec research/campaign_20261214/external_mono_vectors/wiki.de.top50000.vec --out research/replay_alignment_seed42 --seed 42 --max-seconds 1200

& $py -B -m research.train_geometric_v51 --alignment-dir research/replay_alignment_seed42 --out research/replay_geometric_clean10_seed42 --steps 300 --bs 4 --seed 42 --geometry-weight 10 --lr 0.00002 --p 0.4
```

对齐是官方 `--unsupervised` 模式，初始化高频词4,000、自学习词5,000，输出50,000词；对齐器只接收数值与匿名标识。不传入平行句、字典、同形词、数字种子、验证译对。每种语言自己的词形仅用于自己的文本查表。IDF 只从本地单语训练句估计。

V51 输入 embedding 分语言冻结，输入 encoder 绑定，shared 通道恒等初始化。保留三 Query、private 通道及 decoder；新候选不使用 encoder 位置编码，是几何保持实验，不主张得到词序敏感的翻译能力。训练为单语重建 + 0.5 shared-only 重建 + 0.5 MLM + 10 × 几何保持项。保持项比较 clean 内容 token 上的单位 shared 向量与单位冻结输入向量，维度平方和后按内容 token 取均值；该分支关闭 dropout，但保留梯度。

pilot 使用 BF16、max_len128、AdamW lr2e-5、weight_decay0.01、梯度裁剪1、seed42。每语言300×4=1,200次句子呈现，本次内容 token 为 EN22,284、DE16,217。不是完整遍历50,000句，更不是训练成熟的生成模型。pilot 暂无恢复入口；原始 `scripts/train_v51.py` 的严格断点恢复仍保留。项目 CUDA 锁防止并行训练。

## 评价与回归检查

```powershell
& $py -B -m research.evaluate_geometric_v51 --ckpt $ckpt --en-data D:\SLLL\eval_data\flores4_dev_eng_Latn.jsonl --de-data D:\SLLL\eval_data\flores4_dev_deu_Latn.jsonl --out research/replay_reserved_check.json --device cuda --batch-size 32

& $py -B -m pytest -q -p no:cacheprovider tests
```

本轮已通过86项测试。评价按显式 pair ID 核对正例，每方向独立重排固定候选，记录逐样本 rank、coverage、并列情况和来源 SHA。长句推理分块，保留全部已知 token。输出文件拒绝覆盖。重放已知数据只能证明复现，不会产生新的未见测试证据。

冻结规则见 `campaign_20261214/frozen_geometric_final_contract.json`；主结果在 `runs/geometric_clean10_s42/reserved_final.json`。λ0 控制在 `runs/geometric_preserve0_s42/`；旧 dropout-noisy pilot 在 `runs/geometric_preserve10_s42/`，不作为主候选。旧 snapshot 合同被严格识别，评价不会把旧公式标成新公式。

## 解释结果

固定997候选上，λ10为92.28%/90.87%，λ0为14.74%/15.55%。结果支持先估计对齐几何，再在单语训练中约束它不被破坏。初始冻结词向量已经达到约92%/91%，因此不能把成功归功于 Three-Query 自发发现共享语义，也不能宣称新架构优于 VecMap 基线。

向先秦古文—甲骨文迁移，下一阶段应先隐藏已知释读做验证，检查字符/词切分、语料覆盖、体裁与时代差异，以及允许拒答时的候选准确率。英德实验并未解读任何未知甲骨文。
