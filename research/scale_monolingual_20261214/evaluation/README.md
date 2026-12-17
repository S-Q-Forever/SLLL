# 单语语法诊断：固定数据与接口

本目录仅用于评价及训练文章重叠排除。原始文本、正确性标签、dev/final 的句对都不得用于模型或分词器训练。完整原文已交给文档 builder，只用于规范化文本 hash 命中时排除整篇训练候选文章。

## 固定数据

- BLiMP 官方仓库：https://github.com/alexwarstadt/blimp ，commit `3e56b06fcabca9b30822fc66435fca6b1aa40bb1`，67 个 JSONL 子集，共 67000 对。
- CLAMS 官方仓库：https://github.com/aaronmueller/clams ，commit `0881d24f8d66a705cda186d5bf267f939392aba1`，仅下载 `de_evalset/` 的 7 个文本文件，共 47820 对；未下载训练语料或运行其 BERT 代码。
- `source_manifest.json` 逐文件保存 pinned URL、commit、字节量与 SHA256。74 个原始文件合计 34748676 字节。复现下载可直接逐条读取其中 URL，并验证 SHA256；本地绝对 path 仅记录本次位置。
- `english/evaluation_exclusion.txt` 为全部唯一原文 133945 行；德语文件为 78840 行。good/bad 均包含，每行一个原始句子，UTF-8 LF。
- `split_manifest.json` 用 seed `20261214` 对 `(seed, id)` 的 SHA256 排序，每个 BLiMP UID／CLAMS 文件先抽 20 对 dev，再抽 50 对 final；同语已选样本全局不得重复 NFC＋空白规范化后的任一完整句子。EN dev/final 为 1340/3350 对，DE 为 140/350 对，全部现象足额。
- ID 清单 hash 为 `d29233b9f07c3ae02ad17393a4dde6290f666a7e35e475195edc8cf7f379882f`。选择完全发生于真实模型评分之前。其余全量数据保留，`--split all` 是另一个评价范围，不能冒称未使用 dev 的独立 final。
- dev/final 避免完整句重复，但不保证生成模板独立；BLiMP 各 UID 和 CLAMS 各现象仍共享各自生成机制。

## 评分

`research/evaluate_monolingual_grammar.py` 调用原模型 `emb → 可选 sinusoidal position → enc → MLM head`。不经过 shared/private/decoder，不传正确 decoder 前缀，不更新参数，也不加载外部模型。

使用 [PLL-word-l2r](https://aclanthology.org/2023.acl-short.80/)：逐个真实内容 BPE 作为目标，遮住当前位置及同一词内右侧 BPE，保留同词左侧。原始 Unicode 字符 offsets 映射到可复现词跨度：字母／数字／组合标记／下划线连续串，内部撇号与连字符仅在两侧均为词字符时合并；其他非空白符号各为一个标点单元。纯空白 token 归到右侧单元，句末归左侧。跨越多个单元的异常 offset 透明排除，不猜测归属。BOS/EOS/PAD 均不计分，未知／特殊内容 token 或超长句对按原因排除，不截断。

主分数是内容 token log probability 之和，不作长度归一化。较高者优先；绝对差 ≤ `1e-8` 为 tie，记 0.5。逐对保存两侧文本、编码、offsets、词跨度、逐 token log probability、sum PLL 与偏好。另列 BPE 等长／不等长两组、每现象覆盖和样本数。

CI 为固定 seed 的 1000 次 bootstrap：现象内按共享完整句连接的句对组件重采样；micro 在现象内分层；macro 再重采样现象／生成语法家族。model−unigram 对同一对使用相同重采样，报告配对 CI。未声称消除未知生成模板依赖，这些是本基准条件下的诊断区间。

## 命令

准备已完成，不要覆盖冻结 manifest。若在新的目录从相同 pinned 原文复现：

```powershell
python research/evaluate_monolingual_grammar.py prepare --benchmark-dir <new-directory>
```

CPU 评分接口（真实模型尚未在本任务中执行）：

```powershell
python research/evaluate_monolingual_grammar.py evaluate --ckpt <final.pt> --lang english --tokenizer <en_bpe8192.json> --data-manifest <en_data_manifest.json> --benchmark-dir research/scale_monolingual_20261214/evaluation --split dev --unigram-cache <unigram_english.json> --out <new-result.json> --device cpu --bs 8 --bootstrap 1000 --max-seconds 3600
```

默认仍是 CPU。主流程可改用 `--device cuda --bs 64`（或 128）`--bootstrap 2000`，由统一 GPU runner 计入 8 小时预算。本实现任务没有占用 GPU；CUDA 参数路由通过返回 CPU 模型的测试替身核对，不能声称实际 GPU 数值／吞吐已验证。

`--data-manifest` 通过共同 `evaluate_scale_mlm.verify_assets` 验证 checkpoint 训练数据 SHA256／bytes → data manifest → tokenizer SHA256；只需当前活跃单语分支。可另传 `--expected-tokenizer-sha256` 作为额外核查，不能代替该链。

`--unigram-cache` 兼容共同 MLM 的 `counts + contract` 格式，必须绑定同一 checkpoint 训练数据 hash／bytes、vocab size、max_len。对照使用本语训练计数 add-one 分数，不作为训练输入。未传缓存时对照及配对 CI 明确标 pending，不能据此宣布能力门槛通过。

本脚本只量化，不执行推进门槛。语法选择偏好、补词或复制均不是翻译准确率，也不保证原模型能够无配对互译。

## 已执行验证

`python -m pytest tests/test_monolingual_grammar.py -q`：9 个 CPU 测试通过，含 native 路由、权重不变、右侧遮蔽、Unicode／空白／标点／多子词边界、无 BOS/EOS 评分、标签交换、固定 ID、词频资产拒绝与完整 tiny checkpoint 评分。另对旧英文 tokenizer 的固定 dev 文本做 offset 编码 smoke 检查，2680 句全部可编码；未读取真实模型分数，也未依此重选样本。新 tokenizer 的最终覆盖仍由实际评分报告。
