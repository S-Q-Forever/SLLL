# 单语规模规划：已核实的文献证据

核对日期：2026-12-14。结论：**1000万句可以是扩容目标，但不是文献公认的“最低语言能力标准”。** 下列五份原文提供实验量级与比较方法，均不保证任意架构达到特定能力。详细原文位置和结构化数字在 `evidence.json`。

| 原文及核对位置 | 数据量与实际训练 | 对当前规划的含义 |
|---|---|---|
| [BabyLM2023 findings](https://aclanthology.org/2023.conll-babylm.1.pdf)，§3–4、Table1、§5.4、Table2 | Strict-Small/Strict实际9.96M/98.04M **words**；不是句子或BPE token。基线训练20epochs；重复不增加独立词预算。 | 可用10M/100M词作公开规模参照；不能把100M词读成100M训练token。BLiMP基线0.63/0.75是语法最小对评分，并非生成或翻译能力。 |
| [Chinchilla](https://proceedings.neurips.cc/paper_files/paper/2022/file/c1e2faff6f588870935f114ebe04a3e5-Paper-Conference.pdf)，Eq1、Table1–2、Discussion | 400余个自回归Transformer实验；70B模型训练1.4T tokens，比值约20。拟合追求固定FLOPs下最小损失，分析训练均少于1epoch。 | 支持联合考虑参数、曝光与算力；不能把D=20N直接当45M多分支encoder-decoder的最低线。 |
| [BERT](https://aclanthology.org/N19-1423.pdf)，§3.1、Table1、A.2 | 语料合计3.3B words；110M/340M参数。1M更新、batch256，90%长128、10%长512；推导42.5984B名义输入槽位，不等于有效token实测值。 | 提供MLM训练量参照；MNLI等高分经过监督微调，不说明纯单语自由翻译。 |
| [RoBERTa v1](https://arxiv.org/pdf/1907.11692v1)，§3.2、Table4、Table9 | 160GB英文；最终batch8K、500K更新、最长512。相同160GB上100K→500K更新，微调后MNLI-m89.3→90.2。 | 独立语料量与重复曝光需分别控制；约2T名义槽位不能当唯一语料量。 |
| [T5](https://www.jmlr.org/papers/volume21/20-074/20-074.pdf)，§3.1、§3.4.2/Table9、§3.7 | C4约750GB；220M基线去噪预训练2³⁵≈34B tokens。固定曝光下，独立数据缩小、重复过多会降低下游表现。 | 支持增加独立数据而非只堆重复。最终约1T版本混入监督任务，明确含WMT英德/英法，不能作为纯单语自动翻译的依据。 |

应同时保留：去重后句数、规则明确的词数、所用tokenizer的语料内容token、实际累计有效token、重复次数与更新步数。名义batch×长度只能作上界或估算；padding、截断、特殊符号及多任务目标会改变有效曝光。

仅按前一轮同域均值估算，1000万句英语约1.99亿空白分词词数/2.97亿BPE内容token，德语约1.54亿词/2.67亿BPE内容token。**这是项目内的规划换算，不是新语料测量，也不是论文结论。** 新来源应重新统计。将45,251,075参数机械乘20得到约9.05亿token，只是算术展示；模型族、目标、分支计算与多epoch条件不匹配，不能据此宣称已达标或必须达到。

已检索原文没有给出跨模型通用的最低句数。BabyLM是资源受限基准，Chinchilla是特定优化目标，BERT/RoBERTa/T5是具体训练配方与任务结果。基础能力应由预先固定的独立单语检查判定，至少区分可见文本复制、遮蔽上下文预测、缺词生成及词序/内容依赖；不把干净重建成功或某个MLM比例直接叫作掌握语言。达到这些检查之前按用户要求暂不进入joint/translation，与文献并不冲突。

证据边界：单语规模和训练时长有经验支持，但没有任何上述来源保证此V51在8小时内通过。T5的翻译监督和BabyLM中需微调的任务尤其不能被隐去。BERT原文另有约40epochs概述，其他论文又可能按全长序列估算其曝光；因此这里保留明确序列日程和推导口径，不宣称精确有效token。

补充核对：[2026官方规则](https://babylm.github.io/guidelines.html)中Strict/Strict-Small仍为100M/10M **words**；新增多语言赛道另用100M **tokens**，不可把所有BabyLM赛道的单位混写。
