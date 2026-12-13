# Q1(1) 面向 Data Agent 训练的数据选择方法

本文参考 `alon-albalak/data-selection-survey` 仓库中 **Data Selection for Instruction-Tuning and Multitask Training** 条目下列出的相关论文，选择三类最适合 DataMind-12K 数据集的数据选择方法：复杂度筛选、质量筛选、以及多样性/标签化筛选。这三类方法不是彼此替代的关系，而是可以组成一个完整的数据筛选流程：先过滤低质量轨迹，再优先选择复杂的高价值样本，最后通过多样性约束避免训练集偏科。

DataMind-12K 的样本是面向数据分析智能体的多轮轨迹，通常包含用户问题、模型思考、Python 或 SQL 代码、解释器返回结果和最终答案。对于这样的数据，随机抽样并不理想，因为随机样本可能包含大量简单、重复或格式不规范的轨迹。更合理的做法是根据“是否能教会模型做复杂数据分析任务”来选择样本。

## 方法一：复杂度筛选 Complexity-based Selection

**文献来源：** Xu et al., *WizardLM: Empowering Large Pre-Trained Language Models to Follow Complex Instructions*, ICLR 2024. 该论文在 survey 的 instruction-tuning/multitask training 数据选择条目中列出。WizardLM 提出了 Evol-Instruct 方法，通过逐步演化简单指令来构造更复杂的指令，说明复杂指令数据能够显著提升模型处理复杂任务的能力。

复杂度筛选的核心思想是：不同训练样本对模型能力提升的贡献不同。简单样本往往只能训练模型完成直接问答或单步操作，而 Data Agent 需要掌握的是端到端数据分析流程，包括理解数据源、规划分析步骤、写代码或 SQL、读取执行结果、修正错误、建立预测模型和总结结论。因此，在 DataMind-12K 中，复杂轨迹比简单轨迹更有训练价值。

对于数据科学和数学建模任务，复杂度可以从以下几个方面度量：

1. **任务难度字段。** DataMind-12K 中已有 `level` 字段，例如 `easy`、`Simple`、`Moderate`、`Complex`、`Highly Complex` 和 `N/A`。筛选时可以给 `Highly Complex`、`Complex`、`Moderate` 更高权重，给 `easy` 或过短样本较低权重。
2. **多轮工具调用次数。** 如果一个样本包含多次 `<think>`、`<code>`、`<interpreter>` 循环，说明模型需要先分析问题，再执行代码，并根据运行结果继续推理。这类轨迹更符合 agent 训练目标。
3. **代码和分析操作复杂度。** 包含 pandas 数据清洗、SQL 多表查询、groupby 聚合、统计检验、机器学习建模、特征工程、模型评估、可视化或异常处理的样本，应比只做简单筛选或单列查询的样本得分更高。
4. **问题本身的建模难度。** 如果用户问题涉及预测、比较、优化、相关性分析、分类、回归、时间序列或数学抽象，通常比单纯查找某个值更有训练价值。

这种方法特别适合 Data Agent 训练，因为目标模型不能只学会生成自然语言答案，而要学会完整的数据分析行为链条。复杂度筛选可以让训练集保留更多高价值轨迹，使模型学习如何分解问题、选择工具、执行代码、解释结果并形成最终答案。

在第二小问的数据处理代码中，可以为每条样本计算 `complexity_score`。例如根据 `level`、消息轮数、代码块数量、SQL/Python 关键字、是否包含建模库和是否发生错误修正来加权求分。最终并不是只选择最高复杂度样本，而是在高质量样本中优先选择复杂样本，同时保留少量简单样本作为基础指令跟随数据。

## 方法二：质量筛选 Quality-based Selection

**文献来源：** Liu et al., *What Makes Good Data for Alignment? A Comprehensive Study of Automatic Data Selection in Instruction Tuning*, ICLR 2024. 该论文也称为 DEITA，出现在 survey 的 instruction-tuning 数据选择条目中。DEITA 认为高效的 instruction tuning 数据选择应关注复杂度、质量和多样性，其中质量是决定样本是否值得训练的关键维度。

质量筛选的核心思想是：复杂样本不一定是好样本。对于 Data Agent 来说，低质量轨迹的危害尤其大。如果一个样本虽然步骤很多，但代码与问题无关、执行结果报错后没有修正、最终答案与中间结果不一致，或者格式不符合 agent 协议，那么模型会学习到错误的分析习惯。监督微调本质上是在模仿训练轨迹，因此错误轨迹会直接污染模型行为。

DataMind-12K 的质量可以从格式、逻辑和结果一致性三个层面判断：

1. **格式质量。** 样本是否包含完整的 role 结构；assistant 是否按要求使用 `<think>`、`<code>`、`<answer>` 等标签；代码是否被放在合法代码块中；最终是否给出明确答案。
2. **任务相关性。** assistant 的推理和代码是否真正针对用户问题，而不是泛泛分析或偏离任务。例如用户要求预测结果，代码却只打印前几行数据，这样的样本质量较低。
3. **结果一致性。** 最终答案是否基于 `<interpreter>` 返回结果；如果代码报错，assistant 是否解释错误并重写代码；如果 SQL 查询或 Python 输出了具体数值，最终回答是否正确引用该数值。
4. **幻觉和未完成问题。** 如果最终答案没有证据支持、凭空编造结果，或者只说“结果已保存”但没有回答用户问题，这类样本应被过滤或降权。

质量筛选可以用规则和 LLM 评估结合实现。规则部分负责检查明显问题，例如缺少 `<answer>`、代码块为空、assistant 消息过短、没有用户问题、格式严重损坏等。LLM 评估部分可以使用作业中提到的 GLM-4.7-Flash，让模型作为 judge，给每条轨迹输出 `quality_score`、`reasoning_score`、`format_score` 和简短理由。

在第二小问中，质量筛选应作为第一步。只有通过最低质量阈值的样本才进入后续复杂度排序和多样性采样。例如可以设定 `quality_score >= 3` 作为保留条件；如果使用 1 到 5 分制，则 1-2 分样本直接丢弃，3 分样本仅在数据类别稀缺时保留，4-5 分样本优先进入候选池。

## 方法三：多样性与标签化筛选 Diversity-aware and Tag-based Selection

**文献来源：** Lu et al., *#InsTag: Instruction Tagging for Analyzing Supervised Fine-tuning of Large Language Models*, 2023. 该论文在 survey 的 instruction-tuning/multitask training 条目中列出。#InsTag 提出使用开放集合的细粒度标签描述指令的语义和意图，并用标签来分析 instruction 数据的复杂度和多样性。DEITA 也将 diversity 作为高质量 instruction tuning 数据的重要维度。

多样性筛选的核心思想是：训练集不应只包含分数高但类型重复的样本。如果只根据质量和复杂度排序，最终选出的 2000 条训练样本可能高度集中在少数任务类型上，例如大量 SQL 聚合查询或大量 pandas 过滤问题。这样的模型在常见模式上表现不错，但面对分类建模、回归预测、时间序列、可视化或统计检验时可能能力不足。

对于 DataMind-12K，可以从多个维度控制多样性：

1. **数据源多样性。** 使用 `filename` 字段分组，限制单一数据文件或单一主题占比，避免训练集被某几个数据集主导。
2. **任务类型多样性。** 根据用户问题和代码内容打标签，例如 `SQL查询`、`描述统计`、`数据清洗`、`分类预测`、`回归预测`、`聚类分析`、`可视化`、`时间序列`、`假设检验`、`特征工程`、`模型评估` 等。
3. **工具使用多样性。** 区分使用 SQL、pandas、numpy、sklearn、matplotlib/seaborn、统计函数等不同工具的轨迹。
4. **推理模式多样性。** 区分单步查询、多步规划、错误修正、结果解释、数学建模、预测建模等 agent 行为模式。
5. **近重复去除。** 对用户问题、assistant 代码和最终答案做文本相似度或 embedding 相似度计算，删除高度相似的样本，防止训练集中出现大量模板化轨迹。

#InsTag 的价值在于，它把开放式自然语言指令转化成可统计、可采样的标签。对于本项目，不必完整复现论文中的 tagger，可以用关键词规则和 LLM 打标相结合的方式，为每条 DataMind-12K 样本生成若干 `task_tags`。然后在每个标签组中按质量和复杂度选取 top-k 样本，或者使用分层采样保证不同标签都有覆盖。

在第二小问中，多样性筛选应放在质量过滤和复杂度打分之后。也就是说，先删除低质量样本，再计算复杂度分数，最后不要简单取总分最高的 2500 条，而是按任务标签、文件名和相似度做平衡选择。这样得到的训练集更能覆盖 Data Agent 所需的完整能力谱系。



## 参考文献

1. Albalak et al. 数据选择综述仓库：`alon-albalak/data-selection-survey`, Data Selection for Instruction-Tuning and Multitask Training. <https://github.com/alon-albalak/data-selection-survey#data-selection-for-instruction-tuning-and-multitask-training>
2. Xu et al. *WizardLM: Empowering Large Pre-Trained Language Models to Follow Complex Instructions*. ICLR 2024. <https://arxiv.org/abs/2304.12244>
3. Liu et al. *What Makes Good Data for Alignment? A Comprehensive Study of Automatic Data Selection in Instruction Tuning*. ICLR 2024. <https://arxiv.org/abs/2312.15685>
4. Lu et al. *#InsTag: Instruction Tagging for Analyzing Supervised Fine-tuning of Large Language Models*. 2023. <https://arxiv.org/abs/2308.07074>
