# 雅思 AI 自学系统设计文档

Nov 18, 2026 · @Ally

## 1. 概述

本系统是一个面向雅思自学的 AI tutor：以雅思知识图谱为底座，用三路独立 RAG 提供证据，由多 Agent 任务链自动完成「出题 → 作答分析 → 评分 → 反馈」闭环，并支持文本与语音两种作答。

**目标**

- 学生在无老师的情况下完成四科练习，得到接近考官标准的分项分数与可执行的改进建议。
- 写作、口语给出四项官方维度的分数（Band 0–9，0.5 步长），且每条扣分理由可追溯到评分描述或范文证据。
- 根据学生的薄弱点（知识图谱节点掌握度）个性化地出题与推荐复习内容。

**范围**

- 一期：写作 Task 1/2、口语 Part 1–3 的出题、评分与反馈；阅读、听力只做题目检索与解析生成。
- 不做：真实考试监考、官方成绩认证、内容版权分发（真题仅用于内部检索）。

**设计原则**

1. **考试无关的核心 + 考试相关的配置**：Agent、RAG 引擎、评分框架不写死雅思；评分标准、题型、图谱 schema 由「考试包」提供，便于迁移到托福。
2. **证据驱动**：任何分数与反馈都要附带检索到的证据（评分描述条目、相似范文、图谱节点），减少 LLM 幻觉。
3. **模型打分 + LLM 解释分离**：数值分数由可校准的回归模型给出，LLM 只负责解释与反馈，保证分数稳定可复现。
4. **可观测**：每次测评保存完整轨迹（检索结果、模型分、LLM 输出），用于误差分析与人工复核。

## 2. 整体架构

系统分四层：学生端 → Agent 编排层 → 能力层（三路 RAG、知识图谱、评分模型）→ 数据与考试包。只有最底层的考试包与雅思绑定。

&#91;embedded content: 系统分层架构 · 4 层、7 个 Agent\]

Orchestrator 调度六个专职 Agent 依次完成「规划 → 出题 → 分析 → 评分 → 反馈 → 建模」，学生建模后自动回到规划形成闭环；各 Agent 按需调用能力层，评分不一致时 Scorer 会回调 Analyzer 复核（见第 5.3 节）。

## 3. 雅思知识图谱

知识图谱是全系统的公共坐标系：题目、语料、学生错误、掌握度都挂在同一组节点上，三路 RAG 用它做过滤与扩展，学生模型用它记录薄弱点。

### 3.1 节点类型

| 节点类型 | 关键属性 | 示例 |
| --- | --- | --- |
| Skill（科目） | name | Writing, Speaking, Listening, Reading |
| Criterion（评分维度） | name, skill, exam | Task Response, Coherence & Cohesion, Lexical Resource, Grammatical Range & Accuracy, Fluency & Coherence, Pronunciation |
| BandDescriptor（评分描述） | criterion, band, text | GRA Band 7：使用多种复杂结构，大量句子无错 |
| GrammarPoint（语法点） | name, level(CEFR), pattern, common\_errors | 定语从句、虚拟语气、主谓一致 |
| Topic（话题） | name, parent, keywords | Education → Online learning；Environment → Climate change |
| EssayStructure（写作结构） | task\_type, paragraphs, template | Opinion； Discuss both views；Problem–Solution；Task 1 Line graph |
| ListeningTheme（听力主题） | section, scenario, question\_types | Section 1 租房登记；Section 4 学术讲座 |
| QuestionType（题型） | skill, name, format | T/F/NG、Matching headings、Map labelling、Part 2 Cue card |
| Vocabulary（词汇/搭配） | lemma, level, collocations | mitigate the impact of |
| ErrorType（错误类型） | category, linked\_point | 冠词遗漏 → 冠词用法 |

### 3.2 关系

| 关系 | 起点 → 终点 | 用途 |
| --- | --- | --- |
| ASSESSED\_BY | Skill → Criterion | 确定评分维度 |
| HAS\_DESCRIPTOR | Criterion → BandDescriptor | 评分 RAG 的按维度检索 |
| EVIDENCES | GrammarPoint / Vocabulary → Criterion | 把语法、词汇问题映射到扣分维度 |
| PREREQUISITE\_OF | GrammarPoint → GrammarPoint | 规划学习路径 |
| SUBTOPIC\_OF / RELATED\_TO | Topic → Topic | 话题扩展与相似话题推荐 |
| SUITS | EssayStructure → QuestionType | 为写作题匹配结构模板 |
| APPEARS\_IN | Topic / ListeningTheme → Question | 把题目挂到图谱 |
| INDICATES | ErrorType → GrammarPoint | 从错误反推薄弱语法点 |
| MASTERY（动态） | Learner → GrammarPoint / Topic / Criterion | 学生掌握度，属性 p\_mastery、last\_seen、evidence\_count |

### 3.3 构建流程

1. **种子本体**：人工录入官方公开的评分描述（写作、口语各 4 维 × Band 0–9）、题型列表、常见写作结构，约 200–300 个节点。
2. **语法点**：以 CEFR 语法表或英语语法教材目录为骨架，结合 ERRANT 错误类型建立 ErrorType → GrammarPoint 映射。
3. **话题与听力主题抽取**：用 LLM 对真题与口语题库做结构化抽取（话题、子话题、关键词、题型），再用嵌入聚类合并同义节点。
4. **人工校对**：抽取结果经置信度排序，低置信度关系交人工审核。
5. **增量更新**：新题入库时自动挂节点；学生作答后更新 MASTERY 边。

存储建议：Neo4j（图结构与路径查询），每个节点同时存一份嵌入向量，支持「向量召回 → 图扩展」的 GraphRAG 式检索。

## 4. 三路 RAG：数据 schema 与检索策略

三路 RAG 各自独立建索引、独立演进，对外暴露统一的 `retrieve(query, filters, k)` 接口；它们共享知识图谱的节点 ID 作为过滤字段，由上层 Agent 决定调用哪几路、如何合并。

| RAG | 知识源 | 服务于 | 切分粒度 |
| --- | --- | --- | --- |
| 语料 RAG | 真题、题库、阅读听力原文、高分范文 | 出题、解析生成、例句引用 | 段落级（200–400 tokens），题目级整体保留 |
| 评分 RAG | 评分描述、带分数的作文与口语转写、考官评语 | 评分校准、扣分理由 | 描述按「维度 × Band」一条；样本按整篇 + 段落双粒度 |
| 话题 RAG | 话题节点、话题词汇与观点库、口语题库 | 话题引导、内容丰富度反馈、推荐练习 | 话题级词条 + 观点条目 |

### 4.1 语料 RAG：CorpusChunk

```json
{
  "chunk_id": "ielts-w2-2023-05-a#p2",
  "exam": "ielts",
  "skill": "writing",
  "source_type": "real_exam | question_bank | model_answer | passage | transcript",
  "question_id": "ielts-w2-2023-05-a",
  "question_type": "opinion",
  "topic_ids": ["topic.education.online"],
  "grammar_ids": ["gp.relative_clause"],
  "cefr": "B2",
  "band": 7.0,
  "text": "...",
  "embedding": [0.0],
  "license": "internal_only",
  "year": 2023
}
```

检索策略：混合检索（BM25 + 稠密向量）→ 按 exam / skill / question\_type / topic\_ids 元数据过滤 → 交叉编码器重排；出题时对结果做 MMR 去重，避免生成题与真题过度相似。

### 4.2 评分 RAG：RubricEntry 与 ScoredSample

```json
{
  "entry_id": "ielts.writing.GRA.7",
  "exam": "ielts",
  "skill": "writing",
  "criterion": "GRA",
  "band": 7,
  "descriptor": "uses a variety of complex structures ...",
  "key_features": ["complex structures", "frequent error-free sentences"]
}
```

```json
{
  "sample_id": "ws-000123",
  "exam": "ielts",
  "skill": "writing | speaking",
  "task": "task2",
  "prompt_id": "ielts-w2-2023-05-a",
  "response_text": "...",
  "audio_uri": null,
  "scores": {"TR": 6.5, "CC": 7.0, "LR": 6.5, "GRA": 6.0, "overall": 6.5},
  "rater": "official | teacher | model",
  "comments": "...",
  "embedding": [0.0]
}
```

检索策略：用模型初评分数作为条件，检索「同题型、分数 ±0.5」的相似样本（k≈5），再取相邻两个 Band 的评分描述，供评分 Agent 做「为什么是 6.5 而不是 7」的对比式解释。

### 4.3 话题 RAG：TopicEntry

```json
{
  "topic_id": "topic.environment.climate_change",
  "exam": "ielts",
  "parent_id": "topic.environment",
  "skills": ["writing", "speaking"],
  "keywords": ["carbon emissions", "renewable energy"],
  "collocations": ["curb emissions", "pose a threat to"],
  "arguments": [{"stance": "pro", "point": "...", "example": "..."}],
  "speaking_prompts": ["Do you think individuals can help ...?"],
  "frequency": 0.08,
  "embedding": [0.0]
}
```

检索策略：先用向量召回入口话题，再沿知识图谱的 SUBTOPIC\_OF / RELATED\_TO 扩展 1 跳（GraphRAG），用于判断学生是否切题、论证是否充分，并推荐话题词汇。

### 4.4 结果融合

上层 Agent 收到的是统一的 `Evidence` 列表：`{source: corpus|rubric|topic, id, text, score, meta}`。多路结果用 RRF（Reciprocal Rank Fusion）合并排序后放入上下文，每条证据保留 ID，反馈中的每个论断都引用证据 ID。

## 5. 多 Agent 任务链

任务链由一个 Orchestrator 和 6 个专职 Agent 组成，用 LangGraph 的状态图编排：Agent 之间只通过共享的 `SessionState` 交换数据，任何 Agent 都可以通过返回 `next` 请求重新调用上游（自我调用与协作）。

### 5.1 Agent 职责与接口

| Agent | 职责 | 输入 | 输出 | 调用的知识源 / 工具 |
| --- | --- | --- | --- | --- |
| Orchestrator | 解析学生意图，选择流程，调度并整合各 Agent 结果 | 学生请求、LearnerProfile | 执行计划、最终报告 | 全部 Agent |
| Planner（学习规划） | 根据掌握度选择下一个练习目标（话题、题型、语法点、难度） | LearnerProfile | PracticeTarget | 知识图谱、话题 RAG |
| Question Generator（出题） | 检索相似真题后生成新题与参考答案，并做去重与质量自检 | PracticeTarget | Question（含参考答案、解析、图谱标签） | 语料 RAG、话题 RAG |
| Response Analyzer（作答分析） | 语音转写与特征提取；语法错误定位；结构、切题分析 | Question、文本或音频 | AnalysisReport（错误列表、特征向量、转写） | Whisper、LanguageTool / ERRANT、话题 RAG |
| Scorer（评分） | 调用评分模型得分，用评分 RAG 校准并为每项分数给出证据 | AnalysisReport | ScoreCard（分项分、置信区间、证据 ID） | 评分模型、评分 RAG |
| Feedback Coach（反馈） | 生成可执行的改进建议、改写示例、推荐复习内容 | ScoreCard、AnalysisReport | Feedback | 三路 RAG、知识图谱 |
| Learner Modeler（学生建模） | 更新图谱上的掌握度，记录错误历史 | ScoreCard、AnalysisReport | LearnerProfile（更新后） | 知识图谱、BKT 或 DKT 模型 |

### 5.2 核心数据结构

```python
class SessionState(TypedDict):
    exam: str                 # "ielts" | "toefl"
    learner: LearnerProfile
    target: PracticeTarget | None
    question: Question | None
    response: Response | None     # text 或 audio_uri
    analysis: AnalysisReport | None
    score: ScoreCard | None
    feedback: Feedback | None
    evidence: list[Evidence]      # 各 Agent 累积的 RAG 证据
    trace: list[StepLog]          # 可观测性
    retries: dict[str, int]       # 自我调用次数上限

class ScoreCard(BaseModel):
    criteria: dict[str, float]    # {"TR": 6.5, "CC": 7.0, ...}
    overall: float
    confidence: dict[str, tuple[float, float]]
    rationale: dict[str, list[str]]   # 每项 -> 证据 ID
    model_version: str
```

### 5.3 自我调用与协作规则

- **出题自检**：Question Generator 用语料 RAG 检查新题与真题的相似度，超过阈值或不符合题型规范则重新生成，最多 2 次。
- **评分复核**：模型分与 LLM 根据评分描述给出的分数相差 > 1 Band，或置信区间过宽时，Scorer 要求 Response Analyzer 补充分析（如重新对齐音频），再评一次；仍不一致则标记「待人工复核」。
- **反馈一致性**：Feedback Coach 的每条建议必须指向 ScoreCard 中一项扣分与一条证据，没有证据的建议被 Orchestrator 丢弃。
- **闭环**：Learner Modeler 更新后，Orchestrator 可直接触发 Planner 生成针对性的下一题，实现全自动的「练 → 评 → 补」循环。

各 Agent 的输入输出都是 Pydantic 模型，LLM 调用一律用结构化输出（JSON schema），便于单独测试与替换模型。

## 6. 评分模型融合方案

分数由可训练、可校准的回归模型给出，GPT 类 LLM 只负责「引用证据解释分数」并作为一致性复核信号，不直接决定最终分。

### 6.1 写作：BERT 语义特征 + GPT 评分解释

1. **编码**：DeBERTa-v3 编码「题目 + 作文」，取 \[CLS\] 与段落级平均池化（参考多尺度 BERT：词、句、篇三层表示）。
2. **手工特征**：词数、词汇多样性（MTLD）、学术词比例、句长与从句密度、连接词使用、语法错误密度（按 ERRANT 类型）、题文相关度（与题目及话题 RAG 结果的嵌入相似度）。
3. **多任务回归头**：同时预测 TR / CC / LR / GRA 四项，总分按官方规则从四项平均后取整到 0.5。
4. **评分 RAG 校准**：检索相似的已评分样本，用其分数的加权平均作为 k-NN 先验。
5. **GPT 解释与复核**：LLM 输入作文、模型分、相邻 Band 的评分描述与相似样本，输出每项的依据与一个独立判断分。

最终分数的融合（对每个维度 c 分别计算）：

```latex
\hat{s}_c = \alpha \, s_c^{\mathrm{model}} + \beta \, s_c^{\mathrm{kNN}} + \gamma \, s_c^{\mathrm{LLM}}, \quad \alpha + \beta + \gamma = 1
```

权重在验证集上用线性回归（stacking）学出，预期 α 最大。三个来源分歧过大时触发 5.3 节的「评分复核」。置信区间用 MC Dropout 或分位数回归给出。

### 6.2 口语：Whisper ASR + 韵律特征回归

| 口语维度 | 主要特征 | 来源 |
| --- | --- | --- |
| Fluency & Coherence | 语速（词/分）、发音时长比、平均停顿长度与位置（句内 vs 句间）、填充词与自我修正次数、语流长度、话语标记词 | WhisperX 词级时间戳 + 转写文本 |
| Lexical Resource | 与写作相同的词汇特征、话题词覆盖率 | 转写文本 + 话题 RAG |
| Grammatical Range & Accuracy | 从句密度、错误密度 | 转写文本 + ERRANT |
| Pronunciation | 音素发音准确度（GOP）、音高范围与变化、重音与节奏、ASR 置信度 | Montreal Forced Aligner / wav2vec2、parselmouth（Praat） |

模型结构：文本特征走与写作同样的 DeBERTa 编码，韵律与发音特征走梯度提升树（LightGBM）或小型 MLP，最后一个多任务回归头输出四项分。发音部分先在 speechocean762（带准确度、流利度、韵律人工分）上预训练，再用自建的雅思口语标注集微调。

注意：Whisper 会自动“纠正”语法与忽略填充词，需要使用逐字（verbatim）提示词或保留低置信度 token，否则会高估语法与流利度分。

### 6.3 评分指标

- 主指标：QWK（二次加权 Kappa）与人工分的 Pearson 相关系数。
- 业务指标：与人工分相差 ≤ 0.5 Band 的比例（精确一致 + 相邻一致）。
- 解释质量：反馈中引用证据的比例、教师按 1–5 分对反馈有用性的评价。

## 7. 托福等考试的扩展点

迁移到新考试只需要新增一个「考试包」（Exam Pack），不改 Agent 与 RAG 引擎代码；所有数据表、索引、图谱节点都带 `exam` 字段做隔离。

### 7.1 考试包内容

```yaml
exam: toefl
scale: {min: 1, max: 6, step: 0.5}     # 2026 新版 1–6 分制，以 ETS 官方公告为准
skills:
  writing:
    tasks: [build_sentence, write_email, academic_discussion]
    criteria: [development, organization, language_use]
    overall_rule: rubric_0_5_to_scaled   # 与雅思的四项平均不同
  speaking:
    tasks: [listen_and_repeat, take_an_interview]
    criteria: [delivery, language_use, topic_development]
rubric_source: rubrics/toefl/*.json
kg_schema_ext: kg/toefl_ext.cypher    # 新增节点：托福题型与学术、校园场景话题
prompts: prompts/toefl/
scoring_models: {writing: toefl-w-v1, speaking: toefl-s-v1}
```

### 7.2 可替换的接口

| 扩展点 | 接口 | 托福需要做的事 |
| --- | --- | --- |
| 分数制与总分规则 | `ScoreScale` | 2026 新版 1–6 分制（过渡期同时报告 0–120），以 ETS 官方公告为准 |
| 评分维度与描述 | `RubricProvider` | 导入 ETS 公开评分标准，写入评分 RAG |
| 题型定义 | `TaskSpec` | 按 2026 新版题型定义：Build a Sentence、Write an Email、Academic Discussion、Listen and Repeat、Take an Interview 等 |
| 知识图谱 schema | `KGSchemaExtension` | 复用语法、词汇节点，新增托福题型与学术场景话题 |
| 评分模型 | `ScoringModel` 注册表 | 编码器与韵律特征复用，只重训回归头 |
| 提示词 | `PromptTemplate` 按考试分目录 | 重写出题与反馈提示词 |

### 7.3 可直接复用的部分

- 语法点、词汇、错误类型子图（与考试无关）。
- Whisper 转写、韵律与发音特征提取、DeBERTa 编码器。
- 全部 Agent 与编排逻辑、学生掌握度模型。

同一框架也可以扩展到 PTE、Duolingo English Test、四六级，工作量主要在评分数据的收集与标注。

## 8. 技术栈、数据来源与里程碑

### 8.1 技术栈

| 层 | 选型 | 备注 |
| --- | --- | --- |
| 前端 | Next.js + Web Audio 录音 | 机考式作答界面 |
| 后端 API | FastAPI | 异步任务用 Celery 或 Arq |
| Agent 编排 | LangGraph | 状态图、重试、人工介入节点 |
| LLM | Claude 或 GPT 类模型；本地可选 Qwen | 结构化输出 |
| 向量库 | Qdrant 或 Milvus | 三路 RAG 各一个 collection |
| 全文检索 | Elasticsearch / OpenSearch（BM25） | 与向量混合检索 |
| 知识图谱 | Neo4j | 节点含嵌入，支持 GraphRAG |
| 嵌入与重排 | bge-m3、bge-reranker | 中英双语 |
| 评分模型 | DeBERTa-v3、LightGBM | PyTorch 训练 |
| 语音 | WhisperX、Montreal Forced Aligner、parselmouth | 转写、对齐、韵律 |
| 语法错误 | LanguageTool、ERRANT | 错误定位与分类 |
| 业务数据 | PostgreSQL + 对象存储 | 作答、音频、分数、轨迹 |
| 可观测 | Langfuse 或 LangSmith | Agent 轨迹与评测 |

### 8.2 数据来源

| 用途 | 数据 | 注意事项 |
| --- | --- | --- |
| 写作评分训练 | [KevSun/IELTS\_essay\_scoring](https://huggingface.co/KevSun/IELTS_essay_scoring) 的训练数据与模型、Kaggle 雅思作文集、ELLIPSE、ASAP | 确认许可证；维度需映射到雅思四项 |
| 写作基线模型 | [star092304/ielts-writing-task2-debertav3base](https://huggingface.co/star092304/ielts-writing-task2-debertav3base) | 可直接做第一版对照 |
| 口语发音评分 | speechocean762、L2-ARCTIC | 只覆盖发音与流利度，缺少雅思四项分 |
| 雅思口语分数 | 自建标注集 | 需要有资质的教师标注，是最大的数据缺口 |
| 评分描述 | 雅思官方公开的写作、口语评分描述 | 人工录入并结构化 |
| 题库与语料 | 真题、公开题库、[langfens-ielts-dataset](https://github.com/minkhoaa/langfens-ielts-dataset) | 真题版权归属各方，仅作内部检索，生成内容不大段复制 |

### 8.3 里程碑

1. **M1 数据与图谱**：录入评分描述与题型，建立图谱种子本体；三路 RAG 索引打通。
2. **M2 写作闭环**：出题 → 作答 → 评分 → 反馈的写作全链路，评分模型 QWK 达到可用水平。
3. **M3 口语链路**：Whisper 转写 + 韵律特征 + 口语评分模型，开始自建口语标注集。
4. **M4 个性化**：学生掌握度建模、Planner 自动推题、学习报告。
5. **M5 可扩展性验证**：用托福考试包跑通一条写作链路，验证「只加配置不改代码」。

### 8.4 待定问题

- 雅思口语的人工标注分数从哪里来，需要多少条才够微调？
- 真题语料的使用范围与版权边界如何界定？
- LLM 选型：云端模型还是本地部署（成本、隐私、延迟的取舍）？

### 参考资料

- [HKUDS/DeepTutor](https://github.com/HKUDS/DeepTutor)：个性化 tutor 的整体架构
- [GeminiLight/gen-mentor](https://github.com/GeminiLight/gen-mentor)：多 Agent 学习规划
- [cct2277256745-source/draftloop-ielts-writing](https://github.com/cct2277256745-source/draftloop-ielts-writing)：评分细则 + RAG 校准
- [KaichenCurry/ielts-speaking-ai](https://github.com/KaichenCurry/ielts-speaking-ai)：Whisper + RAG 口语评测
- [Shpaldik/OpenIELTS-AI](https://github.com/Shpaldik/OpenIELTS-AI)：雅思评估核心
- [lingochamp/Multi-Scale-BERT-AES](https://github.com/lingochamp/Multi-Scale-BERT-AES)：多尺度 BERT 作文评分
- [PACLIC 2024 雅思自动评分论文](https://preview.aclanthology.org/moar-dois/2024.paclic-1.36.pdf)
