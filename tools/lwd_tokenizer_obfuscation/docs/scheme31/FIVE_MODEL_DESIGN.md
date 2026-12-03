# 方案3.1 五模型分词算子适配设计与一致性论证

本轮可以把新增模型所需工作集中到来源导入、BPE 模式、Guidance 分词算子导出和原生输出选择四个公共模块。模型名称只标识资产，不决定算法分支。新模型的有效 tokenizer 流水线若完全由已实现算子组成，可在不新增模型代码的情况下生成制品；出现新的算子、组合语义或原生 loader 时，仍需补充公共适配。不能由五个模型验证推导出任意 tokenizer 都可直接加载。

保持当前 132 字节可动子集，不更换 π；策略族历史名称 `jf_casefold_cjk134` 不等于实际可动数量。保持 XGrammar 0.2.8 / llguidance 1.7.6 核心不变，不扩大 vLLM 原生后端支持范围，不新增“schema 尚未证明”门禁。Kimi-K3 的原生 Guidance 路径不支持其 slow tokenizer，因此本轮只测试其 XGrammar 路径。五模型共 9 个原生可达组合，另一个格子记录 `NATIVE_UNSUPPORTED`，不能计作成功生成或混淆失败。

本轮代码待用户检查，尚未提交。冻结后的验证汇总见 FIVE_MODEL_REPORT.md 与 FIVE_MODEL_RESULTS.json；本设计不提供原模型权重、真实 MTP、多模态前向或部署性能结论。

## 1. 来源与实际算子范围

| 模型 | 固定官方 revision | 全模型 ID 宽度 | 原生有效流水线与本轮增量 |
|---|---|---:|---|
| Qwen3.8-27B | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | 248320 | NFC → 既有 Qwen Split → ByteLevel BPE；新快照分词核心与此前绑定快照相同，更新外部模板及配置绑定 |
| DeepSeek-V4-Flash | `60d8d70770c6776ff598c94bb586a859a38244f1` | 129280 | identity → 三个顺序 Split → ByteLevel BPE；复用前轮适配，继续保留 added 两次匹配、重叠 ID 和控制角色 |
| GLM-5.3 | `ba32f8c19c8738e2c57c71798c601d477a7bf844` | 154880 | identity → 含局部 `i` 的 Split → ByteLevel BPE；`ignore_merges=true` 必须保留整片段词表直查优先级 |
| MiniMax-M3 | `8f11016727d9e05be3ca12d45ce8ad88ccb2bafe` | 200064 | NFC → Unicode 类及局部 `i` 的 Split(Removed, invert=true) → ByteLevel BPE；保留 Split 行为参数及原生加载后 identity TemplateProcessing |
| Kimi-K3 | `1f5d44f794ef598de7b6f529ef7923729b7e5408` | 163840 | 官方 Python wrapper + tiktoken rank BPE + 原生分块/特标权限；可信侧复用完整原生编码，云端逐普通 token 混淆片段重编码 |

这里“有效流水线”指 vLLM 原生 loader 实际返回对象所携带的语义。原始 `tokenizer.json` 是来源文件，不能替代加载后的 snapshot。例如 MiniMax 原始文件的 postprocessor 为 null，但 HF 实际加载后可能安装只保留输入 ID 的 TemplateProcessing。只检查原 JSON 会漏掉该层，笼统拒绝所有 TemplateProcessing 又会误拒原生可用配置。

Qwen3.8 的官方发布时间为 2026-08-14。其官方 `model_type=qwen3_5` 是架构实现复用，不能据此把资产写成 Qwen3.5。新旧 revision 的 tokenizer 核心相同，也不能省略独立的配置、外部模板和来源绑定。来源详情见 [官方资产清单](FIVE_MODEL_ASSETS.json)、[年度家族调查](FIVE_MODEL_YEAR2026.md)。

## 2. 为什么原生通常无需逐模型改后端

原生 vLLM 先按 `tokenizer_mode`、模型配置和注册 loader 获得 tokenizer，再通过后端的统一适配入口导入。模型如果使用已有分词引擎及算子，新配置通常只是数据；不会为每个模型复制 JSON Schema 或 Grammar 编译器。

| 环节 | XGrammar 原生职责 | Guidance 原生职责 | 混淆方案额外要求 |
|---|---|---|---|
| 来源加载 | 使用原生 tokenizer；特定引擎保留原生入口 | 检查支持的 tokenizer 类型，再导入实际 HF/Tekken 引擎 | 仍使用原生加载，额外绑定有效配置、源文件和依赖版本 |
| 词表导入 | TI 导入各 ID 对应字节及 EOS 等元数据；不执行完整文本 encode | LLTokenizer 除逐 ID 字节外，还具有 canonical encode 回调 | 逐 ID 字节应用相同 π，保留 ID、真实 special 分类、padding 和控制角色 |
| 约束运行 | Matcher 根据 TI 字节及编译产物生成 mask | 除词表匹配，还可能在 forcing 中重新分词 | XGrammar 不需要云侧完整 canonical encode；Guidance 必须另证回调与原生共轭 |
| 普通输入 | vLLM tokenizer 完成 encode | 同左 | 可信域先处理原生语义，云端只接收混淆片段/控制 ID，不能直接把原文交给云端原生 tokenizer |
| 输出 | 由 vLLM 选择 Fast/Slow 增量 decoder | 同左 | 复用相同选择和停止逻辑，提供混淆字节视图；只逐 ID 字节相同仍不足以覆盖 decoder 状态行为 |

Guidance 的 oracle 必须是 llguidance 1.7.6 实际导入的 tokenizer。其内嵌 Rust tokenizers 0.21.2 与本地 Python tokenizers 0.23.2 不同；导入还会移除 Prepend normalizer、调整 Metaspace prepend。这里列出这一原生机制用于说明边界，不表示本轮已经支持全部 Prepend/Metaspace 组合。

Kimi 的原生 XGrammar 能导入 `tiktoken.model`；固定 vLLM Guidance 类型检查不接受其 slow tokenizer。虽然其他公开库接口可能允许构造 tiktoken tokenizer，本轮按用户要求不绕开原生能力边界，不添加桥接开关。

## 3. 最小实现与全面泛化的区别

本轮实现以算子能力而非型号分派。已存在的通用机制继续复用，新增范围如下。

| 工作项 | 本轮最小实现 | 全部原生可达 tokenizer 所需额外工作 |
|---|---|---|
| 来源描述 | HF 有效 snapshot；tiktoken ranks、pattern、special 与依赖版本 | 其他原生 loader 的明确描述接口，包含隐藏状态及加载后覆盖 |
| BPE | 原 merge-order；`ignore_merges` 整段优先查询；tiktoken token-rank 和左侧优先平局规则 | dropout、byte fallback、子词前后缀等不同算法语义分别适配 |
| 可信 HF 输入 | 复用原生 normalizer、pretokenizer；按既有 added 顺序生成片段 | 新 added flags、插入/重排 ID 的 postprocessor、特殊成对输入等 |
| Guidance canonical | identity/NFC、已支持 Sequence/Split/ByteLevel；新增 scoped/global i、Split behavior/invert | 其余 normalizer、Metaspace/ByteFallback、未知 flags、其他 decoder 等完整组合 |
| 非 HF 输入 | Kimi 类原生 tiktoken encode → 逐普通 token 混淆段 | 其他非 HF 引擎可用同一策略，但须确认公开单 token bytes、特殊权限及输出语义 |
| 输出 | 按原生实际 Fast/Slow 选择；新增 slow byte decoder 的 added/special 分类视图 | 其他有状态 decoder、额外清洗规则及其停止语义 |
| 后端能力 | XGrammar/Guidance 原生可达范围；不支持候选显式标记 | Outlines/LMFE 或其他 tokenizer adapter 的独立设计与验证 |

因此，“新模型零新增代码”是已支持算子闭包内的性质，不是对模型文件任意内容的承诺。配置驱动 registry 可继续把导入、能力检查、转译、运行适配逐层拆开；当前已实现的是受限算子组合与公共 loader 适配，不能改名就称为完整任意算子 registry。

不支持的 tokenizer 部署算子应在离线生成或启动装配时明确报错。这是避免生成错误制品，与在线因“schema 未证明”拒绝请求不同。请求约束仍进入原生编译流程，保留原生失败和混淆差异的真实证据。

工程量按已有当前基础、单名熟悉代码的工程师估计：本次五个实际 tokenizer 的原生可达范围约 2–4 工程周，包括 BPE/Split/tiktoken、输出和回归；固定 vLLM 两后端原生实际接纳且语义有效的内置组合，初步约 8–14 工程周。后者还包含 registry/组合 IR、完整 added flags、更多 normalizer、原生可达 Unigram/专门 loader、增量输出与组合 fuzz。它们是方案工作量估计，不是已投入工时或交付承诺；共享部分不能机械相加。任意插件或任意 custom tokenizer 没有有限的“全面自动覆盖”工期上界。分项依据见 [原生算子审计](FIVE_MODEL_NATIVE_OPERATORS.md)，原生本就拒绝的组合不列入补齐范围。

## 4. 模块与接口

| 模块 | 主要接口/数据 | 修改目的 |
|---|---|---|
| `reference.py` | `load_reference`、`is_id_preserving_postprocessor`、BPE options | 从原生有效配置导入；允许 ID 不变的 TemplateProcessing，保留 `ignore_merges` |
| `scheme31_tiktoken_source.py` | `load_bound_native_tokenizer`、`load_tiktoken_reference`、`token_ids_to_segments` | 统一 tiktoken 来源、rank、特标及依赖绑定；不仿造 HF merge 表语义 |
| `bpe.py` / `runtime.py` / `build.py` | rank kind、整段查询、运行制品 | 保留 merge-order/token-rank 两种优先级；同一 ID 仍映射到对应混淆字节 |
| `frontend.py` | `prepare_text`、`prepare_native_chat` | HF 复用原生归一化/预分词；tiktoken 路径调用完整原生编码及原生 chat tokenize=true |
| `scheme31_guidance_tokenization.py` | 离线 canonical 制品生成、运行时 callback | 对实际原生引擎枚举的字符集合做 π 像；保留 Split flags、behavior、invert |
| `scheme31_detokenizer.py` | `build_text_config(..., source_dir=...)`、输出上下文 | 按 `uses_fast_detokenizer(native)` 的结果导出输出类型和必要 ID 集合，复用原生 Fast/Slow 增量逻辑 |
| backend artifacts/router/startup | `native_supported` 候选描述、原生选择及绑定 | auto 不因混淆 facade 的类型改变原模型后端能力；原生不支持 Guidance 的模型不生成该 canonical 制品 |
| rewriter/registration | 原生 stop context | 按 SamplingParams 的有效 EOS 并集处理，而非把 tokenizer EOS 与 generation EOS 强行视为相同 |
| `validate_scheme31_tokenizer_matrix.py` | matrix 配置、tiny/prepare/verify、每模型 run.json | 统一生成全词表小网络及证据，允许原生可达后端子集，未支持组合单列 |

本轮设计不要求修改 XGrammar 或 llguidance 核心。vLLM 继续使用既有方案3.1 hook、原生单后端实例、编译缓存及请求错误边界；最终改动文件清单应由冻结后的 diff 核实，不能把此表当作最终行数统计。

云侧 `MixedVllmTokenizer.from_pretrained` 允许继承原生配置中的布尔 `trust_remote_code`，但不把该值传给 HF 或动态源码加载器。该入口始终读取绑定的本地混淆 JSON；revision 仍只允许 None。否则 Kimi 的可信原生来源需要 True，而云侧在进入后端前就会误拒同一配置。此保证只针对混淆 tokenizer 工厂，不扩大为整个模型网络加载过程的源码策略。

`scheme31_detokenizer.parse_text_config` 统一校验输出小配置，由输出视图和 `service_guard.TextStopBinding` 共同调用。原HF配置不包含可选字段；Kimi包含 `native_output` 的slow类型与两个ID集合。新增字段若只同步输出视图、不同步服务入口，原生模型已加载后仍会被旧白名单拒绝。共享解析器检查结构，小字段绑定和词表成员关系仍留在各自原有生命周期，不引入请求级全量词表扫描。

运行时选择 HF 或 tiktoken 适配以已绑定的实际 BPE rank kind 为准，不以目录里是否碰巧存在 tiktoken.model 为准。一个 HF tokenizer 目录可以同时保留该辅助文件；仅看文件名会把原生 fast 来源错送 slow loader。文件绑定负责身份，实际算法元数据负责选择路径。

## 5. 离线与在线数据流

### 离线可信域

1. 固定官方 revision，下载 tokenizer、配置、模板及必要已审源码；不下载原模型权重。读取并核对逐文件 SHA。
2. 使用 vLLM 原生 tokenizer loader 获得有效对象，导出统一来源描述。HF 取有效 snapshot；tiktoken 取实际 Encoding ranks、pattern、special 及独立依赖版本。
3. 根据能力选择已有转换器，以同一 π 改写普通 token 字节、merge/rank 引用和输出视图。ID、模型宽度、special/control ID 保持原值。
4. 对原生可达 Guidance 导出 canonical 组合算子；其 Unicode 集合/NFC oracle 仅在可信离线执行。Kimi Guidance 描述为原生不支持，不创建替代桥接。
5. 公共 tokenizer/text 制品按内容共享，后端小配置分别生成。π 仅在可信目录，云制品只有绑定信息和执行所需混淆数据。
6. 在测试中生成与官方完整 ID 宽度一致的随机小网络，同模型 A/B 使用完全相同的权重和 generation 配置。它是分词/采样联调替代网络，不是正式模型实现。

### 在线可信域及云侧

HF 输入：`原文 → 原生 added/normalizer/pretokenizer → π(普通片段)+added ID事件 → 云端 mixed BPE → 原 ID序列`。

tiktoken 输入：`原文/原生 chat 结构 → 官方完整 encode → 每个普通 token 的 π(bytes)+special ID事件 → 云端逐段整词查询/BPE → 原 ID序列`。

第二条与 HF 路径不同：可信侧已完成完整分词；逐 token 片段保留原分界，禁止云端跨段重新合并。它仍发送混淆普通字节而非普通明文，但不声称分词算力全部移到云侧。Kimi chat 必须调用原生 `apply_chat_template(tokenize=True)`，保持 user/tool 文本和结构段各自的 special 权限，不能先整体渲染后用 `allowed_special=all` 编码。

有约束请求继续执行：`原 schema 原生选择后端 → 对该后端改写 schema → 携带既有 route → 云端同后端原生编译 → mask/采样`。普通请求不触发文法初始化。auto 的首个约束可触发 XGrammar 选择，后续复用同一实例；不新增按每个 schema 切换后端。

输出为 `选中 ID → 原生 Fast/Slow 增量流程使用混淆视图 → 混淆输出 → 可信域 π逆还原`。影响停止、过滤特殊 ID、增量 UTF-8 的行为必须对齐；只影响返回包装的部分继续复用已有边云边界。

## 6. 一致性论证

令 Φ 为 π 对合法文本字节串的逐字节作用。当前 132 子群保持所需 UTF-8 结构；不把任意 256 字节置换的性质套用到本轮。ID 域使用恒等映射。每个算子须满足带类型的共轭关系：`F′(ρ输入(x)) = ρ输出(F(x))`。分段序列的表示映射保持片段数量、边界和顺序；added/control 事件保持 ID。逐层关系成立才能合成整个流水线。

### 6.1 BPE 与整段查询

普通词条 bytes 应用双射，ID 和 merge 优先级不变，则一个 pair 在原词表中可合并，当且仅当映射后的 pair 可合并。位置、结果 ID、rank 和平局选择一致，归纳得到相同合并过程。

`ignore_merges=true` 先判断整个片段是否已有词条。双射保持命中与不命中；命中返回同一 ID，未命中才进入同构 BPE。漏掉这一步不能由上述 merge 证明补救。

tiktoken 的合并优先级来自结果 token rank，多个不同拆分可以具有相同结果 rank；不能套用“每条 merge rank 唯一”的 HF 检查。保留全部有效拆分及原生平局规则。当前 Kimi 普通在线输入已按原生 token 切段，每段必然命中整段词表，因此云端返回原 ID；这个直接证明不要求在云端复制 Kimi 的全部 regex 与长串分块逻辑。

### 6.2 Guidance Split 与 canonical callback

对原子谓词使用实际原生引擎给出的单标量集合 S，转为 Φ(S)，而不是直接映射类的两个端点。有效大小写 flags 在各组作用域中计算；在启用 i 时先展开原生接受集合，再映射，并移除生成 atom 的 i，避免对混淆字母重复 casefold。取反、交集、差集必须按整体原子语义处理。

分组、量词、分支顺序和已支持断言结构保持，Split 的 behavior/invert 原样导出，得到对应的匹配区间及保留/丢弃/合并顺序。多个 Split 逐层执行，不能把它们合为一个 OR。NFC 继续使用既有原生共轭分解/排序/组合表，identity 则不变。added 两次匹配的位置及 normalized 属性保持。

这些前提与 BPE 组合后给出当前已支持算子族的 `C′(Φ(s))=C(s)`，满足 Guidance default forcing 对 canonical callback 的要求。未知 tokenizer 算子/flags 不由该证明覆盖；有限随机测试通过也不能扩成任意 Unicode、任意状态的无条件定理。

### 6.3 后端 mask 与 decoder

XGrammar 的必要条件为 `L′=Φ(L)`、每 ID bytes 对应、原生选项及控制 ID 一致。Guidance 还需要 canonical callback 共轭及对应控制状态。已证条件仍需实际完整词表 mask 对照检查 native 索引、slicer、forcing、rollback、终止等优化路径；“语言等价”不能自动证明任意实现优化下所有前缀位图相同。

decoder 必须保留原生选择、added 分段集合、skip-special 集合、UTF-8 缓冲及 stop 流程。tiktoken 输入的 Encoding special 集合、原生 `get_added_vocab()` 和 `all_special_ids` 是三种集合，不能互相替代。有效 tokenizer EOS 与 generation EOS 也是独立角色，由 SamplingParams 合成请求实际 stop 集合。

原生编译/序列化/运行错误应保留分类；双方同样失败只是“未新增差异”，不是有效生成或原生正确性证明。

本轮另缩减了一个原生 XGrammar 缓存反例：同一 compiler 先编译 `Token(15)`，再编译 `Token(64)`，第二个 Matcher 的 mask 仍允许 15，而 `accept_token(64)` 返回 true；独立首编 64 或仅在诊断对照中关闭缓存时，mask 正确允许 64。原生与混淆侧保留相同配置时表现一致。因此本轮的“位图一致”不等于修复了原生缓存缺陷，不能将这些路径计作成功生成。项目不修改原生后端核心，也不在生产配置中默认关闭缓存。

## 7. 如果不改，会出现什么

| 缺失修改 | 具体触发 | 原因及修改后的对应关系 |
|---|---|---|
| GLM `ignore_merges` | 整个预分词片段已在词表中，但常规 merge 过程会得到不同切分 | 原生先直查整词，原实现直接进入 merge；加相同优先查询后，两侧命中同一 ID |
| Split 局部 i | GLM 的 `(?i:'s|'t|'re|...)`、MiniMax 中局部大小写分支 | 只改写字面量无法保持 Unicode 大小写轨道；先按原生轨道展开再映射，保留接受字符集合 |
| Removed/invert | MiniMax 的 `behavior=Removed,invert=true` | 擅自改 Isolated/false 会改变保留与丢弃的片段，后续 BPE 即使正确也输入不同；原样携带行为参数保持原区间选择 |
| identity TemplateProcessing | MiniMax 原生加载后的 single=A，pair=A+B、B type_id=1 | 把所有 TemplateProcessing 当不支持会误拒合法来源；仅识别不插入/重排 ID 的精确形式。本论证不承诺成对输入 token_type_ids 等价 |
| Kimi 完整 native chat | 用户内容包含可拼成模型特标的字符串，而原生消息段禁止识别该 special | 把整体字符串重新编码会改变权限和 ID；可信端保留原生 tokenize=true，再逐普通 token 混淆 |
| tiktoken rank | 同一结果 token 可由多种左右切分形成 | 把 result-rank 当唯一 merge-row 序号会丢边或拒绝；rank kind 独立，保留各有效拆分 |
| EOS 角色区分 | Kimi tokenizer EOS=163585，generation EOS=163586 | 强制相等会误拒；替换其中一个会改变停止条件。保持两角色并按 SamplingParams 并集生成有效上下文 |
| 原生 Slow 输出选择 | Kimi slow tokenizer 的相邻 added、special 和普通文本增量 | 强行 Fast 可能改变空格、跳过和 UTF-8 拼接，从而影响 stop。按原生分支导出集合并使用相同增量逻辑；输出组件测试已通过，最终 HTTP 另行验证 |


两个最小机制反例可以直接说明上述修改不可省略。词表为 `{a:0,b:1,ab:2}` 且 merge 表为空时，普通 BPE 对 `ab` 返回 `[0,1]`，启用 ignore_merges 的原生整段查找返回 `[2]`；词条 bytes 同步置换后，先查整段仍返回 `[2]`。另一个例子是输入片段 `[a,b]` 与单片段 `[ab]`：即使存在 a+b 合并，原生前者为 `[0,1]`、后者可为 `[2]`。因此 Kimi 的逐原生 token 分段边界不能在云端拼接丢失。这是算法反例，不冒称从 GLM 官方词表中抽出的具体业务字符串。

最新 Slow 适配使用 `uses_fast_detokenizer(native)` 的实际判断，Kimi 的 256 个 Encoding special 用于输入事件，16 个 added-vocab ID 用于输出分块，13 个 special ID 用于跳过过滤。云侧视图仅投影混淆 bytes 和这两个输出 ID 集合；普通 bytes 转换使用公开 ByteLevel decoder，prefix 窗口、spaces、stop、minTokens 继续由原生 `SlowIncrementalDetokenizer` 和 detokenizer helper 执行。132 子群与既有替换字符坐标保持相关标量长度、子串位置，结合不变的 ID 集合得到对应的状态分支。组件与 HTTP 结果分别列于本轮验证报告；这些结果不等于全部模板/renderer/parser 路径均通过。

## 8. S3 规格与验收边界

1. 来源：固定 revision、全部实际文件 SHA、有效 tokenizer mode 与 dependency；完整 ID 集合、embedding/head 宽度、padding 不缩减。
2. 单算子：整段命中/未命中、merge 平局、scoped/global i/-i、原生 Unicode 集合、五种 Split behavior/invert、NFC、identity postprocessor、added 两次匹配、special 权限。
3. 完整 encode：中文、代码缩进、CRLF、NFC/非 NFC、emoji、不同文字、数字、全部 added、相邻/嵌入 special、长串分块边界；比较完整 ID 序列，不仅文本恢复。
4. 后端：全词表逐 ID bytes、真实 special 分类、EOS/padding；Guidance canonical 与实际原生引擎对照。mask corpus 包含已证与未证约束，不提前用范围门禁拒绝。
5. 小网络 HTTP：同模型 A/B 权重逐文件相同，完整官方 ID 宽度；普通、SSE、choice、一般 regex、JSON、中文、缩进、stop、max_tokens、缓存重复请求。比较 prompt IDs、所有选中 IDs、恢复文本和 finish_reason。
6. 后端生命周期：Kimi auto 普通请求不初始化 grammar；首约束原生选择 XGrammar，混淆侧保持同 backend/ID，后续复用。显式 Guidance 保留原生不支持证据，不额外构建桥接。
7. 来源冻结：prepare 与最终 verify 分离；记录运行前后源码摘要。开发过程的结果保留在 development/development2，最终新目录独立记录；源码变化不得混记为最终通过。

报告须分别统计原生不可达、原生 serialize/compile/runtime 错误、两侧同拒绝、混淆单侧错误、mask 差异和成功生成。证明范围、有限路径验证及真实模型/目标硬件验收分别表述。

## 9. 五系列与 2026 版本调查的限度

按公开官方仓库筛选得到 GLM、Kimi、MiniMax 的 15 个 2026 主版本样本，其中 14 个取得并解析完整 tokenizer；GLM-5.1 两次完整响应未解析成功，仅保留 64KiB 前缀及结构证据，不能称为完整哈希相同。

已下载样本显示：GLM 多版本共享 ignore_merges 分词核心；Kimi 多版本 ranks/pattern 相同但 wrapper/chat 不同；MiniMax 有两个 tokenizer 文件家族。它们支持按算子家族复用实现，不能替代每个模型快照的来源、模板、控制 ID 和输出验证。该调查不是厂商全年所有 API SKU、预览档位、量化副本、专项视觉/音频模型的穷举，也不是整个系列均已完成两后端 HTTP 的证明。

正式权重、真实 attention/MoE/MTP、全部 reasoning/tool parser、多模态 processor/前向、910B3，以及平均 TTFT/吞吐/300ms 额外开销本轮均须单列待验。未执行性能测量时，不引用前轮数值作为新模型结论。
