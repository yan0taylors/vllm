# 方案三点一 五模型算子适配与验证报告

本轮采用公共算子适配，保持132字节可动子集，未修改vLLM、XGrammar或llguidance核心。原生不支持的组合不增加支持：四个HF模型验证两个后端，Kimi-K3只验证原生可用的XGrammar。新增代码、设计、部署指南和测试证据留在方案3.1工作树，供本轮检查，尚未commit。

前轮已确认的模型普适性与DeepSeek增量已经提交并推送。prototype功能commit为25492aa47826febd4d9e8f659cb0812b7e8ea4ea，配对记录提交为391108a9c69e0f1c4a2a0e6298ed4c2e8b7d9131；vLLM沿用ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1。本轮未覆盖或改写这份已发布配对。

## 本轮结论与模型范围

| 指定模型 | 完整模型词表宽度 | XGrammar | Guidance |
|---|---:|---|---|
| Qwen3.8-27B | 248320 | 原生可达，已测 | 原生可达，已测 |
| DeepSeek-V4-Flash | 129280 | 原生可达，已测 | 原生可达，已测 |
| GLM-5.3 | 154880 | 原生可达，已测 | 原生可达，已测 |
| MiniMax-M3 | 200064 | 原生可达，已测 | 原生可达，已测 |
| Kimi-K3 | 163840 | 原生可达，已测 | 原生不支持，不增加桥接 |

最终冻结版本通过691个测试方法，0失败、0错误，2个既有Cohere依赖子用例跳过。九个显式后端组合156项HTTP检查通过，另有Kimi auto 11项通过；合计167项检查、151组双路生成对照一致。XGrammar与Guidance共1984个约束实例未出现新增A/B差异，原生错误单独记录。

所有模型使用官方固定revision的完整tokenizer和词表。随机单层Llama仅替代网络计算，同模型原生与混淆两侧权重逐文件相同；没有用其他模型词表代替指定型号，也没有把词表裁剪成小样本。这里的“已测”是文本分词、约束和采样联调范围，不能解释为正式模型网络、MTP、多模态或目标NPU已经验收。

## 原生如何解耦模型与后端

原生vLLM先按有效tokenizer mode和模型配置选择loader，再交给后端的统一接口。新模型沿用已支持的分词引擎和算子时，主要变化是数据，通常无需逐模型修改每个后端。模型mode名称不等于分词算法；例如Kimi模式最终仍加载官方slow tokenizer。

XGrammar导入各ID对应字节和少量元数据，不在文法匹配中重新执行整条文本encode。Guidance除了字节词表，还会在forcing中调用canonical分词，所以混淆方案必须额外保证这一回调返回相同ID。Guidance的基线是llguidance 1.7.6内嵌Rust tokenizers 0.21.2的实际流程，不能用Python tokenizers 0.23.2的Unicode规则替代。

| 原生能力类别 | 实际边界 | 本方案处理原则 |
|---|---|---|
| HF ByteLevel BPE | 两后端均有明确入口 | 公共BPE制品与原生预处理复用；Guidance另导出canonical算子 |
| HF ByteFallback及有效SentencePiece或Unigram组合 | XGrammar有专门入口；Guidance须先满足fast类型与decoder识别 | 只对原生实际接纳且语义有效的组合估算后续工作 |
| WordPiece、WordLevel、仅Metaspace等 | 库有算子不等于后端支持；RAW导入成功也不等于上下文解码正确 | 不把原生拒绝或原生文本语义缺口列为本项目必补能力 |
| tiktoken slow wrapper | 本次Kimi可进入XGrammar；固定vLLM Guidance类型检查拒绝 | 仅实现原生可用路径，保留Guidance原生拒绝 |
| Mistral Tekken等专门loader | 原生已有单独适配入口 | 属于全面原生范围评估，未因五模型通过而视为已验证 |
| 任意remote code或插件 | 开放代码，可含未声明的状态和算法 | 无有限“自动覆盖全部实现”的工期或正确性承诺 |

完整算子目录、重要参数和固定源码位置保存在FIVE_MODEL_NATIVE_OPERATORS.md，包括BPE参数、AddedToken、normalizer、pretokenizer、decoder、postprocessor和Sequence组合。该目录用于区分原生入口、库能力与实际文本语义，不是本轮全部已实现清单。

## 最小增量实现与具体反例

GLM需要保留ignore_merges。以合成词表a、b、ab及空merge表为例，普通BPE返回a和b两个ID，原生ignore_merges先查整段词表，返回ab的单个ID。同步混淆词条后仍先执行整段查询，才能保持原ID。普通merge-order模式保持原规则；tiktoken另使用结果token rank，允许同一结果的多个拆分共享rank。

Guidance新增局部和全局i大小写标志处理，并保留Split的五种行为及invert。GLM的局部忽略大小写分支、MiniMax的Removed加invert=true不能被统一替换成普通Isolated。离线使用实际原生引擎展开字符接受集合，求其π像后生成混淆规则，保留分支顺序、量词、作用域及分段行为。

MiniMax原始文件postprocessor为null，但HF加载后生成identity TemplateProcessing。single=A、pair=A+B且B的type_id=1不插入或重排Token ID，本轮识别这一精确形式。该检查仅保证当前单文本/canonical接口的ID语义，不承诺所有成对输入token_type_ids语义。

Kimi可信侧直接调用已审计、逐文件绑定的原生encode；chat使用tokenize=true保留内容段与结构段各自的special权限，再将每个普通token的字节混淆并独立发送，云侧BPE复算同ID。不能先把所有聊天内容渲染成字符串再统一识别special，也不能在云端合并原本分开的片段。本实现的Kimi可信侧已经完成完整分词，与HF只复用归一化和预分词的分工不同。

Kimi有256个输入Encoding special、16个输出added-vocab ID、13个输出skip-special ID，三者不能混用。强制使用Fast decoder曾导致相邻标记之间缺少原生空格，继而影响stop。本轮按原生选择导出小配置并委托原生SlowIncrementalDetokenizer，保留原生缓冲、空格、min_tokens和停止逻辑；四个HF模型保持原Fast路径。

Kimi tokenizer EOS为163585，generation EOS为163586。两角色保留原值；请求停止上下文按SamplingParams规则取并集，TokenizerInfo仍使用tokenizer EOS。把两个角色强行设为同一个ID会改变原生停止行为。

启动联调另修正两处装配边界。其一，混淆tokenizer工厂接受继承的布尔trust_remote_code配置值，但仅读取绑定本地JSON，不向HF或动态源码loader转发；否则Kimi在后端选择前就被误拒。其二，算法选择使用制品绑定的rank kind，不用tiktoken.model文件存在与否判断，避免把同时保留辅助文件的HF来源错误送入slow路径。

输出视图和服务入口共同使用parse_text_config解析小配置，避免服务入口的旧字段白名单拒绝新native_output。缺省字段仍表示原HF Fast路径；显式slow配置需要完整类型及ID集合。结构解析统一后，各入口继续执行原有身份和语义绑定，不增加每请求词表扫描。

## 模块接口与数据流程

| 模块组 | 关键接口或数据 | 本轮作用 |
|---|---|---|
| reference、build、runtime、bpe | load_reference、bpe_options、rank_kind | 导入有效配置，绑定BPE语义，旧v1制品继续可读 |
| scheme31_tiktoken_source、frontend | 原生来源导入、prepare_text、prepare_native_chat | 可信原生权限与分块复用，云侧只接收混淆普通字节和控制ID |
| scheme31_guidance_tokenization | 离线canonical规则与运行回调 | 支持新增Split组合及大小写规则，保持default forcing |
| scheme31_detokenizer、vllm_tokenizer | 输出上下文、from_pretrained | 复用原生Fast或Slow状态机，修复本地制品装配 |
| backend artifacts、router、startup、native session | native_supported、来源及配置绑定 | 复用公共制品；显式后端或auto保持原生可达性与单后端生命周期 |
| rewriter、registration、config | native_stop_ids | 保持EOS角色独立并生成原生有效停止集合 |

离线可信流程为：固定官方来源并核对文件 → 原生加载取得有效配置 → 生成公共混淆词表、BPE和输出小配置 → 对原生可用Guidance生成canonical规则 → 生成后端独立小配置。π只存可信域；云侧制品不携带原始词表或原生tokenizer源码。

HF在线输入为：原文 → 原生added、归一化和预分词 → 普通混淆字节段与特殊ID事件 → 云侧BPE → 原ID。Kimi在线输入为：原文或聊天结构 → 完整原生encode → 逐普通token混淆段与特殊ID事件 → 云侧整段查询或BPE → 原ID。

约束请求继续由可信侧按原schema调用原生后端选择，然后按该后端改写schema并携带选择结果；云侧加载对应附件并原生编译。普通请求不初始化文法。auto后续请求遵循原生已选后端校验与复用，不新增逐请求切换。输出通过原生Fast或Slow状态机的混淆视图处理，再在可信域还原。

## 一致性论证与证明边界

令Φ为当前受限π对文本字节串的作用，ID域映射为恒等。每层算子需要满足F′(ρ输入(x))=ρ输出(F(x))；分段表示必须保持边界、数量和顺序，控制事件保持ID。每层成立才可按组合归纳得到完整流水线等价。

BPE双射保持词条查询、可合并pair、rank、结果ID与左侧优先次序。ignore_merges的整段命中也由双射保持。Kimi当前每个普通输入片段已经是一个原生词条，其混淆片段必定命中同ID，不要求云侧复制原生regex和长串切片。

Guidance还要求C′(Φ(s))=C(s)。离线规则展开保留原生字符集合、大小写作用域、Split行为和NFC共轭，再与BPE组合。XGrammar不需要这一canonical回调，但仍需每ID字节和文法语言对应。两后端的实际缓存、forcing、slicer及终止路径由完整词表位图样本验证，不从语言等价直接推导任意schema、任意前缀的实现正确性。

输出状态关系同时包含原生Fast或Slow选择、added分块集合、skip集合、UTF-8缓冲和stop。沿用替换字符坐标适配及原生状态机，保持影响Token ID采用与停止的判断。模型名字相同、文本还原相同或单独词表相同，都不足以替代这些条件。

## 冻结验证结果与原生反例

| 模型 | 输入ID例 | canonical例 | XG一致或原生错误 | Guidance分类计数 |
|---|---:|---:|---|---|
| Qwen3.8-27B | 182 | 315 | 176 / 0 | 247 / 12 / 15 / 2 |
| DeepSeek-V4-Flash | 2682 | 2815 | 175 / 1 | 245 / 15 / 15 / 1 |
| GLM-5.3 | 188 | 321 | 175 / 1 | 246 / 14 / 15 / 1 |
| MiniMax-M3 | 238 | 371 | 175 / 1 | 244 / 15 / 15 / 2 |
| Kimi-K3 | 148 | 不适用 | 175 / 1 | 原生不支持 |

Guidance分类列依次为有限一致、原生编译错误、原生序列化错误、双侧原生运行错误。输入ID共3438例、Guidance canonical共3822例，全部一致；另有501个输入、模板、输出和stop绑定子例通过。全词表位图检查覆盖XGrammar 16387个前缀、Guidance 16107个前缀。每个原生可用组合补充6个绑定本模型合法ID的Token或ExcludeToken用例，共54例有限一致。4个XGrammar原生错误均为历史固定ID例在非Qwen模型越界，原例保留并另补合法本模型ID，不用过滤来提高通过率。

实际HTTP使用20个服务生命周期，核对完整prompt ID、输出ID、还原文本和结束原因。Kimi auto检查普通请求无文法初始化，首次和后续约束复用同一原生XGrammar实例，路由保持一致。最终每组运行前后源码摘要相同；此前发现的启动配置衔接问题已经修复，并在重新生成的final3制品上闭环。

覆盖包含一般正则、JSON、中文、代码、显式Token ID、排除ID、递归和Guidance特有约束，未因“尚未证明”添加schema门禁。原生编译、序列化、运行错误及原生不支持单独计数；有限一致也可能包含两侧同样拒绝某条候选路径，不能全部计作成功生成。

本轮缩减了一个不涉及π的原生XGrammar缓存反例：同一compiler先编Token(15)，再编Token(64)，第二个初始mask仍只允许15，但accept_token(64)返回true。新compiler单独编64正确；仅在诊断中关闭缓存后顺序编译也正确。方案两侧保留相同原生缓存设置，因此可表现一致，但并未修复原生缺陷。本轮不改核心、不默认关闭缓存。

## 工程量和年内系列边界

估算以已有方案3.1基础、单名熟悉代码的工程师为条件，包含设计、实现和差分验证，不是本轮已消耗工时或交付承诺。

| 目标 | 估计增量 | 前提与边界 |
|---|---|---|
| 五个指定tokenizer的原生可达组合 | 约2至4工程周 | 本轮按最小算子增量实现；不含原权重及目标硬件验收 |
| 固定版本两后端原生有效内置组合 | 初步约8至14工程周 | 需补更多normalizer、AddedToken flags、原生可达fallback或Unigram、decoder和组合回归；不补原生拒绝项 |
| 已核实同一算子族的其他年内快照 | 通常复用算法代码，逐快照做来源和集成验证 | 不能只凭品牌、词表文件相同或模式名称免去模板与控制角色回归 |
| 任意custom loader或插件全集 | 无有限统一工期上界 | 必须先明确实际算法与状态；不属于本轮承诺 |

五系列官方静态调查选取34个代表版本，取得29份完整快照、1份前缀快照，4个Qwen版本因网络获取失败尚未核实。GLM多版本共享BPE核心；Kimi ranks相同而wrapper和聊天协议不同；MiniMax有两个词表家族；Qwen与DeepSeek也存在相同算子但不同文件身份的分组。详细清单见FIVE_MODEL_YEAR2026.md。五个指定型号已取得完整精确资产，未用邻近版本替代。

“新模型无需新增代码”仅对已实现算子闭包、原生可用loader及已支持组合成立。当前不是任意tokenizer算子registry。原生不支持的无需增加方案；原生可用但本模块未实现的部署算子明确报能力缺口，不能用未证明schema门禁代替适配。

## 复现和检查入口

FIVE_MODEL_DEPLOYMENT.md给出固定来源下载、SHA核对、可信清单生成、制品准备、HTTP矩阵、位图和Kimi auto测试命令。FIVE_MODEL_ASSETS.json保存官方revision、原生mode及逐文件摘要；FIVE_MODEL_RESULTS.json索引本轮冻结证据。完整设计、算子审计和FIVE_MODEL_CHANGES.md每文件增删行数随代码保存在docs/scheme31。本轮独立模块20个源码文件新增826行、删除103行；vLLM与两个后端核心新增修改均为0行。

常规准备入口为scripts/validate_scheme31_tokenizer_matrix.py，使用--phase prepare生成完整词表小模型及制品，再以--phase verify运行原生对照。位图入口为scripts/validate_scheme31_tokenizer_masks.py；Kimi原生auto生命周期入口为scripts/validate_scheme31_kimi_auto.py。

本轮不更新已发布PAIRINGS功能节点。正式权重、真实attention或MoE、MTP、全部reasoning或tool parser、多模态前向、910B3及300ms、TTFT、吞吐门槛均未在本轮验收；功能测试并行执行，其耗时不作为性能结论。
