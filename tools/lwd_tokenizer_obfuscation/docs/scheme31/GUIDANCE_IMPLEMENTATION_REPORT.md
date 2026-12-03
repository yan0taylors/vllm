# 方案三点一 Guidance 适配设计与验证报告

本轮 Guidance 正确性增补见[最新设计或操作说明](GUIDANCE_CORRECTNESS_REPORT.md)。当前采用保留 `<`、`>` 的132字节可动子集，新增独立分词规则制品及Unicode/format语义改写；保持两后端公共制品与原生单后端生命周期，不改后端核心，待检查、未commit。下文旧实验结果保留其历史口径。

日期：2026年11月19日。版本：llguidance 1.7.6，vLLM 0.32.0项目配对分支。状态：实验实现，待检查，未commit、未推送。

## 一 结论

受限134字节置换可以扩展到Guidance，并已打通可信侧改写、混淆词表导入、原生Matcher和集中式HTTP推理。新增的整数与小数multipleOf、多分支allOf、pattern与长度、format与长度组合，各有5例实际位图对照通过。但是，当前实现不能作为原生Guidance的全面等价替代：默认配置270例中，223例在已测前缀一致，20例存在实际位图差异，27例被原生后端拒绝。

本轮没有修改llguidance核心，也没有新增按“尚未证明”判断拒绝输入的门禁。未证明输入仍进入真实编译；默认关闭A/B诊断。开启可信侧debug时，只有实际诊断发现差异或编译错误才拒绝转发并报警，有限诊断通过不生成证书。

一致性结论分为两部分：约束语言在明确子集内可以证明等价；实际逐token位图还依赖Guidance内部强制分词回调。当前回调只有混淆单段BPE，缺少原HF归一化、预分词和特殊token识别，已经出现“还原文本一样、Token ID不同”的反例。因此，有限证明明确保留这些前提，未把样本通过扩大成所有默认请求通过。

## 二 XGrammar阶段打结节点

| 仓库或依赖 | 已发布打结节点 |
|---|---|
| prototype功能commit | 16915930346912368359caa8d15c471b0d37f23e |
| prototype文档配对HEAD | 5f7d4ba415e5747536fd16d86876187a80ccd4fe |
| vLLM功能commit | 45f5d321c3c576599f0e2cade9168c40531d4a00 |
| XGrammar | 0.2.8，未修改核心 |
| 本轮Guidance源码 | v1.7.6，0384f3f6aab6cebe8abf9b74db0079b96f5837ef |

打结信息已写入XGRAMMAR_CHECKPOINT.json。PAIRINGS.json继续指向已发布的scheme31-t05f，不把本轮工作树误记为已提交功能配对。所有新增代码均保留在既有方案3.1两条独立分支；原方案3未改动。

## 三 为什么不能只替换后端名称

Guidance使用Earley文法与regex词法器动态计算位图，和XGrammar的CompiledGrammar接口不同。当前混淆facade虽然通过fast tokenizer类型检查，但原生HF导入路径会读到用于传输的PUA WordLevel视图，不能正确取得文法所需的真实混淆bytes；实测还会遇到Fuse decoder导入错误。直接换backend名称没有解决这个边界。

| 差异 | 本轮处理 | 不处理时的具体结果 |
|---|---|---|
| Tokenizer词表输入 | 公开TokenizerWrapper按原ID提供混淆bytes，构造LLTokenizer | PUA视图与文法字节不一致；不完整UTF-8 token可能被损坏 |
| 特殊ID与padding | 复现HF的special分类、EOS和尾部合成padding | 特殊token引用和EOS位图不同 |
| choice与grammar | 保留choice原生list；Lark按语法改写字面量、regex、%json和命名token | Guidance虽能转换部分GBNF，但不能据此假定XGrammar专有宏和转义规则全部同义 |
| JSON能力门禁 | 新建Guidance改写器，不使用XGrammar特性白名单 | multipleOf、多分支allOf、pattern与length等原生能力会被提前拒绝 |
| Unicode与内置format | 保留实际编译探测并记录负例；未宣称旧134分组对这些集合全部闭合 | URI中的固定v、Unicode类别和大小写规则产生不同位图 |
| 强制分词 | 保留原生默认forcing并暴露回调缺口 | 单段BPE可能合并跨预分词边界的token，导致ID不同 |
| 运行校验 | 用实际Matcher完整位图与状态做有限A/B诊断 | 只比较schema或包装字符串不能说明实际mask一致 |

## 四 模块接口与运行流程

离线可信程序仍读取实际生效的vLLM配置。选择guidance时生成独立的小配置，绑定profile、混淆制品摘要、映射承诺、词表宽度、generation EOS、受限策略、llguidance版本、disable_any_whitespace和disable_additional_properties。基础混淆tokenizer继续按模型目录复用，不附带π。Guidance制品不绑定XGrammar线程数、缓存容量、序列化版本或TI摘要，debug开关也不参与制品唯一性。

在线可信客户端根据制品绑定加载π，并检查tokenizer和改写器的绑定。普通请求只做原有混淆输入处理；约束请求调用TrustedGuidanceRewriter.register，保留原生约束入口，改写数据操作数后转发。云侧启动自动核对制品配置，随后按原生流程为约束请求创建Matcher；普通请求不会创建Guidance后端。

逻辑链路如下，π只在可信侧：

```text
可信侧 原请求 → 原生模板或processor → 混淆输入
                  原schema → Guidance语义改写 → 混淆schema
                                  ↓ 可选本地A/B诊断
云侧 混淆tokenizer → 同一Token ID → 模型logits
     混淆词表 → LLTokenizer → 原生LLMatcher → 位图 → 原生采样
可信侧 选定ID对应的混淆输出 → π逆映射 → 原始输出
```

| 模块 | 修改目的与接口 |
|---|---|
| scheme31_guidance_frontend.py | 六类入口的独立语义改写；rewrite_guidance_constraint保持原生入口类型，不将choice变为EBNF |
| scheme31_guidance_runtime.py | build_guidance_tokenizer按原ID建立RAW词表和原生special/padding；服务hook额外核对环境制品绑定 |
| scheme31_guidance.py | GuidanceRegistry检查小配置和wire类型；TrustedGuidanceRewriter复用可信客户端/session接口 |
| scheme31_guidance_debug.py | compare_guidance_masks比较完整mask、消费与状态；GuidanceDebugChecker仅在本地显式debug运行 |
| scheme31_prepare_startup.py与scheme31_startup.py | 保留显式guidance选择；生成、加载及核对对应制品；auto仍沿用原XGrammar选择 |
| scheme31_startup_identity.py | 仅为已选后端绑定对应依赖版本和解释器源码，排除调试状态 |
| scheme31_rewriter.py与scheme31_runtime.py | 按配置格式分发后端，不改变既有XGrammar调用语义 |
| vllm_tokenizer.py | 暴露init_guidance_tokenizer，接入上述独立模块 |
| vLLM backend_guidance.py | 仅新增6行可选tokenizer hook；没有改原生Matcher、采样、调度、rollback或模型forward |

llguidance和XGrammar核心均零修改。增量vLLM补丁为vllm-0.32.0-scheme31-guidance.patch，应用于上述XGrammar打结commit；累计XGrammar/CPU补丁保持原样。具体逐文件增删行数与源码hash见GUIDANCE_RESULTS.json。

## 五 有限范围一致性论证

令π逐字节作用于字符串，普通token满足b′(i)=π(b(i))，Token ID不变。当前分组保持JSON控制字符、数字拼写、UTF-8合法性和Unicode标量编码宽度。基本中文区间U+4E00至U+9FFF整体保持不变；这不意味着所有Unicode类别或大小写轨道不变。

若每个终结符或完整字符集合都转成其π像，串接、并、重复和交集与π交换。补集需要两侧使用同一保持不变的全集。由结构归纳，一般FSM可表示的无限语言也能对应；不需要限制成有限枚举。递归CFG保持非终结符、依赖和控制动作，按推导树归纳也能建立双向对应。

JSON数值bounds和multipleOf两侧生成相同数字语言，因为数字及符号全部固定。allOf的可编译交集保持；精确改写的pattern与字符长度约束也保持，因为π不改变标量个数。互斥oneOf、本地引用和对象/数组结构在保持原生组合、引用目标及顺序的前提下对应。URI等不闭合format不能套用此结论。

进一步，对于共同token前缀p，如果Matcher仅按可延续的文法语言决定合法token，则i可接受等价于存在后缀z，使B(p)b(i)z属于L。应用双射π后，等价于存在π(z)，使π(B(p))b′(i)π(z)属于π(L)。因此同一数值i的位图位相同，EOS接受状态也对应。

Guidance实际位图还必须满足以下条件：

1. 默认forcing启用时，完整tokenize回调必须共轭，包括归一化、预分词、BPE和特殊token识别。本轮单段BPE回调不满足一般情况，已有反例。
2. 可先采用原请求本身明确包含%llguidance no_forcing=true的Lark约束，在A/B两边保留同一选项。JSON语言可用该Lark中的%json表达。原生JSON入口的x-guidance不接受no_forcing字段，不能把这个试验说成默认JSON请求已证明。
3. 词法贪婪性、隐藏stop、特殊ID、接受和回滚状态必须对应；两侧没有触发不同资源上限。位图相同但双方都报错不算一致通过。

因此，本轮给出的有限证明是带上述明确执行前提的结论。证明范围不作为输入白名单；未证明的合法输入仍可进入原生编译接受测试。完整推导与原生能力矩阵见GUIDANCE_S1_S2_DESIGN.md。

## 六 实际覆盖结果

参考侧使用真实原HF tokenizer构造的LLTokenizer，混淆侧使用完整248320词表及公开RAW包装接口。沿用XGrammar阶段32类160例，新增Guidance相关22类110例，共54类270例，每类5例；比较相同ID路径下的完整位图、接受/终止状态、错误及消费结果。没有用“未证明范围”提前拒绝测试。

| 对照模式 | 用例 | 已测前缀观察 | 样本一致 | 实际位图差异 | 原生拒绝 |
|---|---:|---:|---:|---:|---:|
| 原生默认forcing | 270 | 3917 | 223 | 20 | 27 |
| 两侧明确no_forcing辅助对照 | 270 | 3929 | 228 | 15 | 27 |

27例原生拒绝包括12例编译错误、15例入口序列化错误；不能算成混淆反例。在本轮243个原生可编译用例中，默认223例在已测前缀一致。所有比例都是所选样本观察，不能推为真实业务分布覆盖率。某些候选输出两侧都在同一位置拒绝，只记为一致拒绝，不能算完整合法生成。

新增能力中的整数multipleOf、小数multipleOf、数值allOf、对象allOf、pattern与length、format与length，六类各5例全部观察一致。完整54行对照及每条请求见GUIDANCE_COVERAGE.md和配套JSON。

集中式验证执行16项检查：13项基础双路HTTP对照、2项debug实际HTTP正例、1项debug可信侧转发前拒绝。15项通过，1项保留实际ID反例。普通请求、SSE、max_tokens=50、choice、regex、JSON、数值交集、multipleOf、显式no_forcing、stop及重复请求均有通过记录；部分JSON测试在50token时长度终止，只证明该生成前缀，未声称完成合法JSON全文。可信debug正例与缓存复用通过，负例报警且未向云侧转发。制品和两仓库源码在测试前后不变。

普通请求阶段Guidance后端初始化次数为0；后续约束共享一次初始化的LLTokenizer。可信debug只在本地运行，首次正例检查10个前缀，第二次复用本地结果；无在线证书、SQLite交接或制品重写。

全量回归执行545个测试方法，最初1项失败源于旧证据脚本未登记新增backend_guidance.py；限定增加该文件后，4项相关证据保护测试全部通过，未解决失败为0。2个Cohere子用例因缺少cohere_melody依赖跳过。单元测试中“已知反例被检测到”算诊断功能通过，不代表反例的A/B位图一致。正式Qwen3.8-27B、910B3、真实MTP前向及边云性能不属于本轮证据。

## 七 主要反例与最小后续适配

| 问题 | 已观测反例 | 原因与最小后续工作 |
|---|---|---|
| 强制分词 | regex为两个空格后接hello；首位图原生仅220，混淆仅256 | 导出混淆域等价normalizer、pre-tokenizer与added匹配，之后调用混淆BPE；仅改词表不够 |
| URI格式 | uri接受IPvFuture的v标志；π改变v后隐含format规则仍固定v | 可信侧展开固定版本原生format为精确regex后转译；或另建固定v/V的profile并重制制品 |
| Unicode类别 | 独立regex中的Unicode word/digit/letter类出现不同mask | 按入口展开原生Unicode字符集合并做π像，再压缩范围；不能把类名保持不变当成已适配 |
| Unicode空白 | 合法134映射可把NBSP对应到非空白字符；双方no_forcing仍不同 | 同上；JSON pattern对d/w的ASCII转换不能被错误延伸到s |
| Unicode大小写 | ASCII k/K配对不覆盖Kelvin sign等Unicode折叠关系 | 展开完整casefold轨道及相关边界算子，不能仅重写带i标记的字面量 |

HTTP中forcing反例的原生ID序列为[220,23066,248046]，混淆为[256,14556,248046]。解混淆后文本相同，ID不同已经违反本项目首要条件。这一反例只在两侧明确no_forcing的辅助模式中消失；本轮没有静默改默认配置来隐藏它。

曾怀疑JSON任意Unicode转义会破坏一致性，实际核查后排除了这个假反例：固定版本原生不会接受普通g或中文的任意u转义替代拼写，接受的控制转义对应字节本来固定。报告保留实际后端行为，不凭JSON标准的更大语言虚构后端反例。

建议后续首先补齐forced tokenizer回调，再处理隐含Unicode集合和URI format。两者都可以优先探索独立模块及离线规则导出；当前还没有证据表明必须修改llguidance Rust核心。若选择在核心中允许非canonical或关闭forcing，则仍需说明其改变了原生默认位图，不能自动恢复与原默认服务的ID一致性。

## 八 与已支持特性的组合边界

| 特性 | 本轮结论 |
|---|---|
| thinking | 原reasoner和标签ID路线复用；真实manager测试覆盖thinking不约束、结束标签后正文约束，以及全程约束配置。未宣称所有模型前向都已测 |
| MTP与投机 | 原生validate、draft padding、EOS、接受与rollback路径已测；实际MTP网络前向仍待验 |
| tools和structural tag | legacy triggers/structures入口已进实际编译；原生仅XGrammar支持的新节点保留原生拒绝，不能算Guidance已支持 |
| prompt特殊标记 | 可信模板ID路径复用；词表special分类和命名/数字token引用已核查；forcing回调的added识别仍有缺口 |
| 多模态 | 沿用原processor、控制ID及数据包装配；文法后端无encoder原理冲突。未新增图像/视频/音频模型前向证据 |
| stop与长度限制 | 请求级停止字符串、SSE和max_tokens已有HTTP回归；文法内部stop/lazy等仍需按位图证据逐项判断 |
| 缓存与线程 | 保留原生默认slices及vLLM调度入口，每请求独立Matcher；未完成所有并发历史、资源上限或自定义slices验证 |
| 普通请求和未使能服务 | 原生未启用路径保留；混淆普通请求不执行Guidance文法处理 |

## 九 复现与检查入口

Guidance实验制品可通过既有可信准备程序选择backend=guidance生成，再手工传输到云侧并用相同选项启动。具体命令见GUIDANCE_DEPLOYMENT.md。由于已有默认位图反例，这些命令用于本轮实验审查，不表示生产一致性已验收。

复核建议依次查看：打结节点、S1/S2证明前提、S3测试规格、54类覆盖表、5条详细反例、逐文件修改记录、全量回归与HTTP证据。用户确认前不commit、不推送，不改PAIRINGS当前已发布功能节点。

版本依据：Guidance官方v1.7.6的JSON schema、formats、regex_rewrite、TokenParser、TokenizerWrapper和slicer源码；项目vLLM固定基线的backend_guidance.py。精确官方链接集中在GUIDANCE_S1_S2_DESIGN.md第九节，机器可读证据与源码摘要集中在GUIDANCE_RESULTS.json。
