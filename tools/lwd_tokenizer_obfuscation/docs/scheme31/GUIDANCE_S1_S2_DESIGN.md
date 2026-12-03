# 方案3.1：Guidance 1.7.6 适配设计与有限范围一致性论证

本轮 Guidance 正确性增补见[最新设计或操作说明](GUIDANCE_CORRECTNESS_DESIGN.md)。当前采用保留 `<`、`>` 的132字节可动子集，新增独立分词规则制品及Unicode/format语义改写；保持两后端公共制品与原生单后端生命周期，不改后端核心，待检查、未commit。下文旧实验结果保留其历史口径。

日期：2026-11-19。状态：设计与编码验证稿，待用户检查；本轮不 commit。

## 1. 结论与版本边界

**当前134字节置换可继续用于Guidance，但不能直接把XGrammar后端名称换成Guidance；本轮产物属于实验适配，尚不能替代默认Guidance生产路径。** 必须增加后端专用的Tokenizer包装和语义改写分支。Guidance的原生正则语义、JSON支持范围、Lark控制语法和强制分词行为都与XGrammar不同。最小接入适配不需要进入llguidance Rust核心；本轮优先使用其公开接口，发现的真实不一致保留在结果中，不以“尚未证明”为理由阻断测试。**默认forcing已发现实际位图反例，有限语义证明不能覆盖这些反例。**

这里的Guidance是vLLM `backend="guidance"`使用的 **`llguidance==1.7.6`**，不是同名上层Python生成库。源代码固定于官方 `v1.7.6`，完整commit为 `0384f3f6aab6cebe8abf9b74db0079b96f5837ef`。vLLM仍为本项目0.32.0配对基线。

XGrammar阶段打结点为：prototype功能commit `16915930346912368359caa8d15c471b0d37f23e`，文档配对HEAD `5f7d4ba415e5747536fd16d86876187a80ccd4fe`；vLLM功能commit `45f5d321c3c576599f0e2cade9168c40531d4a00`。此节点保留XGrammar 0.2.8已测结论。本轮Guidance工作不能倒写成该节点已验证能力。

本论证分成三层：

1. **形式语义结论**：在明确条件下，置换前后的约束语言与逐token可行集合一致，可覆盖无限长度的正则和递归文法，不局限于枚举。
2. **固定实现结论**：检查llguidance的分词、特殊ID、切片优化、限制和错误状态是否符合证明前提；不能只证明语言相等。
3. **实验结论**：用实际1.7.6 Matcher比较完整位图及状态；有限用例和前缀通过，不等于任意schema/任意缓存历史的穷尽证明。

## 2. 直接复用现有代码会出现什么问题

| 位置 | 直接套用的问题 | 最小适配与原因 |
|---|---|---|
| Tokenizer输入 | 现有 `MixedVllmTokenizer`继承 `TokenizersBackend`，因此原生类型检查可以通过；问题在于 `llguidance.hf.from_tokenizer`读取的是供输出呈现使用的PUA/WordLevel+Fuse facade，不是真实混淆bytes词表。实际导入会报不支持Fuse decoder；即使能导入，其字节域也不正确 | 使用公开 `TokenizerWrapper` / `LLTokenizer`，按ID提供原始混淆bytes、特殊ID、EOS/BOS及分词回调；绕过facade的HF导入，不能经替换字符解码再编码 |
| choice入口 | 现有路径把choice改写成XGrammar的 `root ::= ...` EBNF；Guidance虽能通过GBNF转换接收常见形式，XGrammar专有宏和转义语义仍不能整体照搬 | 保留Guidance原生choice入口，减少不必要的中间语法转译；保持候选顺序、转义和空串语义 |
| JSON结构检查 | 当前XGrammar分支提前拒绝multipleOf、多分支allOf、pattern与length等组合 | Guidance使用独立递归改写器，保留原schema组合与顺序，由其原生编译判断；不复制XGrammar能力门禁 |
| regex词法 | JSON pattern的 `\d/\w`、独立regex及Lark里的同名缩写不一定表示相同集合 | 按Guidance入口处理实际字符集合；ASCII集合可直接精确映射，Unicode集合未实现精确转译时保留并实测，不能误称已证 |
| grammar语法 | EBNF、Lark、`%json`、`%llguidance`、特殊token引用、属性和导入不是同一套字符替换规则 | 用语法分段改写数据字面量、regex、内嵌schema；规则名、控制关键字、数字token引用和参数表达式保留 |
| format | 134组针对XGrammar内置格式形成，Guidance格式实现存在不同字面量 | 逐格式检查闭合性；URI IPvFuture固定 `v` 是明确缺口。可将格式展开成版本绑定regex后改写，或采用进一步固定v/V的新profile；都不能静默改变当前制品 |
| 编译产物验收 | Guidance没有可直接沿用的XGrammar `CompiledGrammar`序列化产物 | A/B比较真实Matcher位图、消费结果、终止状态和回滚，而不是比较schema包装字符串 |
| 缓存/线程 | XGrammar `max_threads/cache_enabled`不是Guidance通用构造参数 | 共享不可变LLTokenizer/切片索引；每请求独立Matcher；沿用vLLM编译任务线程池，不把XGrammar专用参数强行传入 |
| 生命周期/配置 | 原有制品和绑定写死 `xgrammar`版本、TI摘要和编译选项 | 后端身份、llguidance版本、词表/特殊ID及相关原生选项分别绑定；debug模式不纳入制品唯一性 |

普通请求仍不触发文法改写或Matcher构造。未启用混淆时仍走vLLM原生Guidance tokenizer加载与推理路径。

## 3. 模块与运行流程

推荐保持三个边界：

```text
可信侧
原请求 + 已绑定π
  → Guidance语义改写器（保留原生约束结构/配置）
  → 混淆请求
  → 可选本地A/B诊断：原生A、混淆B，实际Matcher位图及状态对照

云侧/集中式的推理侧
已加载混淆tokenizer制品
  → LLTokenizer包装（ID→混淆bytes；特殊ID不变；每生命周期构造一次）
混淆schema
  → 原生serialize_guidance_grammar
  → 原生LLMatcher（每请求独立）
  → 原生GuidanceGrammar.fill_bitmask / accept_tokens / validate_tokens / rollback
  → 原生调度与采样（唯一选定Token ID继续推进）
```

可信侧A/B调试不写在线制品、不向云侧交证书、不要求云侧加载可信侧本次调试状态。默认生产路径不执行A/B。诊断缓存的键包含原/混淆规范化请求、相关编译选项及固定后端/词表身份；不得跨配置复用。

原生 `serialize_guidance_grammar` 对JSON通常仅生成携带schema的包装，真正解析和词法/文法构建发生在 `LLMatcher` 创建及后续惰性计算中。它不是XGrammar `CompiledGrammar`的等价替代物。Matcher错误还可能不抛Python异常，仅通过 `get_error()` 记录，因此测试必须读取错误状态，不能把“构造函数返回”记成编译通过。

## 4. 有限一致性证明

### 4.1 共同前提

令π为固定的256字节双射，逐字节扩展到串；当前采用 `jf_casefold_cjk134`，并保留服务控制路径对尖括号的额外固定条件。令 `b(i)` 为原token i的真实bytes，`b′(i)=π(b(i))`。所有普通token均按数值ID对应；EOS、BOS、特殊token集合及特殊token识别机制在两路一致。词表padding/空token处理也必须一致。

π的分组保持合法UTF-8、每个Unicode标量的编码宽度、JSON结构字符、数字拼写、反斜线及命名转义、十六进制字符；基本中日韩统一表意文字区间U+4E00..U+9FFF作为集合保持不变。**保持该区间不等于保持所有Unicode属性、单词字符或大小写关系。**

设原文法语言L，改写后语言L′。对下述可证明子集，要求 `L′=π(L)`。参考侧与混淆侧同时使用相同原生配置，不只在混淆侧关闭某个会改变接受集合的选项。

### 4.2 正则、一般FSM与递归文法

对每个字面串、完整字符集合、字符集合补集实施精确的π像；串接、并、重复、交集、补集满足双射下的语言运算交换律。例如：

`π(L1·L2)=π(L1)·π(L2)`；`π(L1∩L2)=π(L1)∩π(L2)`；在同一保持不变的字母全集U内，`π(U*\L)=U*\π(L)`。

因此，只要语法改写精确保留原生算子含义，一般FSM可按结构归纳证明，不必穷举所有字符串。字符范围不能仅替换两个端点；应先得到完整集合，再映射、排序压缩成新的范围。非ASCII类别同理，不能把 `\p{L}` 当作整体不变。

递归CFG保持非终结符和产生式依赖，仅映射终结符。按推导树归纳，每条原推导存在唯一映射推导，反向用π⁻¹得到逆映射。因此递归本身不是障碍。但Guidance的贪婪/懒惰词法、隐藏stop、token计数和参数规则还包含控制状态；只有控制动作和边界也对应时才可把CFG结论扩展到实际Matcher。

### 4.3 Guidance额外JSON能力

以下是有实用意义、可以先证明的受限族，不是新输入白名单：

| 子集 | Coding/Agent例子 | 证明要点 |
|---|---|---|
| 整数/数值bounds与multipleOf | `{"type":"integer","minimum":0,"maximum":4096,"multipleOf":16}`，限制批量大小/资源配额 | 数字、符号、小数点、指数拼写固定；原生生成的数字语言两侧相同 |
| 多分支allOf，纯数字或精确可改写字符串条件 | `{"type":"integer","allOf":[{"minimum":1},{"maximum":8}]}`，限制并发数 | π与交集交换；不改写成anyOf，不改变原生交集实现及属性顺序 |
| pattern+length | `{"type":"string","pattern":"^[a-z][a-z0-9_]*$","minLength":2,"maxLength":32}`，代码标识符 | 字符集合精确改写；π保持Unicode标量数；pattern与长度交集对应 |
| format+pattern/length中已确认闭合的格式 | 固定日期或IPv4再加长度边界 | 先证明该format的实际原生语言闭合，才可与其他条件组合；不能把URI等缺口带入 |
| 互斥oneOf | `{"oneOf":[{"type":"integer"},{"type":"boolean"}]}`，工具返回成功标志或错误码 | 各分支交集为空且π保持类型；原生可将互斥oneOf处理为并；重叠oneOf须单独看原生是否拒绝 |
| `$ref`与同级关键字交集 | 本地定义的范围再限制最大重试次数 | 引用指向保持一致，引用不展开；同级交集及原始字典顺序保留 |
| object计数可支持的子集 | 固定必需属性加有上限的额外属性，工具metadata map | 字符串键一一对应，属性数量及顺序不变；仍服从Guidance原生支持条件 |

JSON布尔值、null、对象/数组结构、固定属性顺序、required、const/enum以及上述子集的合法组合，都可以在原生节点对应的前提下归纳。根boolean schema是否可用仍由实际vLLM请求类型与Guidance入口决定，不能只看llguidance库的理论能力。

### 4.4 从语言到逐token位图

对任意共同token前缀p，令其字节串为B(p)。若Matcher只依据可继续到终态的语言前缀判断：

`i∈MaskA(p) ⇔ ∃z: B(p)b(i)z∈L`。

应用π且使用其逆双射，得：

`∃z: B(p)b(i)z∈L ⇔ ∃z′: π(B(p))b′(i)z′∈L′`。

所以同一数值ID i在两侧位图的位置相同。EOS的接受状态在终态对应前提下也相同。由token序列长度归纳，完整自回归过程的每一步mask一致；对于同一模型logits与采样随机状态，采样ID可保持一致。

**Guidance实际执行还要加两类前提，不能略去：**

1. `no_forcing=false`时，内部会把可强制字节重新分词，再限制tokenization。必须满足原/混淆回调的完整分词共轭：`encode′(π(s))=encode(s)`，包括normalizer、pre-tokenizer、BPE、特殊标记及边界处理。单有词表bytes对应与BPE merges对应不够。当前实验若仅调用 `encode_segment`，不能据此宣称默认forcing的任意前缀已证。可先证明原请求明确 `%llguidance {"no_forcing":true}` 且两侧相同的Lark族；不得仅在混淆侧注入该选项来伪造与默认原生的对照。**原生JSON入口的 `x-guidance`不接受 `no_forcing`字段**，源码采用未知字段拒绝策略；若要在不修改核心的情况下验证无forcing的JSON语言，原请求应使用 `grammar`入口，内容为 `%llguidance {"no_forcing":true}\nstart: %json {...}`。这证明的是该明确配置的Lark/%json请求，不是默认JSON请求。
2. 两侧不得因为不同的构造成本、惰性状态建立顺序而触发不同resource limits；词法fuel、Earley条目数、grammar size、lexer states等上限必须相同且在论证轨迹内未耗尽。错误状态也可能返回EOS-only位图，因此比较位图时要同时检查error/stop_reason，防止双侧都报错却被记为正确通过。

### 4.5 slicer、并发、缓存与MTP

默认slicer使用ASCII空白、以及排除引号/反斜线/C0/DEL的UTF-8字符集合与长度分组；这些集合在当前π下保持不变。其预计算索引必须从混淆词表重新建立，不能复制原词表trie。实现无缺陷且不触发资源上限时，切片优化不改变语言可行token集合。任意用户定制slices不能直接复用此结论，应同样改写或单独证明闭合性。

共享LLTokenizer的只读索引不改变请求状态；独立Matcher隔离请求。线程调度和缓存命中可改变耗时，不应改变同一输入的语义结果，仍要用交错请求和重复编译测试确认。

MTP的验证、预推进及回滚使用相同token ID。若每一步mask和状态转移同构，则已接受draft前缀长度相同，回滚恢复对应状态，最终采样ID保持对应。该结论只覆盖Guidance约束操作，不证明真实MTP模型前向、910B调度或跨端时序。原生 `validate_tokens` 与正常消费的forcing/限制细节应在测试里分别覆盖。

## 5. 不能直接沿用的真实风险和反例

### 5.1 Unicode类别

当前映射可以把U+00A0（NBSP）的UTF-8 bytes映成非空白字符；所以保留原 `\s` 会改变对应位图。独立Guidance regex的 `\w/\d/\s`使用Unicode语义；JSON pattern内部会把 `\d/\w`转为ASCII集合，但不会将 `\s`同样转为ASCII。必须按入口区分。

使用合法134映射中C2与C3互换的合成样例，256个单字节token的两路词表严格满足 `b′(i)=π(b(i))`；双方显式 `no_forcing=true`。原生Lark `start: /\s/`的初始位图已在ID194/195不同；`start: /\w/`在共同前缀ID194后出现大量第二字节位图差异，两侧均无Matcher错误。这排除了forced分词与原生编译失败的干扰，直接定位到Unicode集合未映射。证据为 `report/work/guidance_20261119/theory-probes.json`（工作区路径；最终报告应引用其复制后的结果文件）。

大小写也不限于ASCII配对。Unicode忽略大小写会涉及Kelvin sign等非ASCII字符；即使π(k)和π(K)保持大小写配对，也不足以保持这些额外字符的casefold轨道。中文基本区间保持不变只允许直接证明该完整区间，不意味着 `\p{Han}`、字母属性、扩展区间或任意Unicode范围都闭合。

最小后续路线是对固定版本regex字符类展开为实际Unicode标量集合，逐点π映射，再压缩范围并缓存。复杂集合可在可信侧一次构造；不要求在线云侧持有π。若使用Rust解析AST导出集合，则仍可保持Guidance核心不改。状态/大小写边界需要整体算子转译，不能只改字面量。

### 5.2 URI格式

Guidance的URI内置regex包含IPvFuture的固定字母 `v`。原生 `{ "type":"string", "format":"uri" }`接受 `"http://[v1.a]"`，不接受 `"http://[q1.a]"`；当前134策略允许v与q同组置换。因此“format字符串保持uri不变”对这个profile没有通用一致性保证。

可行修复有两条：在可信侧将1.7.6内置format展开成完整regex后做精确转译；或者新增固定v/V的更受限profile、重新生成其制品。第一条需要保持format原生锚定、JSON引用、同级pattern/length交集及schema顺序。不能只替换一个常见URI样例，也不能静默替换当前π。

### 5.3 JSON转义：本轮排除的假反例

不能因文档提到 `json_allowed_escapes`包含u，就假设Guidance把任意字符都接受为 `\uXXXX`。1.7.6实际测试中，普通字符串接受控制字符的 `\u0000`/`\u001f`；不接受普通字母 `\u0067`、中文 `\u4e2d`，const和相应pattern也不接受这些替代拼写。当前π固定这些必须转义的控制字节、u及十六进制拼写。因此“g映为i，但输出仍为\u0067”的构造不是此固定版本的有效原生反例，也没有依据要求新增全局禁u开关。继续覆盖控制转义和后端实际行为即可。

### 5.4 强制分词与原始输入分词

模型正常prompt分词在可信侧已按绑定方式处理，不等于Guidance内部强制字节分词也完成了相同适配。比如原HF pre-tokenizer将空白和标点划分为独立片段，而 `encode_segment`对整个forced字节串只做BPE，可能合并跨原边界的token；NFC等normalizer亦可能改变结果。应按实际可强制的字节串比较回调ID，并单列发现的不一致。

本轮完整Qwen词表的后端探测已复现：regex `  hello`在初始状态原生强制ID220，混淆回调强制ID256；`    def fn`为262对257。两侧显式 `no_forcing=true`后，前一个用例的已测全部前缀mask恢复一致。NFC样例 `cafe`加组合重音的原回调为 `[895,56868]`，混淆单段BPE为 `[895,1795,52033]`。这些是字节语言可以对应但分词选择不对应的实例；编号及完整日志以配套后端结果为准，不将两个ID列表不同归因于模型采样。

后续最小完整方案是离线导出normalizer与pre-tokenizer的等价执行表示，在混淆bytes域实现共轭操作，再调用混淆BPE。特殊token匹配也按原ID绑定。云侧不需把bytes还原成原文，但必须拥有等价的混淆规则。这个增补比单纯词表适配更大，不能在报告中写成已完成。

## 6. 原生范围与本轮论证范围矩阵

“可证明”均带第4节前提；“待验证/待适配”不作为输入门禁。最终测试数和成功/失败类别以结果文件为准。

| 原生入口/能力 | Guidance 1.7.6/vLLM事实 | 本轮一致性范围与限制 |
|---|---|---|
| choice，ASCII/中文常量 | 原生入口支持 | 精确字面bytes转译可证明；默认forcing另需完整分词共轭 |
| JSON基本类型、对象、数组、enum/const | 原生支持；属性顺序固定 | 语义改写可证明；保留顺序/转义/特殊ID与forcing前提 |
| json_object | 原生入口支持 | 通用JSON语言在π下闭合；仍需tokenizer控制路径一致 |
| bounds/multipleOf | 支持，为相对XGrammar的重要增量 | 固定数字语言可证明；测试整数、小数、负数、边界 |
| allOf与同级条件交集 | 部分组合原生支持 | 可接受的节点交集结构可证明；不能把所有allOf概括为原生全部支持 |
| oneOf | 原生仅处理可安全化为并的部分，或显式coerce | 对互斥子集证明；重叠拒绝属原生限制；coerce两侧必须相同 |
| pattern+length/format | 支持交集 | 精确pattern、闭合format和长度条件下可证明 |
| min/maxProperties | 有条件支持 | 计数本身不受π影响；具体原生可编译组合做实测 |
| patternProperties | llguidance库支持部分；显式backend=guidance直接执行原生验证，auto回退选择逻辑会跳过Guidance | 显式Guidance可测试其原生可编译子集；不能把auto选择限制写成所有服务入口都拒绝 |
| `$ref`、recursive refs | 本地引用；外部引用不支持 | 路径按schema数据键重定向；递归可按推导归纳，资源限制另列 |
| propertyNames、contains、uniqueItems、not、if/then/else、unevaluated* | 不是1.7.6标准实现列表；严格模式通常拒绝，lenient可能忽略 | 不照搬XGrammar“支持”结论；保留原生拒绝/忽略诊断，不把忽略算语义支持 |
| format十种已实现语言 | date/time/date-time/duration/email/hostname/ipv4/ipv6/uuid/uri | 逐个闭合分析；uri已知固定v反例；其他格式仍需原生mask证据 |
| XGrammar额外format | uri-reference等不是Guidance标准实现 | 原生拒绝/lenient忽略；这不是混淆失败，但要记能力缺口 |
| 普通regex：字面量/集合/并/连接/重复 | 原生支持 | 精确集合转译可覆盖一般FSM |
| Unicode classes/casefold/边界 | 原生能力依具体语法 | 未做完整集合及状态转译的部分未证明，须实测负例 |
| lookaround/backreference | 依原生regex实现，不可假定全支持 | 原生拒绝与混淆不一致分别记录 |
| Lark递归CFG与%json | 原生支持 | 终结符/嵌套schema精确转译、控制不变时可证明 |
| Lark特殊token、ID/range/wildcard | 原生支持 | ID表达式保持；命名引用需与特殊token字典一致 |
| Lark stop/suffix/lazy/max_tokens | 原生控制语法，vLLM只消费其Matcher可暴露语义 | literal/regex停止边界需转译；不能与请求body的stop混为一谈 |
| captures/temperature | 库提供相关机制，vLLM后端未必消费所有值 | 区分只影响返回信息与改变mask/采样的值；按实际调用分析 |
| 参数化规则、substring、imports/extensions | 原生Lark/扩展能力因具体语法而异 | 本轮证明不自动覆盖；保留原生编译探测并记录改写缺口 |
| legacy structural_tag | 配对vLLM使用triggers/structures/schema格式 | 标签/trigger/schema同步改写，匹配顺序不变；以实际Matcher校验 |
| XGrammar新structural tag节点 | 不能假定Guidance同样支持 | 如服务原生未接入则是原生后端缺口；不能无损直转为legacy |
| 原生线程/缓存/默认slices | Guidance有自己的共享与惰性构造机制 | 保留公开原生机制，独立Matcher；不复用XGrammar专用CompiledGrammar |

## 7. 当前XGrammar设计范围的迁移检查

| 范围 | 迁移设计 | 本轮应做的验证 / 仍待验 |
|---|---|---|
| 普通文本/完整词表/中文 | 复用已绑定π与混淆tokenizer；不创建Guidance backend | 旧普通路径回归，不能为换后端重复原文词表暴露 |
| thinking区间 | 复用已适配的reasoner与控制ID；正文schema何时启用仍由同一原生判定 | 开/关enable_in_reasoning、标签分跨token、结束标记后mask；不把所有模型实机支持写成已验 |
| tools/tool_choice | 可信侧改写实际输出的工具名/参数schema，云侧原生工具约束生成需同步这些视图 | required/named/auto与legacy标签编译；新的tag节点另列后端能力缺口 |
| prompt内模型特殊标记 | 保留原特殊ID及可信模板分词绑定，不能把控制文本当普通字符串任意改写 | named token与数字ID引用、正文中同形文本、split token |
| 多模态 | 原native processor、预算/dummy及原控制ID路径保持；Guidance只作用文本采样部分 | 已适配输入装配回归；图像/视频/音频正式模型前向仍单列待验 |
| max_tokens:50 | 请求层ID计数不变 | 长度终止位置、未完成但合法前缀；与grammar内max_tokens分别测 |
| stop_sequences/stop | 可信侧把实际停止字符串映射，云侧按混淆视图做相同判定 | 多token、子串、流式边界；无需为仅返回排版改云侧token选择 |
| MTP/投机 | 原生validate、accept、rollback及mask排布，ID域不变 | 有效/无效draft、padding、EOS、回滚；真实MTP前向/910B3待验 |
| 输出视图、流式、parser | 复用启动预建及原生返回路径 | 只有影响下一token选择/终止的bytes操作才必须云侧等价；返回呈现可在可信侧处理 |
| 启动与制品绑定 | 后端配置独立小制品，共享基础tokenizer；版本与真实语义选项绑定 | debug不参与唯一性；普通服务不新增初始化成本；路径不允许原π流入云侧 |

## 8. 验证规则

每个用例先确认原生Guidance能编译并读取 `get_error()`；然后执行相同ID前缀，比较全词表bitmask、is_accepting/is_stopped、错误状态、消费返回及EOS。对MTP补充validate和rollback。测试要包含中文拆分bytes、特殊ID、跨JSON/标签边界token，不只测试单字符词表。

结果应分成：一致通过、实际mask不一致、原生编译拒绝、改写缺口、资源上限、未执行。未证明的输入仍走后续原生编译；保留确定性不一致后的debug报警与明确原生语法错误，不为有限证明范围新增生产门禁。

至少包括：六类请求入口、上述Guidance增量JSON能力、Unicode类别/casefold、URI IPvFuture、JSON escapes、默认forcing与明确no_forcing、default slices与关闭slices、冷/复用LLTokenizer、并发独立Matcher、控制标签/stop/MTP。不能只挑理论正例汇总通过率；已知负例必须在报告中详细保留。

## 9. 版本绑定的主要依据

- [Guidance 1.7.6发布](https://github.com/guidance-ai/llguidance/releases/tag/v1.7.6)。
- [JSON schema原生支持与配置](https://github.com/guidance-ai/llguidance/blob/v1.7.6/docs/json_schema.md)：用于界定后端能力，不把统计支持率当所有schema保证。
- [JSON schema源码](https://github.com/guidance-ai/llguidance/blob/v1.7.6/parser/src/json/schema.rs)及[编译源码](https://github.com/guidance-ai/llguidance/blob/v1.7.6/parser/src/json/compiler.rs)：节点合并、pattern/length、JsonQuote行为。
- [格式regex](https://github.com/guidance-ai/llguidance/blob/v1.7.6/parser/src/json/formats.rs)：URI固定v反例。
- [regex入口重写](https://github.com/guidance-ai/llguidance/blob/v1.7.6/parser/src/regex_rewrite.rs)：JSON与独立regex缩写含义不同。
- [Lark语法](https://github.com/guidance-ai/llguidance/blob/v1.7.6/docs/syntax.md)、[Tokenizer公开接口](https://github.com/guidance-ai/llguidance/blob/v1.7.6/python/llguidance/_tokenizer.py)。
- [TokenParser](https://github.com/guidance-ai/llguidance/blob/v1.7.6/parser/src/tokenparser.rs)与[GrammarOptions](https://github.com/guidance-ai/llguidance/blob/v1.7.6/parser/src/api.rs)：no_forcing和canonical分词前提。
- [默认slicer](https://github.com/guidance-ai/llguidance/blob/v1.7.6/parser/src/earley/slicer.rs)：集合闭合分析。
- 本地配对vLLM `vllm/v1/structured_output/backend_guidance.py`、`__init__.py` 与prototype受限profile、现有语义改写器：确认实际服务集成边界。

上述链接用于固定版本追溯。本轮工程变化、测试数字、源码hash与失败最小样例由配套实现/测试报告补齐；本文不提前宣称尚未运行的测试通过。
