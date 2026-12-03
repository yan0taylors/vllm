# Guidance 正确性增补：有限范围证明与适用条件

本轮可以在不修改 XGrammar、llguidance 核心的前提下，分别补齐 URI 隐含字面量、Unicode 字符集合和 canonical tokenization 三条适配路径。三者解决不同问题：修复 forcing 回调不能消除 URI 或 Unicode 文法的语义差异；文法语言相同也不能单独证明 Guidance 最终返回的 Token ID 位图相同。

本文是待检查的设计与证明范围说明，不包含测试计数或性能结论。实际运行结果和是否达到时延门槛由独立报告记录。本轮不修改旧制品，不新增“尚未证明所以拒绝请求”的门禁，不改变 A/B 调试默认关闭的约定。

## 1. 134 是策略族名称，当前 T05 制品采用 132 子群

`jf_casefold_cjk134` 是已有策略族标识，其允许置换的字节集合大小为 134。它不表示每张随机表必定改变 134 个字节；随机置换可能包含不动点。制品真实身份始终是 `profile_id`、映射承诺、tokenizer 制品及相关绑定，不能仅凭策略名称判断两张表相同。

| 范围 | 原 134 策略族 | T05 XML-safe 子群 |
|---|---|---|
| ASCII 字母 | `gijkoqvx` 与 `GIJKOQVX`，两个 8 元组使用同一排列 | 不变 |
| ASCII 符号 | `!&`、`()`、`<>`、`^` 与反引号，各组内置换 | 固定 `<` 和 `>`，其余不变 |
| 非 ASCII 字节 | 以下 8 组，共 110 字节 | 不变 |
| 允许可动集合 | 24 + 110 = 134 | 22 + 110 = 132 |

非 ASCII 组为 `80–8F`、`90–9F`、`A0–B7`、`B8–BF`、`C2–DF`、`E5–E9`、`E1–E3 ∪ EA–EC ∪ EE–EF`、`F1–F3`，均为十六进制字节值。组外字节固定。

T05 构建入口设置 `preserve_xml_delimiters=True`，生成新的 profile 和关联制品；没有覆盖历史 134 制品。固定尖括号是为了保持原生 `qwen_xml` 前端隐含的 parameter 标签，不能解释成所有 thinking 标签都必须按明文字节处理。thinking 的生效区间仍以实际控制 ID 和原生 reasoner 为准。

这个子群保持 UTF-8 合法性、一个码点对应的 UTF-8 长度、码点个数，以及基本 CJK 区间 `U+4E00–U+9FFF` 作为集合的闭合性。它保持 ASCII 大小写配对，但不保持任意 Unicode 类别、所有汉字扩展区集合或 Unicode casefold 轨道。

若以后固定 `v/V`，将得到 130 子群，须生成新的 profile 和制品，不得热修改已有 π。子群继承原闭合集合性质；它不替代新制品的工程验证。本轮是否采用该缩减由实际时延评估决定，本文不预设已经缩减。

## 2. 统一记号与三个不同结论

设 π 是字节双射，`Π(b₁…bₙ)=π(b₁)…π(bₙ)`。在上述 UTF-8 稳定策略下，定义 Unicode 标量映射 `Φ(c)=UTF8⁻¹(Π(UTF8(c)))`，并按字符连接扩展。Φ 是 Unicode 标量集合上的双射，且不改变标量个数。

令原 token 字节表为 `D(i)`，混淆表为 `D′(i)=Π(D(i))`。模型使用的 ID 数值不变。必须区分以下结论：

1. **语言一致性**：混淆文法接受语言为 `L′=Π(L)`。
2. **理想 token 合法集合一致性**：在对应前缀 `p` 与 `Π(p)` 下，存在合法后续补全的 ID 集合相同。
3. **原生实际位图一致性**：llguidance 真实 matcher 的全部输出位图、状态推进、回滚和停止行为相同。

第一条结合词表关系可以推出第二条，但第三条还取决于 forcing、特殊 token 分类、tokenizer 回调、原生优化和资源限制。实际编译产物的序列化字节、内部节点数量或缓存布局不要求相同；URI 转成 pattern 后的前端表示也可能不同。验收目标是相同 ID 坐标下的行为一致，而不是对象字节相等。

## 3. URI：保留原生实现，只转译一个隐含字面量

依据是固定 llguidance 1.7.6 的 [`parser/src/json/formats.rs`](https://github.com/guidance-ai/llguidance/blob/0384f3f6aab6cebe8abf9b74db0079b96f5837ef/parser/src/json/formats.rs)，不是重新实现 RFC 验证器。原生 URI 正则在 IPvFuture 分支中包含字面量 `v`，例如 `http://[v1.a]`。π 可能改变 `v`，所以仅改 schema 的属性值、保留 `format: "uri"` 会产生不一致；关闭 forcing 也不能修复它。

`scheme31_guidance_formats.py` 保存该源文件中 URI 正则的精确拼接结果及来源 SHA。对已绑定的 134 策略族及其 132 子群：

- URI 正则的字母、数字、十六进制和符号字符类，均为完整置换组的并集，或只包含固定字节，因此集合保持不变。
- 其他字面量固定；唯一需要改变的是 IPvFuture 的 `v`。
- 当 `π(v)=v` 时，保留原 `format`，不展开。
- 否则仅把这个字面量改成 `π(v)`，以首尾锚定的 pattern 替代 format。已有 pattern 时追加一个 `allOf` 分量，保留两个条件的交集；已有 allOf 的元素顺序和下标不变。

原生 `format` 对字符串全匹配，普通 JSON Schema `pattern` 是搜索匹配，因此首尾锚定不可省略。保留原 type、length、const、enum 和引用结构；缺省 type 时，pattern 与 format 都只约束字符串分支，不能额外补 `type: "string"`。不应覆盖原有 pattern，或移动已有节点导致 JSON Pointer 失效。

对正则语法树归纳：固定字面量与闭合字符类保持，唯一非固定字面量取 π 像；连接、选择和重复与 Π 交换，所以改写后的 URI 字符串语言恰为原语言的 Π 像。Φ 保持字符数，因此 minLength/maxLength 交集保持。上述结论不要求缩减 π，也不依赖通用 Unicode 字符类展开。

其余固定版本原生格式 `date-time/time/date/duration/email/hostname/ipv4/ipv6/uuid/unknown` 在该策略族下保持隐含语言；继续走原生 format。未知格式和非法字段保留给原生 strict/lenient 处理，不能利用本适配改变原生接受范围。该结论绑定当前格式源码，不能自动推广到未来新增 format。

## 4. Unicode：先求原集合，再取 Φ 像

Guidance 正则前端依赖的 `regex-syntax 0.8.5` 使用其固定 Unicode 数据。适配使用从该实现导出的类别、属性别名和 simple casefold 表，不能以 Python `unicodedata`、Python `regex` 或另一 Unicode 版本替代语义来源。

对一个原生字符集合 S，转译结果显式表示 `Φ(S)`。Φ 是双射，所以：

`Φ(S ∪ T)=Φ(S) ∪ Φ(T)`，`Φ(S ∩ T)=Φ(S) ∩ Φ(T)`，`Φ(S−T)=Φ(S)−Φ(T)`，`Φ(U−S)=U−Φ(S)`。

因此正类、负类、区间、Unicode 属性、Perl 类、POSIX 类以及已正确解析的集合运算可以统一处理，不能仅映射区间两端。对 case-insensitive 模式，应先依照原生 i/u 配置求原 casefold 闭包 `Fold(S)`，再计算 `Φ(Fold(S))`。不能改完字面量后让混淆域原生 i 再计算闭包，因为一般有 `Fold(Φ(S)) ≠ Φ(Fold(S))`；Kelvin 符号与 `k/K` 的关联就是反例。

实现须按照原生顺序处理 class 操作数的 casefold、集合运算和最外层否定，输出的显式字符原子使用局部 `(?-i:...)`，避免二次折叠。原有嵌套 flag 作用域、anchor、重复、greediness 和换行模式应保留。`u` 关闭后，ASCII 类和原生非法 UTF-8 字节类必须区别处理；不能把原生拒绝的 `(?-u:\xFF)` 改成合法 Unicode 字符后放行。

JSON pattern 还经过原生 `regex_to_lark(..., "dw")`：`\d/\D`、`\w/\W` 按 ASCII 解释，转义反斜线须正确跳过；`\s` 不因此变成 ASCII。独立 regex/Lark regex 不应套用 JSON 的 dw 预处理。`\A/\z` 的锚定语义保持；固定 derivre 版本不接受的 Unicode/ASCII word boundary 仍由原生报告，不可列为适配后已支持。

**有限证明范围**是被该语义解析器完整解析、并由固定原生实现接受的字符原子、连接、选择和重复闭包；未知语法走 native fallback 不等于已证明。fallback 不新增范围门禁，但不得修正或掩盖已确定的原生语法错误。

## 5. canonical tokenization：证明对象是 Guidance 的实际回调

原生默认 forcing 可能根据文法必然前缀重新分词。仅保持 `D′(i)=Π(D(i))` 并实现单段 BPE，不足以保持 ID；空白预分词、NFC、added token 识别都可能改变 token 边界。

设 Guidance 实际调用的 canonical tokenizer 为 C，适配必须满足 `C′(Π(x))=C(x)`。这里 C 的 oracle 应是 llguidance 1.7.6 实际内嵌的 **tokenizers 0.21.2** 路径。当前 Python 环境的 **tokenizers 0.23.2** 即使能够加载同一 tokenizer.json，也不能自动视为相同实现。普通 prompt 分词与 Guidance 内部 forcing 的参考入口必须分别对齐，不能混为一条 oracle。

工程上以无 merge 的 byte-BPE 合成 tokenizer，经 llguidance 自身 LLTokenizer 执行来导出归一化与预分词语义，避免借用 Python 环境中的不同实现。导出的云侧表只包含混淆坐标下的分解、排序、组合、字符类和 added token，不包含 π 逆表，也不在云侧恢复原文。

对本轮适配的 NFC/无 normalizer、指定 Qwen Split + ByteLevel BPE、简单 added token 管线，充分条件为：

1. 归一化满足 `N′∘Φ=Φ∘N`；分解、规范排序、组合和排除项来自目标原生实现。
2. 预分词输出的各段满足 `P′(Φ(x))=Φ*(P(x))`；类别和大小写谓词也来自同一目标语义。
3. BPE 词表字节和 merge 操作数取 Π 像，merge 优先级及 ID 保持。
4. added/special token、匹配顺序、边界参数及 ByteLevel 行为与目标路径对应；非法 UTF-8 的原生 greedy fallback 另行对齐。

按管线组合即可推出回调 ID 一致性。此证明不覆盖任意 tokenizer 的任意配置；SentencePiece、其他 normalizer、不同 Split、复杂 normalized/single-word/strip added token 仍需独立适配。部署时不能把无法构造正确 callback 的 tokenizer 宣称兼容。这是模型/tokenizer 制品构建能力边界，不是对请求 schema 添加“未证明”门禁。

保持原生行为也可能保持原生失败。例如把特殊标记当普通 quoted literal、或用非 NFC 字面量约束带 NFC normalizer 的强制分词路径时，原生 matcher 本身可能停止或报错。两侧得到相同失败只能记为错误行为一致，不能计成成功生成，不能据此认定还有一个混淆层新增缺陷。

## 6. 从语言关系到实际位图仍需哪些条件

令理想可选 ID 集合为 `M(p)={i | ∃s，pD(i)s∈L}`。由 Π 可逆以及 `D′=Π∘D`，立即得到 `M′(Π(p))=M(p)`。在此基础上，原生实际执行还须满足：

- 相同的词表宽度、EOS/停止 ID、added/special 分类及 synthetic padding；文法中的数值 token 引用保持 ID，命名引用随混淆拼写对应。
- forcing 使用共轭回调；native 默认 forcing 不被静默关闭。显式双侧 no_forcing 仅能作为独立诊断对照。
- 采用相同的 parser/lexer 配置、资源限制和控制参数；两边均完成编译和执行，不触发一边独有的预算耗尽。
- 原生 slicer、trie 搜索、缓存、回滚等优化对所用语言保持其承诺的语义；如果原生实现存在缺陷，语言证明本身不能替它排除反例。

URI 的 format→pattern、Unicode 显式集合可能改变编译表示和成本。因此“所有合法 schema、任意历史、任意原生限额下逐 token 位图必相同”不在本轮结论中。实际完整位图、accepting/error/stop 状态、token consume、draft 验证和 rollback 都应验证；有限路径通过不是全前缀穷尽证明。

## 7. 可主张的有限族与尚未完成的范围

| 范围 | 当前可以主张的结论 | 条件或待完成事项 |
|---|---|---|
| literal/choice/字符串 enum | 字节映射及连接语言保持 | 采用正确 literal/JSON 引号转义路径；forcing 仍需 C 共轭 |
| 普通 FSM regex | 完整解析的原子及正则运算保持语言 | 非有限枚举；覆盖字符类、连接、选择、重复；fallback 不能算已证 |
| Unicode 类、否定类、casefold | 原生精确集合的 Φ 像保持语言 | 固定 Unicode 版本、原生 flag/集合运算顺序；word boundary 原生缺口保留 |
| URI/其他当前原生 format | 上述策略族下的隐含格式语言保持 | URI 必要时精确展开；format+pattern/length/既有 allOf 保留交集 |
| JSON 数值与结构 | 固定数字/JSON 结构拼写和已支持组合不受 π 改变 | multipleOf、上下界等数学值不改；使用原生实际支持的组合 |
| JSON 字符串转义 | 固定版本的原生 JsonQuote 规则与固定控制/转义字节对应 | 不把它当成任意 JSON 序列化器。原生是否接受普通字母的 `\uXXXX` 替代拼写，必须按该版本实际语义判断 |
| JSON 引用、递归/Lark | 已显式转译终结符和正确保留引用的规则，可用推导归纳保持语言 | 不据此宣称所有 Lark 指令、导入和参数化规则均已适配 |
| 默认 forcing | 已支持 tokenizer 管线满足 C 共轭时，可以补足 ID 条件 | 语义来源必须对齐内嵌 tokenizers；其他管线未自动覆盖 |
| grammar imports/builtin/特殊控制参数 | 不能统一宣称已证 | 隐含文法、substring/capture/stop、lexer/parser limits 等须逐接口说明影响；原生接受的未证请求仍进入编译 |
| thinking/tools/MM/MTP | 沿用已实现的 vLLM 控制 ID、分区和回滚接口；没有原理性字节冲突 | 不把局部 formatter/regex 修复当成所有模型 parser、完整多模态前向或真实 MTP 已验收 |

## 8. 工程边界

本轮新增能力在独立模块内完成：格式快照/URI helper、Unicode 语义数据与 regex 转译器、可信侧 canonical 制品构建及云侧 callback。vLLM 继续调用原生 Guidance serializer、LLMatcher、mask 和回滚接口；XGrammar 及 llguidance 核心保持原样。

新增语义源码、数据版本及所选后端相关小配置进入必要软件/制品绑定；π 仅留可信域。在线请求不产生新的跨端验收制品，A/B 调试不是制品身份。没有新的模型权重扰动或密码学安全声明。可读性和工程验收应分别报告“已证条件”“真实样例结果”“未证/原生拒绝”和“尚未实测的硬件/时延”，不得相互替代。
