# 方案3.1 模型与约束后端的通用适配设计

结论：应复用 vLLM 原生模型和 tokenizer 装配，再按实际 tokenizer 算子选择混淆适配能力，而不是维护“模型名称 × 后端名称”的实现表。相同流水线的模型可以只更换词表、配置和身份绑定；不同分词算法、自定义文本处理或特殊 decoder 不能无条件视为已经兼容。此结论同时适用于 XGrammar 和 Guidance。

本轮保持固定 `<`、`>` 的132字节可动子集，使用完整 DeepSeek-V4-Flash tokenizer 与词表，完成集中式随机小模型对照。不修改 vLLM、XGrammar 或 llguidance 核心。精确结果与限制见 [验证报告](DEEPSEEK_FLASH_REPORT.md) 和 [结果JSON](DEEPSEEK_FLASH_RESULTS.json)。本轮尚未 commit。

## 原生流程如何处理模型与后端

vLLM 的 ModelConfig 先读取实际模型 architecture，解析 tokenizer_mode。固定版本在 auto 下把 DeepseekV4ForCausalLM 等架构解析为 deepseek_v4；随后通过 tokenizer registry/get_tokenizer 加载 tokenizer。DeepSeek V4 的原生 wrapper 只为消息编码提供 apply_chat_template，使用当前 vLLM 内置 Python encode_messages，不要求 Jinja 文件。普通文本 encode 仍使用底层 HF tokenizer。

结构化输出管理器选择约束后端后，把实际加载的 tokenizer 和模型词表宽度交给该后端。模型网络没有参与 schema 编译；耦合点在 token ID 的字节解释、tokenizer 行为与控制 ID。

| 原生后端 | 原生接入行为 | 方案3.1应保留的行为 |
|---|---|---|
| XGrammar | 常规 HF tokenizer 走 TokenizerInfo.from_huggingface；Mistral、Plamo 等已有独立适配入口；编译器按词表建立缓存 | 可信对照侧仍走对应原生入口；云侧在现有 hook 提供混淆 RAW 字节视图，保留原生 Compiler/Matcher、8线程和缓存。不能绕过原生特殊 tokenizer 分支后声称所有模型兼容 |
| Guidance | 原生后端把实际 tokenizer 交给 llguidance.hf.from_tokenizer；其内嵌 tokenizer 参与默认 forcing 的重新分词 | 保留原生 grammar 序列化、Matcher、forcing、slicer、rollback；只把词表和 canonical 分词回调换成混淆域等价视图。回调必须与实际 llguidance 内嵌版本一致 |

原生代码定位：vllm/config/model.py 的 tokenizer_mode 解析；vllm/tokenizers/deepseek_v4.py 的 from_pretrained/apply_chat_template；vllm/v1/structured_output/backend_xgrammar.py 的初始化；backend_guidance.py 的 tokenizer 构建及 serialize_guidance_grammar。固定 vLLM 配对 commit 为 ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1。

## 为什么原生通常不需要逐模型适配

原生复用的是 tokenizer 引擎和它支持的算子，而不是为每个模型复制分词器。模型发布者提供词表、merges、normalizer、pre-tokenizer、decoder及added配置；HF/tokenizers解释这些配置。XGrammar通常读取这个已加载对象并生成Token ID到字节的视图；Guidance同时复用其内嵌tokenizer实现完整分词。只要新模型使用底层已经支持的配置，两后端就可以继续使用已有入口。

这不等于原生支持任意tokenizer。Mistral、Plamo等已有专门入口，Guidance还有fast tokenizer/特定Mistral能力检查。新算法、私有Python逻辑或新控制协议仍可能需要适配；适配对象通常是tokenizer家族或接口，而不是每个新模型乘以每个后端。

## 按算子组合导出混淆制品的可行性

可以参考上述解耦方式。离线生成器应读取原生加载后的有效配置，为每种算子生成在混淆表示下等价的算子，保留原生顺序，并将结果绑定到原词表和profile。新模型如果只改变已覆盖算子的参数、词表或merges，可以重新生成制品而不增加模型专用代码。不能只按算子名称接受任意参数组合。

设原生相邻算子为O₁、O₂，其对应混淆算子为O₁′、O₂′，每个中间表示的转换为C₀、C₁、C₂。若分别满足O₁′C₀=C₁O₁和O₂′C₁=C₂O₂，则组合满足O₂′O₁′C₀=C₂O₂O₁。这个组合性质是通用生成器的依据。中间表示可能是文本、分段、added事件或ID，不能把所有算子都当作字符串替换；终点ID表示不置换。离线推导等价算子不要求云侧在线解混淆回原文。

本轮实现的是配置驱动导入和受限Sequence生成器，尚未实现任意递归算子树的通用插件registry。具体边界如下：

| 范围 | 本轮实际处理 | 零新增算法代码的条件 |
|---|---|---|
| 两后端普通输入 | 可信侧直接复用原生normalizer与完整pre-tokenizer对象 | ByteLevel输出、确定性完整字节BPE、已支持added及postprocessor语义；此处normalizer不限于NFC/identity |
| Guidance在线分词回调 | 离线导出等价normalizer、Split规则和added配置；在线通用执行器按顺序执行 | normalizer为identity或精确NFC；单层Sequence内零或多个Split后接ByteLevel；Split为Regex、Isolated、invert=false；ByteLevel add_prefix_space=false、use_regex=false |
| added匹配 | 原生先raw、后normalized的两次处理顺序 | single_word/lstrip/rstrip为false；normalized=true目前只接受identity。NFC与normalized added不是已支持组合 |
| 预分词正则 | Qwen已知表达式保留优化路径，其他表达式走谓词转译 | 已支持的字符谓词、量词、分支和断言；任意inline flag、word boundary、反向引用不在通用路径内 |
| 模型消息装配 | 使用原生registry与wrapper | 当前来源模式auto、hf、deepseek_v4；自定义加载模式需要先核对原生接口 |

因此，后续扩展应以“一个新算子或新参数语义支持一类模型”为单位。WordPiece、Unigram、不同decoder和任意自定义程序还没有对应混淆适配，不能通过自动读取配置就默认支持。部署准备阶段拒绝无法生成等价制品的tokenizer，与在线schema因为尚未证明而被门禁提前拒绝，是两种不同边界；本轮没有添加后一种门禁。

## 模型与后端组合对离线和在线流程的影响

| 环节 | 两后端共用部分 | XGrammar特有部分 | Guidance特有部分 |
|---|---|---|---|
| 离线读取模型资产 | 固定来源 revision；读取原生加载后的 backend snapshot；保留词表 ID、merge rank、added flags及不同角色的控制 ID | 生成原生编译选项、小型TI绑定；不需要 cloud encode 回调 | 查询实际 llguidance 内嵌分词语义，导出归一化、Split与added匹配规则 |
| 离线混淆 | 同一模型/profile的混淆词表、merge ID边、输出视图共用；π只保留可信域 | 构造混淆词表所需的RAW TI输入 | 共用混淆词表，附加混淆 canonical 分词制品 |
| 服务启动 | 按原生解析后的有效配置加载公共制品；校验必要绑定；混淆输出视图预建 | 显式模式加载对应小配置 | 显式模式加载对应小配置及分词规则 |
| 普通请求 | 可信侧复用原生 normalizer/pre-tokenizer及消息编码；云侧对混淆分段做同ID BPE；输出按原生规则处理后还原 | 不触发文法处理 | 不触发文法处理或 forcing |
| 首个约束请求 | 可信侧基于原schema选择后端并改写；携带绑定的选择；auto延迟加载所选后端，保留单后端生命周期 | 原生编译改写schema与混淆TI；逐token应用原生mask | 原生序列化与Matcher；必要时调用混淆 canonical 分词回调 |
| 后续请求 | 复用不可变制品；每请求独立Matcher状态；不添加“未证明”schema门禁 | 原生编译缓存行为不变 | 原生tokenizer/slicer与Matcher流程不变 |
| 模型特性 | chat、reasoning/tool parser、媒体processor依赖真实服务配置与控制协议，不能由词表相同直接推导全部通过 | schema之外仍有这些共享边界 | 同左，另外保留forcing回调边界 |

同一模型的公共制品可以跨两后端复用；更换词表、merge、相关源配置或π时必须重制相应制品。不同模型偶然采用同一分词算法，并不代表它们的词表、模板、EOS/PAD或artifact身份可以混用。公共 Unicode 语义表不含π，可以跨模型共享；Guidance混淆分词制品绑定具体 tokenizer/profile。

## 已实现的配置驱动机制

历史 Qwen 固定快照继续兼容。新快照通过可信目录下的 scheme31-source.json 指定模型标识、固定 revision、文件摘要和原生 tokenizer_mode。该文件不是云侧私钥载体；云侧只得到既有source绑定中的摘要。配置或辅助文件变化应产生新的内容身份。

通用导入不根据模型名称选择分词实现，而是检查实际加载后的 backend JSON：确定性 byte BPE、原生预处理、ByteLevel输出、added匹配语义与控制角色。新配置路径通过 vLLM 原生 get_tokenizer 加载模板 tokenizer。当前已支持的原生模式为 auto、hf、deepseek_v4；其他注册模式需要确认其字节接口与自定义处理，不能仅添加一个名字就视为通过。

| 实现模块 | 本轮修改目的 | 不改的具体问题 |
|---|---|---|
| reference.py、build.py | 从可信manifest导入实际HF加载后词表；兼容原生BPE默认值；绑定原生辅助文件；区分控制角色 | 固定Qwen摘要会拒绝DeepSeek；将128000个BPE条目全部当作byte载体会误读ID0/1/2；只读tokenizer.json会遗漏配置覆盖 |
| frontend.py、client.py | 复用原生normalizer与完整预分词Sequence；保留added匹配两次处理顺序；原生registry加载消息编码；启动校验source绑定 | 多段Split合成单段会改变数字/CJK边界；非ASCII标记原先被拒绝；另一个已合法签名的source也不能和当前artifact混配 |
| runtime.py、deployment.py、vllm_tokenizer.py | 额外保存tokenizer BOS/PAD，保留generation角色原值；输出facade读取正确角色 | DeepSeek generation配置没有PAD，但原生tokenizer PAD为1；不能改为None，也不能把名字含pad的ID2当作PAD |
| scheme31_detokenizer.py | 为原生FastIncrementalDetokenizer提供可见混淆added拼写；ByteLevel载体仍供原生DecodeStream使用 | 标记中的全角竖线经ByteLevel载体编码后不等于可见文本；连续added输出分支会使用错误拼写 |
| scheme31_guidance_tokenization.py | 按实际Split序列导出字符谓词；保留原生算子顺序、量词、前瞻；处理identity下normalized added | 单段Qwen回调不能保持DeepSeek三层Split的ID结果；只改普通字母而保持原生字符类，会改变分词边界 |
| scheme31_native_session.py | 新source模式验证原生加载器所需的辅助文件绑定 | 只验证tokenizer.json/config会漏掉另一个special_tokens_map或模板 |
| 新验证脚本及测试 | 用同一份随机权重、完整词表比较原生与混淆服务 | 仅比较恢复文本无法发现ID不同；缩小词表不能验证真实mask空间 |

## 可以自动复用到哪里

| tokenizer或流程类别 | XGrammar路径 | Guidance路径 | 当前结论 |
|---|---|---|---|
| 已支持ByteLevel BPE流水线，仅替换词表/merges和控制配置 | 复用公共导入与混淆TI | 若属于已支持normalizer/Split/added算子，按配置导出回调 | 可不新增模型名称分支；Qwen与DeepSeek是本轮实际证据 |
| 多层Split后接ByteLevel | 可信输入侧直接运行原生Sequence | 每层字符谓词由实际llguidance oracle导出，原生Split按相同顺序执行 | DeepSeek三层已验证 |
| normalizer与简单added标记 | 可信侧直接复用原生normalizer；normalized added本轮限identity | NFC用原生oracle导出的共轭规则；identity不需要归一化表 | 已支持的算子集合，不代表任意组合已覆盖 |
| WordPiece、Unigram、SentencePiece专有解码或byte-fallback | 原生后端可能支持，但本Demo输入BPE/字节视图不能直接复用 | 还需与原生算法一致的canonical回调 | 有工程扩展路径，本轮未实现；不能把当前BPE merge规则用于其他算法 |
| 任意Python/远程自定义tokenizer、特殊postprocessor | 需原生绑定适配与输出控制论证 | 同左，另需回调共轭 | 不能保证自动零适配；当前不加载trust_remote_code |
| 任意模型的完整thinking/tool/MM组合 | 原生选择/注册机制继续复用 | 同左 | 不由词表测试推出全部兼容；本轮只新增DeepSeek模板输入与指定文本推理证据 |

新增 tokenizer 的正确做法是扩充“算子能力适配器”，复用其覆盖的所有模型，而不是复制一套模型专用推理服务。对自定义Python行为，无法仅由一份词表自动推导等价混淆程序；可以复用可信侧原生TokensPrompt/Processed EngineInput路径，但这不会自动解决Guidance forcing或云侧文本stop的字节语义。

## 一致性论证

设P为正常化及分段流程，B为按rank合并的确定性BPE，Φ为当前132范围的字节置换。普通请求先在可信侧执行原生P，再对每段应用Φ。词表字节和merge引用保持同一对应关系，ID和rank不变，因此每一步候选pair、优先级和合并位置相同，得到相同ID序列。算法不依赖Qwen或DeepSeek名称。

DeepSeek的BPE词表与added表在ID0/1/2重叠。实际127741条merge没有引用这3个ID，普通词表仍包含全部256个初始字节。因此从普通byte-BPE视图排除这3条、保留唯一added事件，不改变任何普通合并；同时避免把特殊标记字面量当作ByteLevel载体解码。

added词表按原生顺序处理：先匹配normalized=false，再执行normalizer，然后匹配normalized=true，剩余部分进入原生预分词。不能因为identity就把两次匹配合成一个最长匹配器；相互重叠的标记可能改变优先顺序。本轮保持两次处理，并核验全部1283标记的独立及普通文本夹杂输入。

XGrammar约束路径的条件仍是改写语言L'=Φ(L)且每ID的混淆字节等于原字节的Φ像；stop、宽度及原生编译选项一致。更换词表改变mask中的具体位，但同一词表的A/B逐ID比较不需要修改文法算法。本轮没有把以前的有限论证扩大为任意schema定理。

Guidance还需要canonical分词满足 Tokenize'(Φ(s))=Tokenize(s)。DeepSeek没有实际归一化变换，三层Split里的字符类由llguidance内嵌引擎枚举后求Φ像；量词、alternation、位置与前瞻结构保留，Split顺序不变。当前π保持有效UTF-8、单字符对应与CR/LF，故这些算子作用的字符序列和分段边界对应。最后同rank BPE与added两次匹配保持ID。Qwen的NFC共轭与既有回调继续回归。

通用Split导出目前覆盖已实现的字符集合/Unicode谓词、量词、分组、前瞻/后顾与位置算子；词边界、反向引用及任意inline flag不作近似处理。这是离线tokenizer适配边界，不是在线schema能力门禁。后端原生缺陷仍可能存在；A/B相同错误或相同mask遗漏，不能记作合法输出成功。

## 原始资料

- 官方模型与固定文件版本：https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/60d8d70770c6776ff598c94bb586a859a38244f1
- 官方消息编码说明：https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/encoding/README.md
- 原生vLLM参考：https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/model.py

本次使用用户指定的DeepSeek-V4-Flash仓库，未替换成DeepSeek-V4-Flash-0731、V4.1或修改过image ID的第三方tokenizer。官方preview encoding与当前vLLM内置版本并非完全相同；一致性基准是当前配对vLLM原生流程。
