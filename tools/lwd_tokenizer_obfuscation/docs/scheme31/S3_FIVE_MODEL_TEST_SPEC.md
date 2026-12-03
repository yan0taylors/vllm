# 五系列模型的配置驱动适配与验证规格

本轮沿用 132 字节可动子集。模型名称只用于资产来源和报告，不参与分词算法分支。先从 vLLM 实际加载路径识别 tokenizer，再按有效算子及组合选择已实现转换器；新算法只新增一次公共能力。不能通过在线“未证明”schema 门禁减少覆盖用例。

## 来源范围与最小增补

| 系列/快照 | 实际流水线 | 当前最小增补或边界 |
|---|---|---|
| Qwen3.8-27B / 37561816e66b5b9153b1b64c10968c18c1e6f4a0 | NFC、已有 Qwen Split、ByteLevel BPE | 分词数据与旧快照相同；绑定外部模板和 response 配置，重跑实际流程 |
| DeepSeek-V4-Flash / 60d8d70770c6776ff598c94bb586a859a38244f1 | identity、三个顺序 Split、ByteLevel BPE | 复用前轮来源；保留 added 两次匹配、重叠 ID 与 PAD/EOS 角色 |
| GLM-5.3 / ba32f8c19c8738e2c57c71798c601d477a7bf844 | identity、GPT4 类 Split、ByteLevel BPE，ignore_merges=true | 通用整段词表优先查找；通用局部忽略大小写正则转换 |
| MiniMax-M3 / 8f11016727d9e05be3ca12d45ce8ad88ccb2bafe | NFC、o200k 类 Split(Removed,invert=true)、ByteLevel BPE | 保留 Split behavior/invert 参数；转换 Unicode 类与局部大小写语义 |
| Kimi-K3 / 1f5d44f794ef598de7b6f529ef7923729b7e5408 | tiktoken ranks、特标策略、分块及 Han/集合运算 regex；无 HF tokenizer.json | 可信原生完整 encode 后，将普通 token 对应混淆字节段交云端 BPE 复算；added 事件保留 ID。XGrammar 原生可达，Guidance 原生拒绝，记录 NATIVE_UNSUPPORTED，不新增桥接 |

后三项依据并行资产静态审计，精确字段以各 `source/SOURCE_ASSETS.json` 与后续原生能力记录为准。不能把创建仓库日期写成正式发布日期。DeepSeek 复用前轮资产，不替换为 0731、V4.1 或 Pro。

## 组合一致性论证提纲

1. **冻结有效语义。** 使用原生加载后的配置和后端导入后的有效流程，不只读原始 JSON。特别是 Guidance 内嵌 tokenizer 0.21.2 的导入处理会移除 Prepend，并调整 Metaspace prepend_scheme；不能把未经过该处理的 Python 0.23.2 行为直接当作 forcing 基线。
2. **带类型的算子契约。** 对文本、分段序列、added 事件、ID 序列、控制状态分别定义表示映射。ID 域使用恒等映射，文本域使用 Φ；分段保持边界和顺序。逐算子证明 `F' ∘ ρ_in = ρ_out ∘ F`，则顺序组合自动得到完整流水线对应关系。状态、优先级和边界条件必须进入契约。
3. **字节 BPE。** 同步词条字节与 merge 引用，ID/rank 不变，因此候选 pair、优先级和合并位置不变。`ignore_merges=true` 的整段词表查询也由双射保持命中/不命中；不能无条件跳过该步骤。
4. **Split。** 先在实际目标引擎确定 Unicode 字符集合和 casefold 轨道，再求 Φ 像；保持 alternation 优先级、量词、前瞻、behavior、invert、每层输入片段和顺序。多个 Split 不能合成一个 OR。Removed/invert 需要证明保留和丢弃片段的选择均对应。
5. **归一化和 Added。** NFC 导出规范分解、组合和顺序规则；identity 无变换。保持 normalized=false 匹配→normalizer→normalized=true 匹配的顺序；新增 flags 时单独适配。不能直接用未映射的 Unicode 判词规则。
6. **tiktoken。** 本轮可信端调用已审核、逐文件哈希绑定的官方原生完整 encode，保留其 allowed/disallowed-special、Unicode错误处理及超长分块规则；不能称作仅预分词。得到的普通 token 转为逐 token 混淆字节段，云端以同 rank 的完整段查询/BPE 恢复同 ID，added 事件直接保持其 ID。词条 bytes 经 Φ 双射，完整段查找命中和返回 ID 相同；每段分界禁止额外跨段合并。tiktoken 依赖版本单独绑定，云端不加载此依赖或源代码。
7. **输出与控制。** 每 ID 的混淆字节对应不等于 decoder 所有行为已成立；需保留特殊 ID、增量 UTF-8、stop 截断、skip/spaces 选项、prompt priming。模板和 parser 优先复用原生接口；数字控制 ID 不混淆。
8. **XGrammar。** 在 `L'=Φ(L)`、逐 ID 字节对应及原生选项/控制 ID 相同的前提下讨论 mask；普通输入是否兼容仍依赖公共流水线。原生编译缓存/索引的实际一致性需全词表测试，不从语言等价直接扩大为所有优化路径定理。
9. **Guidance。** 四个原生可达 HF 模型还需 canonical callback 共轭 `C'(Φ(s))=C(s)`。保留 default forcing/slicer/rollback。Kimi 原生 slow tokenizer 不满足 Guidance 支持接口，本轮按用户要求不扩展该能力，保留独立原生拒绝证据。

## S3 分层验收

| 层 | 用例与检查 | 结果分类 |
|---|---|---|
| 来源 | 官方固定 revision、文件 SHA、有效加载模式、全部真实 ID、padding、特殊角色 | 来源错误与算子缺口分开；不下载原权重 |
| 启动装配 | 继承 trust_remote_code 布尔值仍只加载本地混淆制品；HF带辅助tiktoken文件仍按实际rank kind分派；输出视图和HTTP stop入口共用配置解析 | 坏制品与未知配置仍拒绝；slow新字段不能只在单个消费者通过 |
| 单算子 | ignore_merges 命中/未命中；casefold/Unicode集合；Split behavior/invert；层次 Sequence；added flags；tiktoken 特标和分块边界 | 对照真实原生算子；不以另一个库的近似数据代替 |
| 组合 encode | 中文、代码缩进、CRLF、NFC/非NFC、Unicode、多数字、全部 added 及相邻/嵌入文本；随机串；长度边界前后 | 原生与混淆完整 ID 列表；文本还原相同但 ID 不同仍失败 |
| TI/LLTokenizer | 全词表逐 ID bytes、特殊分类、EOS/padding；Guidance callback 对照有效原生引擎 | 每个模型独立核对，不能因词表宽度相同视为复用 |
| mask | 复用已证和未证语义 corpus，完整模型 ID 宽度及实际前缀；一般 FSM/JSON/中文/递归/后端特有约束 | 原生 serialize/compile/runtime 失败、双方同拒绝、混淆单侧错误、mask差异分别记录 |
| 小模型 HTTP | 每模型生成固定随机单层网络，embedding/head 保持官方完整词表宽度；同模型 A/B 权重逐文件相同 | 普通请求、SSE、choice、regex、JSON、中文、代码缩进、stop、max_tokens、cache命中；比较所有输出 ID、prompt ID、恢复文本、finish_reason |
| 模型协议 | 原生模板及 thinking/tools 输入配置；Kimi 只在可信侧使用已审核、哈希绑定的官方 loader | 模板输入对照不等于完整 parser 生成验证；Kimi Guidance 原生拒绝单列，不算混淆缺陷或通过 |

所有模型运行同一套测试组织程序，不按模型名复制 HTTP harness。复用 `validate_scheme31_model_tokenizer.py` 的准备/运行/证据分类；新增 matrix 程序负责资产表、通用 tiny 生成、分阶段编排与聚合。准备与正式验证分离；源码改变期间只运行开发诊断。最终冻结后记录每次验证前后源码摘要和不可变制品摘要。

全量随机小模型网络不是正式模型网络，没有真实 MTP、多模态前向、NPU、吞吐或 TTFT 性能结论。原生不支持的组合必须保留明确说明，不能用双方失败计作生成通过。

## 复现命令

见 [五模型操作指南](FIVE_MODEL_DEPLOYMENT.md)。固定来源文件见 [资产清单](FIVE_MODEL_ASSETS.json)，最终结果见 [汇总](FIVE_MODEL_RESULTS.json)。
