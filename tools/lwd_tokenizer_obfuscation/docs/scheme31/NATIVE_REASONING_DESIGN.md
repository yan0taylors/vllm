# 原生 reasoner 控制查询重放设计

可信侧使用原生 tokenizer 初始化固定 vLLM registry 中的 reasoner，记录构造和控制方法查询过的词表项、控制字符串 encode 结果、convert_tokens_to_ids 结果及必要元数据。云侧用这些有限查询初始化同一个原生类，保留其控制算法和 ParserEngineReasoningAdapter 类型。未知查询拒绝，不提供普通文本 encode、decode、完整原词表或字节逆映射。

控制配置以内容摘要标识，绑定 profile、tokenizer 制品及固定原生源码。每个请求引用一个控制配置，并创建独立原生实例。默认配置用于原生 ReasoningConfig 启动；其起止字符串属性改为已验证的混淆输入 envelope。多 ID 控制标记须在可信构建时验证 envelope 编码结果与原生编码结果完全相同。

词表迭代仅用于原生 HYv4 的结构标记后缀发现。可信侧仍遍历原词表，云侧仅保留原顺序中的尖括号结构标记；不导出被跳过的普通词项。GLM 的模板判断只导出实际字符串包含查询的布尔结果，不导出聊天模板。特殊 tokenizer 类型判断及初始化模式须与原生一致。

36 个 ID 控制注册名使用同一查询重放模块。MuseGlimmer 和 HF 的文本控制判断由独立混淆协议模块处理；ID 构建器明确返回 TEXT_GATE_REQUIRED，统一运行时工厂按部署记录的 format 调用文本模块，绝不以原文 decode 作为 fallback。输出解析与工具请求原生调整继续在可信侧执行。

`publish_native_reasoning_context` 原子发布不可变记录，`load_native_reasoning_context` 仅从可信部署目录按摘要读取。每条 ID 记录上限 256 KiB，文本记录独立上限 16 MiB；文本模块另校验原生源码、输出解码配置、严格字段和协议字节码。4 MiB 的 manifest 只保存默认摘要和记录目录，或小型内联记录集合。该接口不是用户请求上传任意程序的入口。

`TrustedNativeReasoningPublisher` 可直接作为 `TrustedNativeSession.reasoning_context` 回调。它固定 tokenizer 对象和 profile，按请求模式的摘要缓存 context_id，默认容量 32，锁内合并相同模式的并发构建。重复模式不再扫描词表或构建控制记录；模式变化触发新记录；淘汰后重新构建仍发布同一不可变摘要。请求中的原始参数不会保留在 LRU 中。部署须将 tokenizer/profile 视为只读对象，变更时重建 publisher。

`TrustedNativeSession` 复用实际 `OnlineRenderer.render_chat/preprocess_chat` 完成工具调整、请求模式及多模态处理，再传输最终原生 EngineInput。正文约束使用 `resolve_reasoning_ended` 的原生结论；`include_reasoning=false` 和原生 `_grammar_from_parser` 均直接从首 token 启用约束。输出长度上限复用 `get_max_tokens`，包括 generation_config 和实际输入长度。尚未适配的 bad_words 和自由 extra_args 明确拒绝，避免在云侧隐式分词；n/beam/echo/logprobs 仍属于本轮单独设计范围。

验收包含38个注册名的分类、36个原生控制对照、模式变化、多 ID 跨批边界、隐式工具开始、普通内容、历史轮次、空序列及回滚式重复查询。使用合成控制词表验证固定原生算法，不宣称各模型权重或 tokenizer 部署已验证。原生 Granite、HunyuanA13B、MiniMaxM3 某些模式的控制限制保留并单列；不能通过改写控制算法改变原生结果。
