# 六子任务与提交检查点

每项执行顺序固定为：实现/必要验证 → 交付代码逻辑、差异与证据 → 用户检查 → 检查通过后阶段 commit → 记录完整 hash 和 tag → 下一项。

2026-11-11用户确认T01/T02；2026-11-13确认旧方案3.1 T03；2026-11-16授权远端发布与成对记录。本轮授权继续集成134字节策略、多规则产物准入，完成验证后提交和推送。当前实现采用受限schema语义改写，不是原方案3的内部Grammar转译。

当前功能及性能结果见[PRODUCT_ADMISSION_RESULTS.json](scheme31/PRODUCT_ADMISSION_RESULTS.json)，实际功能hash与配套vLLM见[PAIRINGS.json](scheme31/PAIRINGS.json)，版本流程见[PAIRING_POLICY.md](scheme31/PAIRING_POLICY.md)。旧T03配对5125edc/a426579及其192项、300ms未达标证据保留历史，不覆盖本轮结果。新功能提交不预写自身hash，由提交后的文档记录精确配对。

| 子任务 | 内容 | 计划 tag | 状态 / commit |
|---|---|---|---|
| T01 | 离线字节双射、混淆 tokenizer | `demo-t01-tokenizer` | 已批准；`fc1e3b4e463709d2fc26c3a7e3ae93d46d891c41` |
| T02 | 27B 完整 tokenizer 分段验证及轻量模型真实 vLLM 端到端 | `demo-t02-unconstrained` | 已批准；`9b1aa25b6954b49e2985ed7b7963af797a7c25b1`（66项分段、12组真实端到端通过） |
| T03 旧版本 | 受限schema改写与单根FSM完整证书 | 按历史配对检出 | 5125edc/a426579；192项通过，旧性能门槛未通过 |
| T03 134增量 | 扩展前端、多规则产物对应与轻量准入 | 按当前配对检出 | 本轮用户授权实现、验证、commit/push；实际结果见PRODUCT_ADMISSION_RESULTS，hash见配对记录 |
| T04 | 27B 正式权重及 910B3 的集中式核心验证，MTP 关闭 | `demo-t04-core-verified` | 未开始 |
| T05 | MTP 增补设计、证明与测试规格确认 | `demo-t05-mtp-design` | 未开始；提交的是设计/规格 |
| T06 | MTP 实现及功能验证 | `demo-t06-mtp-verified` | 未开始 |

批准后只提交本项经过审查的源码、文档、固定测试和结果摘要，不提交下载依赖、模型原始资产、真实随机置换表或生成制品。本次已获用户明确授权推送方案3.1及配套 vLLM；之后仍按各阶段授权执行。

完整 commit hash 在实际提交成功后写入工作区外层的阶段提交记录，并在本表下一次阶段更新中同步；避免在同一次 commit 的内容里循环记录自身 hash。每次结果交付记录基线、源码文件摘要和测试证据摘要，便于在尚未 commit 时审阅。

## T02 必须在 vLLM 集成条件下验收

本项实现及必要验证完成，用户已确认并提交。2026-11-11 用户批准两层验收：A 层保留 27B 的完整 tokenizer/config 资产作分段差分；B 层用保留目标词表和 ID 的固定随机权重最小模型，真实冷启动 vLLM 并执行推理。27B 正式权重及 910B3 验证移至 T04。A 层不能替代 B 层。

最小模型优先一个原生 Qwen full-attention block，保留完整 248320 输出槽、原 ID、原控制角色，缩小隐藏维度和头数。小模型采用单独的测试配置；不能把缩小后的模型配置冒称为 27B 配置。原生/混淆两路必须复用同一权重文件 SHA。不验证模型质量、完整混合注意力或目标设备性能。

1. vLLM 未启动时，离线生成可部署目录、所需 tokenizer/config/特殊 token 配置、启动命令和 profile/版本/摘要清单。生成新部署目录并切换启动引用即可，不要求覆盖原模型目录。测试模型权重仅构造一次，混淆不改变其数值。
2. 从新进程启动目标 vLLM，实际需要 tokenizer 的前端、引擎和 worker 直接读取混淆制品；记录各进程的实际加载证据。混淆 tokenizer 不从原词表现场重建，也不依赖逆表；缺失制品、错配 profile/摘要或未知控制配置明确失败。
3. 完整文本请求经服务可信前处理（模板、正规化、预切分、added 识别）、混淆分段、服务内加载的混淆 tokenizer，进入原生调度、模型 Prefill/Decode、采样和输出还原。不能以独立调用或预计算整个 prompt IDs 绕过待验分词入口。可信前处理输出显式 added/control ID 属于正常协议。
4. 与同模型、同版本、同配置原生服务比较完整 prompt ID 序列，检查真实模型输出逐 ID 的混淆 bytes、还原、added 身份与 EOS/停止行为；覆盖流式/非流式、中文及跨 token UTF-8。固定解码条件比较输出；数值非确定性须定位并单列，不能自动豁免差异。
5. 提交逐字段配置差异、读取模块、调用链证据、可复现启动/请求命令及限制清单。没有轻量模型真实 vLLM 推理证据不得标为 T02 通过；只完成 A 层必须明确 B 层待验证。关闭 MTP，不提前声明 Grammar、27B 正式权重、910B3 或其他后续子任务已验证。

### 配置字段处理原则

- `bos_token_id`、`eos_token_id`、`pad_token_id` 等保持原数值、类型、配置角色及原生生效优先级，不能擅自合并停止集合。
- 普通及 added token 词面统一映射到混淆 bytes，保留 ID 和 added 标志；非 UTF-8 bytes 使用无损载体。`special=true` 不等同于停止 token。
- 消费特殊 token 字符串的模块逐处适配到明确的 ID/角色或混淆 bytes；只改配置字符串、不改消费逻辑不算完成。文本 `stop`、跨 token 匹配及输出过滤分别验证；未适配能力明确拒绝。
- 模板、正规化、预切分表达式在可信入口按原语义执行；置换表供可信输入/输出处理。集中式可同机，未来迁至边侧。不能对配置 JSON 字段名、语法或加载器/架构类名盲目置换。

## 方案3.1 T03 与后续检查点

本轮134策略在可信入口检查原生A与混淆B的实际执行字段与全部ID缓存分类对应，生成明确标识的产物证据，`runtime_proof=false`。旧policy保留旧单根FSM的完整证明域；不能把旧全前缀结论自动扩展到新多规则产物。EngineCore默认不做独立B/C比较，可选debug按证据格式分派。新生命周期、失败处理、语义前端及已测边界见[增补设计](scheme31/PRODUCT_ADMISSION_DESIGN.md)和[当前运行入口](scheme31/README.md)。

本轮XGrammar核心不修改，vLLM继续沿用既有配套版本；serialize_json仅用于只读验收。原方案3的Grammar字节替换、反序列化编译和内部四处适配仍属于独立路线。历史[T03检查点](scheme31/T03_CHECKPOINT.md)保留旧版本事实，新的当前状态见[结果摘要](scheme31/PRODUCT_ADMISSION_RESULTS.json)。

T04 和 T06 验收时分别重列限制：原生已支持但 Demo 未验证、Demo 明确拒绝、原生本身受限；每项附依据、适配工作及优先级。优先级结合 Agent 实际场景评估，不因尚未测试就断言不可支持。

S6–S8 保持上一版顺序：集中式测量 → 基于实测与已有自研引擎设计边云拆分 → 理论性能评估与选型。实际边云开发仍在其后。

## 远端与历史交付

prototype 为 `Catherine-Chu/vllm-mixed-tokenizer-demo` 的 `demo/scheme3.1`；配套 vLLM 为 `Catherine-Chu/vllm` 的 `demo/scheme3.1-structured-output`。两者按配对清单检出，不以两个分支 HEAD 自动视为兼容。文档归档提交与功能提交分开记录；新134功能增量追加配对，不改写旧配对及原始验证证据。

T02 tag 保存原审阅快照，`demo-t02-handoff` 固定 T01/T02 历史完整交付。旧报告的待审状态和绝对路径保留作审计证据，当前状态以上方 T03 记录为准。910B 尚未验证，CPU 启动器和 CPU 补丁不作为 NPU 启动方案。公开原 tokenizer/config 固定快照保留在历史 Release 附件；实际随机置换表和模型权重均不上传。
