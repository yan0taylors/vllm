# 方案3.1 边侧明文 Chat 入口设计（边云裸 curl）

2026年12月1日。本文记录把 LWD 边进程变为可信明文 chat 入口的设计。当前状态：代码已完成、本地封闭测试通过，等待 rig 在线验证与用户阶段确认；未 commit。vLLM 与 vllm-ascend 无改动。

## 1 目标与非目标

目标：在边云部署上，客户端用标准 OpenAI `curl /v1/chat/completions` 发明文请求即可完成推理；prompt 的模板渲染、π 信封与 schema 改写全部发生在边进程内；云侧与部署文档既定约束不变——常规服务链路不呈现明文。

非目标：集中式裸 curl（可信网关方案已打样并回退，代码保留在分支 `feat/scheme31-trusted-chat-gateway`）；`/v1/completions` 明文入口（仍只收信封）；`--enable-auto-tool-choice` 文法注入（native parser 用 mixed facade 构文法会产生坐标混杂，另行阶段）；多模态（T05 文本/工具边界不变）。

## 2 复用的既有事实（均已核对代码）

- 边进程跑 mixed 部署，`render_messages` 是 chat 渲染唯一入口；`renderer_cls(config, tokenizer)` 由 `RENDERER_REGISTRY.load_renderer` 构造。
- schema 混淆已就位：`scheme31_backend_route.validate_native_request` 由 vLLM `sampling_params` 校验钩子调用，边路由由 `MIXED_TOKENIZER_STARTUP_MANIFEST + MIXED_TOKENIZER_TRUSTED_ROOT + MIXED_TOKENIZER_SOURCE_DIR` 三元组触发（b4dff24）。
- 输出链路已就位一半：云侧回 hidden states，边前端 `IncrementalDetokenizer.from_new_request`（`vllm/v1/engine/detokenizer.py:63-67`）调用 tokenizer 的 `init_incremental_detokenizer` 钩子；`scheme31_detokenizer` 的文本视图在 σ(π) 坐标内保留原生 stop 语义，API 边界输出 carrier。
- chat 请求的 tools 经 `chat_template_kwargs["tools"]` 传入 renderer；`tokenize=False` 由 `preprocess_chat` 并入。

## 3 模块与接口

| 组件 | 位置 | 职责 |
|---|---|---|
| `scheme31_edge_chat` | 新模块 | 环境三元组门控、可信前端进程级缓存、chat 渲染、stop 转换、输出还原 |
| `MixedRenderer.__init__` | vllm_renderer.py | 启动时 `initialize_edge_chat()`（残缺边环境立即报错；非边静默跳过）；`make_async` 把渲染挪出事件循环 |
| `MixedRenderer.render_messages` | vllm_renderer.py | 先 `render_edge_chat`；非边保持原 `ChatTemplateResolutionError` |
| `MixedVllmTokenizer.init_incremental_detokenizer` | vllm_tokenizer.py | 先 `edge_incremental_detokenizer`；非边回落现有文本视图 |

`scheme31_edge_chat` 公开入口：

- `edge_chat_environment()`：三元组读取。可信映射根是边意图信号——只有终止明文的部署才导出它；仅 BINDING（集中式/云侧）或仅 SOURCE_DIR（测试运行器）→ None；设 TRUSTED_ROOT 后残缺即抛错。
- `initialize_edge_chat()` / `edge_chat_frontend()`：进程级缓存构建 `TrustedFrontend`（`load_trusted_runtime` + `validate_runtime_mapping` + 绑定字段 + `prepare_chat_tokenizer()` 预建），与 `_edge_router` 同模式。
- `render_edge_chat(messages, params)`：门禁（自定义 `chat_template`、`return_assistant_tokens_mask` 拒绝）；提取 tools 与 enable_thinking；tiktoken 源走 `prepare_native_chat`，否则 `prepare_text(render_native_chat(...))`；返回 `(原始消息列表, {"prompt": 信封})`。
- `edge_incremental_detokenizer(facade, request)`：要求文本视图已绑定；逐条 stop 判断——已是 carrier（可信客户端路径）保持，明文则 π→carrier；包一层 `_EdgeRestoringDetokenizer`。
- `_EdgeRestoringDetokenizer`：透传 token ID/计数；`update` 的 matched stop 一次性还原；`get_next_output_text` delta 走增量 `TrustedOutputDecoder`、full 走一次性全量还原。

## 4 在线流程（改后）

明文 curl → 边 api_server（原生 ChatCompletionRequest 校验）→ `render_chat` → **`render_edge_chat`：原模板渲染 + π 信封** → 原生 tokenize（`encode_envelope` → 与原生一致 ID）→ 边 embedding → 数据面上云 → 云 transformer + 结构化输出（约束为边改写后的混合坐标 + 路由键）→ hidden states 回边 → 边 lm_head/采样 → **carrier→π⁻¹→明文** → 原生 reasoning/tool parser → 标准 OpenAI 响应。明文仅存在于 curl↔边进程；WAN 上只有信封、混合 schema 与张量。

## 5 若缺该项的具体反例

| 缺失 | 反例 |
|---|---|
| render hook | 边 curl chat 直接 `ChatTemplateResolutionError`（改动前现状） |
| stop 转换 | 明文 stop 永不命中 σ 坐标内部文本；生成无视 stop 跑满 max_tokens，bench 停止行为错 |
| 输出还原 | HTTP 回 U+E000 carrier；thinking 起止标签与 qwen3_xml 解析永不命中，无 thinking 分离、无 tool_calls |
| 云侧收明文（替代方案） | 云端须载原 tokenizer/模板/π，违反“常规服务链路不呈现明文” |

## 6 已知边界

- stage 1 不支持 auto tool choice 文法；tool_calls 历史、工具模板渲染与输出 tool/reasoning 解析可用。
- logprobs 以 carrier 拼写返回（混合词表为公开制品，无泄密；与可信客户端口径的差异已记录，不拦截）。
- `n>1` 走 vLLM 原生多 choice（可信客户端为 n=1，差异记录）。
- 边进程持有原 tokenizer 两份副本（router 的 native 选择用 + TrustedFrontend 模板用）与 mixed facade，属已知内存成本。
- 无三元组的进程行为不变；集中式 `/v1/completions` 信封路径与云侧零改动。

## 7 验证

本地封闭测试 `tests/test_scheme31_edge_chat.py`（20 项）：环境门控、前端构建缓存与预建、渲染/门禁/tools/tiktoken 分支、stop 转换、还原器 delta/full/matched/跨帧 Unicode。rig 在线验收：curl 场景 S1–S5（非流式/流式/enable_thinking/response_format/stop）+ 负例（明文直打 `/v1/completions` 拒）+ **信封路径与明文路径生成 ID 逐一致** + 全量套件回归 + bench（对照原生边云同条件分开计量）。

## 8 部署入口

见[部署指南第12节](DEPLOYMENT_GUIDE.md#12-边云明文-chat入口)。要点：边进程按混淆部署启动（role=edge）+ 导出 `MIXED_TOKENIZER_TRUSTED_ROOT`、`MIXED_TOKENIZER_SOURCE_DIR`（BINDING 由启动 hook 设置）+ 绑定 `MIXED_TOKENIZER_TEXT_CONFIG` + 按需 parser 旗标；不设 `--chat-template` 与 `--enable-auto-tool-choice`。
