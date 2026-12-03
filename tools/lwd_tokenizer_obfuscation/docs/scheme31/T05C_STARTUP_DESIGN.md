# 方案3.1 T05c 统一启动与按需制品设计

可信在线π定位和Session装配边界已由后续 [T05e设计](T05E_TRUSTED_ONLINE_DESIGN.md)补齐；完整部署命令见 [操作指南](DEPLOYMENT_GUIDE.md)。本文件保留本阶段配置生成与云侧启动说明。

本增量把可信制品准备与云侧服务启动分为两个独立程序。可信程序先调用固定版本 vLLM 的原生参数解析和配置构造，只提取影响制品生成或解释的实际配置，按需生成或复用制品；人手工复制整个制品目录；云侧 vLLM 在自身启动过程中选择混淆 tokenizer、加载制品并验证这些依赖。不会逐项比较完整服务配置，没有新增自动跨机器传输服务。

继续使用 `demo/scheme3.1` 与 `demo/scheme3.1-structured-output` 配对分支。T05c 已分阶段发布；本文第7、8节按本轮 T05d 配置输入与诊断需求修订，修订尚未提交。本文增补 T05b，不替代既有 schema 一致性范围、原生缺陷说明或第三优先级限制。测试结果和冻结代码摘要由本轮结果报告统一记录，本文不预先声明未完成的验证通过。

## 1. 启用规则与边界

命令行参数可以覆盖静态配置文件；启动脚本也可以在执行前动态拼接参数。只要把最终参数交给可信准备程序，就能在模型服务启动前调用原生解析器获得制品依赖。可信端未收到的后续覆盖不能预先推断，云侧只对影响制品的差异拒绝加载。

新增 `--enable-tokenizer-obfuscation`、`--no-enable-tokenizer-obfuscation` 和 `--tokenizer-obfuscation-artifacts`。前两者对应一个可选布尔值，最后一个参数指定准备程序返回的 `startup-<配置摘要>.json` 清单文件。目录简写仅用于含 `startup.json` 的旧单 bundle，不用于自动选择同一模型的多个配置。

| 启动配置 | 行为 |
|---|---|
| 显式启用混淆 | 加载指定制品；缺少制品或配置不一致时启动失败 |
| 未启用或显式关闭，但显式配置约束后端、reasoner、工具约束相关选项、混淆 tokenizer 模式或混淆制品路径 | 在配置阶段告警，强制启用；不能在缺制品时退回原生 tokenizer |
| 未启用，且只有 vLLM 原生默认 `backend=auto` | 不强制启用；使用原生 tokenizer 与原生推理流程 |
| 启用混淆，服务配置需要约束能力且后端为 `auto` | 可信准备与云侧启动均固定为本分支已实现的 XGrammar，再验证实际生效配置 |
| 启用混淆，但显式指定 Guidance、Outlines 或 LM Format Enforcer | 拒绝；T05c 没有实现这些后端的混淆适配 |

强制启用只依据显式配置组合，原生默认 `auto` 不等于“已经启用约束”。这一口径已由用户确认。显式的 `disable_any_whitespace`、`disable_additional_properties`、`enable_in_reasoning`、非默认工具 strict 配置等也参与能力判断；它们不能绕过制品选择。

启动时不能预知未来任意请求是否携带 schema。未启用混淆的原生服务继续遵循原生请求行为，不会因一条新请求在运行中切换 tokenizer。已经启用混淆、但只准备普通文本能力的服务拒绝约束请求，要求按约束配置重新准备制品并重启。自动切换 tokenizer 或热替换整个 profile 不在本增量内。

既有 T05/T05b 脚本使用显式 `mixed_bytes` 和旧环境变量的启动路径暂保留兼容告警；新部署使用统一 `startup.json`，不要求人工填写多个 `MIXED_TOKENIZER_*` 变量。旧路径仍受已有制品与请求校验约束，不是新增的原生明文回退。

## 2. 三阶段流程

```text
可信机器
  同一组原生服务参数 + 原 tokenizer + 既有混淆制品/私有映射
        │ 原生 make_arg_parser / AsyncEngineArgs / create_engine_config
        ▼
  实际生效配置 → 按需导出或校验后复用 → portable startup bundle
        │
        │ 人工复制完整目录；不复制原 tokenizer、私有映射或模型权重
        ▼
云侧机器
  原生 vLLM 启动参数 + --tokenizer-obfuscation-artifacts
        │ 早期选择 tokenizer/控制制品；原生解析其余配置
        ▼
  最终 VllmConfig 提取制品依赖 → 与 manifest 一致才绑定制品
```

可信阶段只解析配置、导出控制和初始化制品，不启动模型服务，不执行模型 forward。多模态预算导出会运行原生 processor 并生成原生 profiling dummy；这不等于执行模型 encoder。约束能力导出只建立配置绑定和空 admission store，不编译未来请求的 schema。

两台机器可以使用不同的本地模型目录、制品目录、端口和运行资源配置。仅影响选中制品的实际值必须一致。例如普通文本改变 max_model_len 不重新导出 tokenizer；多模态 max_model_len 决定 dummy 内容，变更则选择新的 MM 制品。max_num_batched_tokens、并发和 chunked prefill 不作为统一制品指纹；云侧仍执行既有 dummy 是否容纳于实际 profiling 窗口的局部检查，不任意截断输入。平台差异只在改变制品依赖时要求显式统一参数，不猜测或覆盖原生运行配置。

## 3. 制品内容、复用和可移植性

启动清单格式为 `scheme31-startup-v1`，包含 `binding`、`effective_config`、`capabilities`、`preparation_inputs`、`assets` 和 `files_sha256`。`effective_config` 沿用字段名，内容已收窄为分组件的制品依赖，不是完整 VllmConfig 快照。

`binding` 绑定 `profile_id`、混淆 tokenizer 摘要、映射 commitment 和模型词表宽度。`profile_id` 是本项目新增的不透明部署标识，不能代替制品摘要或兼容性检查。制品目录仅含混淆运行资产；完整字节映射始终留在可信端。

| 能力 | 按需制品 | 生成条件与用途 |
|---|---|---|
| 普通文本 | 四个 tokenizer 部署文件、输出文本配置 | 启用混淆的基础路径；保持原 ID，并让文字 stop 使用已有 μ 输出视图 |
| 约束解码 | `grammar/config.json`、初始空 `admission.sqlite3` | 服务显式配置约束能力；配置绑定原生编译参数与既有验证策略，不离线枚举请求 schema |
| Reasoner | 默认不可变 context、context ID | 服务实际选择原生 parser；云侧加载通用控制适配器，可信端按原 parser 导出 |
| 原生 thinking 控制配置 | `reasoning-ids.json` | 记录原生 ReasoningConfig 是否存在、是否启用及三组已解析 ID；不导出控制字符串明文 |
| 多模态 | 原生预算、单项及组合 dummy、processor manifest | 原生模型实际启用多模态；绑定 MM 配置、模型和上下文长度 |
| worker 协议查询 | 初始空控制查询配置 | 多模态模式按需追加时间戳等有限协议查询；不导出通用明文 tokenizer |

可信程序复用既有 T01/T02 混淆 tokenizer，而不修改其 ID 或重新训练词表。其复制范围严格限定为部署合同中的四个文件；即使旁边存在原 tokenizer 备份，也不会随目录递归复制到云侧。

所有资产引用使用相对路径。云侧在本机缓存目录生成带本机绝对路径的派生配置，使原有 reasoner、admission 和 MM 读取接口继续工作。派生配置不修改带摘要的原始文件。

默认独立程序使用按模型组织的 catalog。先根据模型标签与最终模型配置摘要确定模型目录，再根据制品依赖、能力、profile、tokenizer、相关软件身份和导出小配置内容计算配置摘要。同一输入命中已有清单时，重新校验文件并完整复用；不同制品依赖在同一模型目录新增清单，不覆盖旧清单。只改端口、模型路径拼写或不影响制品的运行参数，可以命中同一清单。低层单 bundle helper 仍对同一输出路径的制品依赖错配拒绝，供内部构建和兼容使用。

```text
输出根目录/
  models/<模型标签>-<模型配置摘要>/
    startup-<配置A摘要>.json
    startup-<配置B摘要>.json
    tokenizers/<内容摘要>/...
    text/<内容摘要>.json
    reasoning/ids/<内容摘要>.json
    reasoning/contexts/<context_id>.json
    processors/<内容摘要>/...
    grammar/configs/<内容摘要>.json
    state/admission/<绑定摘要>.sqlite3
    state/controls/<tokenizer摘要>.json
```

相同内容的 tokenizer、输出文本配置、reasoning ID 和 processor dummy 按内容摘要共享存储，不因新增配置而保留重复副本。配置级清单分别引用共享对象；可写 admission 和控制查询位于 state，新增配置不能用空 DB 覆盖已有在线记录。catalog 加文件锁，完整组件写成后才发布配置清单。跨机器复制整个模型目录，即可保留共享引用；只复制一个 JSON 清单是不完整部署。

软件身份只包括选中制品的生产/解释依赖版本和相应源码摘要；scheduler、模型 forward、启动器或 catalog 的无关代码变化不使普通 tokenizer 制品失效。相关解释代码改变时才不能沿用旧身份。新配置首次构建仍可能临时生成可共用的组件，再按内容摘要去重；“无重复”指最终 catalog 存储，不承诺跨配置构建过程完全不重算。相同制品依赖再次命中则不重新导出 tokenizer、context 或 dummy。

初始 admission DB、可追加的协议查询和后续新 reasoner context 属于运行时交付状态。不可变文件摘要不覆盖会被正常更新的 DB 和协议查询文件；默认 reasoner context 仍按不可变文件校验。每种状态自身继续执行其 profile、制品和内容校验。这里的摘要是配置错配检测，不新增针对恶意替换整个目录的认证协议。

## 4. 模块与接口

| 位置 | 接口或修改 | 目的 |
|---|---|---|
| 独立模块 `scheme31_prepare_startup.py` | `parse_native_service_args(service_argv, source_tokenizer)` | 用原生 parser 和 EngineArgs 解析实际生效配置；可信阶段不执行云侧加载 hook |
| 同上 | `prepare_startup(demo, source_tokenizer, output, service_argv)` | 按需生成、验证复用、封装可移植制品；返回 `startup.json` |
| 独立模块 `scheme31_startup_catalog.py` | `prepare_model_startup(demo, source_tokenizer, output, service_argv)` | 默认上层入口；按模型组织、多配置独立清单、内容共享与在线状态保留 |
| 独立程序 `python -m mixed_tokenizer.scheme31_prepare_startup` | `--demo --source-tokenizer --output -- 原生服务参数` | 将可信准备作为独立可运行程序，不自动复制到另一台机器 |
| 独立模块 `scheme31_startup_inputs.py` | `semantic_mm_options(config)` | 只提取影响 MM dummy、预算及其解释的选项；排除 cache 容量、IPC、调度等运行资源配置 |
| 独立模块 `scheme31_startup_identity.py` | `software_identity(capabilities)` | 仅选中组件的依赖版本和相关解释源码参与复用身份 |
| 独立模块 `scheme31_startup.py` | `requested_capabilities`、`effective_config_snapshot` | 使用同一规则描述可信与云侧的能力和制品依赖配置 |
| 同上 | `configure_server_args` | API 参数复制到 EngineArgs 前选制品、加入请求 guard，并保留原生配置供最终对照 |
| 同上 | `configure_engine_args` | 原生 tokenizer/reasoner 初始化前选择混淆 tokenizer 和已绑定控制制品；覆盖程序化 EngineArgs 路径 |
| 同上 | `validate_engine_config` | 原生默认值解析完成后比较制品依赖投影；不比较全部服务参数 |
| vLLM `engine/arg_utils.py` | 新配置字段、CLI 参数及启动 hook | 在原生生命周期内完成选择和校验，避免外置脚本漏掉程序化启动 |
| vLLM `utils/tokenizer_obfuscation.py` | 可选加载桥接 | 原生默认服务不依赖混淆包；显式相关配置才加载独立模块 |
| 原生 API 启动入口 | 参数检查及 parser 导入前调用服务器 hook | 防止原生 parser 提前拿到错误 tokenizer，自动安装必要中间件 |
| `service_guard.py`、`client.py` | 普通请求和约束请求分流 | 普通请求不要求 registrar 或 admission store；带约束才进入既有改写与验证路径 |

本增量不修改 XGrammar 核心、模型 forward、scheduler 或 sampler 的算法。既有 T03/T05/T05b 后端 hook、输出适配和 MM 工厂继续使用；新修改的完整文件清单、代码行数与配套 patch 以最终报告为准。

## 5. 请求运行流程

### 普通文本且已启用混淆

可信 `TrustedInferenceClient`/frontend 完成原生文本预处理边界识别与字节混淆，发送混淆 envelope；云侧混淆 tokenizer 执行 BPE，得到与原生一致的 ID；原生模型采样推进；可信输出解码器还原内容。当前路径不是“可信端先分完所有普通 ID 再交给云侧”。

该请求不调用 schema 改写、ConstraintRegistrar 的双路编译、一致性产物验证或 GrammarMatcher。即使服务同时准备了约束能力，普通请求也不因这些资产存在而执行文法计算。文本 stop 所需的输出视图属于停止语义适配，不属于文法混淆。

### 带约束或工具约束

可信入口按原生请求规则确定最终有效 schema，再调用既有 A/B 验证与缓存；只有验证通过的混淆 schema 可提交。云侧仍按既有 ingress-only 边界，使用相同 XGrammar 配置编译 C 并运行 Matcher。统一启动只自动绑定配置，不删除 A/B 入口验收，也不恢复默认 B/C 再验证。

动态 admission 证据在集中式部署中通过共享本地 store 交付。跨机器时，需要在请求提交前安装相应证据；本轮没有新增 DB 同步协议或网络传输。不能把一次复制初始空 DB 描述为已经解决所有后续动态 schema 的跨机交付。

### Request-level reasoner

默认 context 在准备阶段生成。不同请求模式仍由 `TrustedNativeReasoningPublisher` 按实际模板参数按需生成、缓存和发布；同一模式复用已有 context，不能一次导出所有未来模式。

集中式部署可使用受控共享目录。跨机器时，新的 context 文件必须先手工安装到云侧 context 目录，再提交引用它的 `context_id`；未知 context 拒绝。当前按请求 context 引用的完整接入是 `TrustedNativeSession` 到引擎 API，不是新增的公开 HTTP context 上传接口。不得声称统一启动已实现跨机器请求级自动同步。

### 多模态

可信原生 renderer/processor 继续生成最终处理输入；云侧自动绑定预算与 dummy 适配器，并消费已处理 ID、张量和布局。普通文本 envelope 与处理输入在模型输入 ID 处汇合，但处理输入不会再次运行云侧 BPE。MM 输入没有因此获得媒体内容隐藏能力。

## 6. 配置一致性的必要修改与例子

1. **启动前选择 tokenizer。** 若先让 ReasoningConfig 用混淆 tokenizer 编码原始 `<think>` 字符串，输入合同会拒绝或返回不对应的 ID。可信端先导出原生 ID，云侧在原生初始化前装入绑定的 ID 数组，使控制 ID 保持原值。
2. **区分“有 parser”与“有 ReasoningConfig”。** 仅在 `structured_outputs_config` 中配置 reasoner 时，原生可只具有文法区间识别，不创建 thinking budget 配置。若云侧因存在 context 就新建 ReasoningConfig，会额外改变 thinking budget 行为。`reasoning-ids.json.present` 保留原生对象是否存在，`enabled` 与三组 ID 分别保留其实际状态。
3. **绑定真正影响 MM 产物的参数。** 可信按上下文 512、图像上限 1 导出的 dummy，不能直接给上下文 1024、图像上限 4 的服务使用；但把 processor cache 从 4 GiB 改成 8 GiB 不改变同一份 dummy。新 manifest v3 只绑定语义 MM 选项、actual dtype、上下文与模型配置；旧 v2 仍按原完整 MM hash 校验，不能静默改变既有制品的解释合同。
4. **固定实际约束后端。** 工具配置在原生 `auto` 下可能到请求阶段才选择后端；混淆侧若落到未适配后端，现有一致性结论失效。准备与启动统一固定 XGrammar，并记录这一实际配置；其他后端明确拒绝。
5. **人工迁移后重新解析路径。** 把可信机器的绝对 context 路径直接写入云侧环境会读取失败，甚至读到另一份部署。portable manifest 保留相对引用，云侧解析到实际安装目录，再执行 profile 和文件绑定校验。

这些改动维护的是既有推理和约束语义，不扩大任意 schema、任意缓存历史或任意模型的一致性证明范围。原生 Token/ExcludeToken 缓存缺陷、文本 gate 的 regex 限制及 T05b 未验证能力继续有效。

## 7. 操作示例与验收限制

已激活方案3.1环境后，在可信机器运行：

```sh
"$SCHEME31_PY" -B -m mixed_tokenizer.scheme31_prepare_startup \
  --demo /trusted/mixed-demo \
  --source-tokenizer /trusted/original-tokenizer \
  --output /trusted/export/catalog \
  --service-config /trusted/config/vllm.yaml \
  --env-file /trusted/config/vllm.env \
  --model /trusted/model --dtype float32 --max-model-len 512 \
  --language-model-only
```

原生运行资源参数（例如并发、调度、enforce-eager）写入完整服务YAML，不作为新的可信生成CLI覆盖参数。程序返回具体 `model_directory` 和 `startup_manifest`。人工把该模型目录完整复制到云侧。云侧使用同一组制品相关参数启动 vLLM，只改变本地模型路径、制品路径及端口等非语义参数：

```sh
"$SCHEME31_PY" -m vllm.entrypoints.openai.api_server \
  --model /cloud/model --enable-tokenizer-obfuscation \
  --tokenizer-obfuscation-artifacts /cloud/model-artifacts/startup-<配置摘要>.json \
  --dtype float32 --max-model-len 512 --max-num-seqs 4 \
  --max-num-batched-tokens 512 --language-model-only --enforce-eager
```

需要约束时，两侧都增加 `--structured-outputs-config '{"backend":"xgrammar"}'`，继续使用同一 catalog 输出根目录，程序自动新增或复用相应配置清单；需要 reasoner 时，两侧给出相同原生 parser 和默认模板参数。云侧自动选择 `scheme31_native` 控制适配器，不要求操作者手工输入其内部插件路径。

统一启动不等于所有模型的端到端验证完成。全模型原生类路由、真实 tokenizer、MM processor、实际 encoder、真实 MTP、910B3 和性能验收必须分别记录。T05c 不新增全模型覆盖、正式 27B/MTP 真机、300 ms 额外编译时延或部署 TTFT/吞吐达标声明。

## 8. 混淆相关配置输入逐项对照

本节替换原概括表，逐项对应配置文件、字段及命令行覆盖。当前失败诊断与可信CLI设计见 `T05D_STARTUP_DESIGN.md`。

本表针对固定 vLLM 0.32.0 与方案3.1 T05d。逐项列出实际配置来源、字段、默认值、vLLM覆盖参数和可信生成入口支持度。33个原生覆盖action包含一个模型位置参数；99行还展开JSON子字段、环境、继承配置和内容输入，不能把99行误读为99个可覆盖命令行参数。

原生服务只在显式 `--config /path/vllm.yaml` 时读取YAML；`./vllm.yaml`、`./.env` 是可信生成CLI的默认路径。环境文件不是vLLM YAML，其键没有通用的原生CLI等价覆盖。服务参数优先级：原生默认 < YAML < CLI；环境优先级：原生环境默认 < 进程环境 < 可信env文件允许键。

“允许”表示本轮入口可以传递该输入，不表示全部模型/processor组合已经实测。条件相关输入仅在改变最终制品依赖时产生新变体。源码定位保存在同名JSON的source_refs中。

## 原生服务参数

来源：原生服务 YAML：用户 --service-config 指定；可信入口默认 ./vllm.yaml；云 vLLM 仅显式 --config 路径，无固定默认 YAML。

| 字段 | 默认值或推导 | vLLM启动覆盖参数 | 可信CLI支持 | 影响制品与条件 |
|---|---|---|---|---|
| 模型位置参数 | None；若指定，覆盖 --model/YAML model | <model positional> | 是 | 模型资产定位、catalog模型目录；最终词表/HF内容；全部，模型内容需与既有 tokenizer/profile 对应。 |
| model | Qwen/Qwen3-0.6B | --model | 是 | 模型资产定位、catalog模型目录；effective_config.vocab_size；MM HF摘要；全部；不按绝对路径拼写生成身份。 |
| hf-config-path | 无 / None | --hf-config-path | 是 | effective_config.multimodal.model_config_sha256、vocab_size；模型配置来源；同内容不同路径可复用。 |
| revision | None，原生采用来源默认 revision | --revision | 是 | 实际模型/HF配置及processor资产；来源版本选择；身份看内容，不看原参数字符串。 |
| code-revision | None | --code-revision | 是 | 实际原生配置/代码来源；仅内置受支持实现；本入口不开放 trust_remote_code=True。 |
| tokenizer-revision | None | --tokenizer-revision | 是 | reasoning/MM 的原 tokenizer 选择与源文件绑定；--source-tokenizer 当前固定本地来源，实际校验文件摘要。 |
| config-format | auto | --config-format | 是 | 最终 HF 解析结果；原生格式解析；不是把格式名称额外加入全服务指纹。 |
| hf-overrides.<原生 HF 配置字段> | {} | --hf-overrides | 是 | effective_config.vocab_size / multimodal.model_config_sha256；任意 HF JSON 字段由原生解析；真正改变 HF 内容则新模型目录/组件。 |
| tokenizer-mode | auto | --tokenizer-mode | 是 | reasoning.native_tokenizer_mode / multimodal.native_tokenizer_mode；reasoning 或 MM；并不代表所有原生 tokenizer 实现已经通过功能验证。 |
| dtype | auto → 原生按模型 dtype/平台解析 | --dtype | 是 | multimodal.dtype；仅 MM 制品；普通文本不重造 tokenizer。 |
| max-model-len | None → HF/tokenizer/sliding-window 推导；auto/-1可受运行资源探测影响 | --max-model-len | 是 | multimodal.max_model_len；仅 MM；普通文本不校验该值。 |
| disable-sliding-window | False | --disable-sliding-window / --no-disable-sliding-window | 是 | 间接改变 multimodal.max_model_len；MM 有 sliding-window 派生限制时。 |
| language-model-only | False | --language-model-only / --no-language-model-only | 是 | capabilities.multimodal/control_queries；MM制品有无；模型具备多模态架构时。 |
| limit-mm-per-prompt.<模态>.{count,width,height,num_frames等} | {}；未指定模态的原生count为999；具体dummy字段按模态默认 | --limit-mm-per-prompt | 是 | multimodal.processor_options.limit_per_prompt；MM；完整嵌套对象，不只count。 |
| enable-mm-embeds | False | --enable-mm-embeds / --no-enable-mm-embeds | 是 | multimodal.processor_options.enable_mm_embeds；MM；EC/KV消费者可能原生强制为true。 |
| interleave-mm-strings | False | --interleave-mm-strings / --no-interleave-mm-strings | 是 | multimodal.processor_options.interleave_mm_strings；MM。 |
| mm-processor-kwargs.<HF processor支持字段> | 无 / None | --mm-processor-kwargs | 是 | multimodal.processor_options.mm_processor_kwargs；MM；JSON字段在原生processor解释范围内。 |
| mm-processor-device | auto → 在kwargs中未显式device时按EC角色/IPC/平台推导 | --mm-processor-device | 是 | multimodal.processor_options.mm_processor_kwargs.device；MM；kwargs.device显式值优先于此快捷参数。 |
| media-io-kwargs.<模态>.<原生media选项> | {} | --media-io-kwargs | 是 | multimodal.processor_options.media_io_kwargs；MM；例如video.num_frames可改变dummy。 |
| mm-device-do-normalize | CLI None → 按模型是否支持解析；Rust frontend还可能强制false | --mm-device-do-normalize / --no-mm-device-do-normalize | 是 | multimodal.processor_options.mm_device_do_normalize；MM；本新CLI拒绝Rust frontend启动。 |
| mm-hasher-algorithm | blake3 | --mm-hasher-algorithm | 是 | multimodal.processor_options.mm_hasher_algorithm；MM；dummy数据包包含mm_hashes。 |
| video-pruning-rate | 无 / None | --video-pruning-rate | 是 | multimodal.processor_options.video_pruning[1]；MM；None/0规范化为无pruning。 |
| video-pruning-method | evs | --video-pruning-method | 是 | multimodal.processor_options.video_pruning[0]；仅rate>0时生效，原生模型需支持。 |
| default-chat-template-kwargs.<parser使用字段> | None → {} | --default-chat-template-kwargs | 是 | reasoning.default_parser_kwargs；默认reasoner context；仅reasoning；请求级kwargs仍按需生成/缓存。 |
| reasoning-parser |  | --reasoning-parser | 是 | reasoning.parser/入口；默认context及reasoning IDs；配置该入口会同时影响原生structured gate与budget默认。 |
| tool-call-parser | 无 / None | --tool-call-parser | 是 | capabilities.structured_outputs；显式配置后需要grammar资产；实际工具解析保留原有支持边界。 |
| enable-auto-tool-choice | False | --enable-auto-tool-choice / --no-enable-auto-tool-choice | 是 | capabilities.structured_outputs；true需要有效tool-call-parser；原生校验仍执行。 |
| tool-strict-level | auto | --tool-strict-level | 是 | capabilities.structured_outputs；非auto启用约束能力；不同请求schema仍在线处理。 |
| ec-transfer-config.<原生EC字段> | 无 / None | --ec-transfer-config | 是 | 派生 MM allow_missing_mm_embeddings/enable_mm_embeds/device；MM；整个EC对象不进入制品key。 |
| kv-transfer-config.<原生KV字段> | 无 / None | --kv-transfer-config | 是 | 派生 MM allow_missing_mm_embeddings/enable_mm_embeds；MM；整个KV对象不进入制品key。 |
| mm-tensor-ipc | direct_rpc | --mm-tensor-ipc | 是 | 条件派生 processor_options.mm_processor_kwargs.device；仅EC encode-only + auto device时可能改变制品；其余IPC变动不重建。 |
| structured-outputs-config.backend | auto → 已需要grammar时本方案固定xgrammar | --structured-outputs-config JSON / --structured-outputs-config.backend | 是；仍执行后端/插件限制 | effective_config.grammar.backend、capabilities.structured_outputs；本方案只支持auto/xgrammar。 |
| structured-outputs-config.disable_any_whitespace | False | --structured-outputs-config JSON / --structured-outputs-config.disable_any_whitespace | 是；仍执行后端/插件限制 | effective_config.grammar.disable_any_whitespace + preparation_inputs.grammar.disable_any_whitespace；仅grammar；显式true也触发能力选择。 |
| structured-outputs-config.enable_in_reasoning | False | --structured-outputs-config JSON / --structured-outputs-config.enable_in_reasoning | 是；仍执行后端/插件限制 | effective_config.capabilities.structured_outputs（开关触发能力）；运行时约束区间；仅能力有无影响制品；同能力下切换不额外重造grammar。 |
| structured-outputs-config.disable_additional_properties | False | --structured-outputs-config JSON / --structured-outputs-config.disable_additional_properties | 是；仍执行后端/插件限制 | effective_config.capabilities.structured_outputs；Guidance专属合法组合；XGrammar本方案拒绝true。 |
| structured-outputs-config.reasoning_parser |  | --structured-outputs-config JSON / --structured-outputs-config.reasoning_parser | 是；仍执行后端/插件限制 | effective_config.reasoning.parser_entry.structured / reasoning.parser；仅structured入口不自动创建budget对象。 |
| structured-outputs-config.reasoning_parser_plugin |  | --structured-outputs-config JSON / --structured-outputs-config.reasoning_parser_plugin | 是；仍执行后端/插件限制 | effective_config.不支持的外部原生插件；非空拒绝，不支持不能靠白名单放开。 |
| reasoning-config.reasoning_parser |  | --reasoning-config JSON / --reasoning-config.reasoning_parser | 是 | reasoning.parser_entry.budget / reasoning.parser；ReasoningConfig根默认None；显式{}与未配置可能影响budget_config_present；控制明文仅可信侧导出ID/摘要。 |
| reasoning-config.reasoning_start_str |  | --reasoning-config JSON / --reasoning-config.reasoning_start_str | 是 | reasoning.custom_control_sha256.reasoning_start_str / reasoning-ids.start_ids；ReasoningConfig根默认None；显式{}与未配置可能影响budget_config_present；控制明文仅可信侧导出ID/摘要。 |
| reasoning-config.reasoning_end_str |  | --reasoning-config JSON / --reasoning-config.reasoning_end_str | 是 | reasoning.custom_control_sha256.reasoning_end_str / reasoning-ids.end_ids/natural_end_ids；ReasoningConfig根默认None；显式{}与未配置可能影响budget_config_present；控制明文仅可信侧导出ID/摘要。 |

覆盖机制：CLI > 原生 --config 指定的 YAML > 原生默认值；只比较最终制品依赖。

## 新CLI明确限制

| 来源文件或位置 | 字段与默认 | vLLM启动覆盖参数 | 可信CLI支持 | 影响制品与条件 |
|---|---|---|---|---|
| 原生服务 YAML：用户 --service-config 指定；可信入口默认 ./vllm.yaml；云 vLLM 仅显式 --config 路径，无固定默认 YAML | model-impl；默认 auto | --model-impl | 否；YAML非默认也拒绝 | 潜在processor/renderer实现选择；当前新CLI缺少任意实现选择的完整身份闭包；不改已有Python API/云服务行为。 |
| 原生服务 YAML：用户 --service-config 指定；可信入口默认 ./vllm.yaml；云 vLLM 仅显式 --config 路径，无固定默认 YAML | model-class-overrides；默认 {} | --model-class-overrides | 否；YAML非默认也拒绝 | 潜在processor/renderer实现选择；当前新CLI缺少任意实现选择的完整身份闭包；不改已有Python API/云服务行为。 |
| 原生服务 YAML：用户 --service-config 指定；可信入口默认 ./vllm.yaml；云 vLLM 仅显式 --config 路径，无固定默认 YAML | trust-remote-code；默认 False | --trust-remote-code | 否；YAML非默认也拒绝 | 潜在processor/renderer实现选择；当前新CLI缺少任意实现选择的完整身份闭包；不改已有Python API/云服务行为。 |
| 原生服务 YAML：用户 --service-config 指定；可信入口默认 ./vllm.yaml；云 vLLM 仅显式 --config 路径，无固定默认 YAML | runner；默认 auto | --runner | 否；YAML非默认也拒绝 | 潜在processor/renderer实现选择；当前新CLI缺少任意实现选择的完整身份闭包；不改已有Python API/云服务行为。 |
| 原生服务 YAML：用户 --service-config 指定；可信入口默认 ./vllm.yaml；云 vLLM 仅显式 --config 路径，无固定默认 YAML | convert；默认 auto | --convert | 否；YAML非默认也拒绝 | 潜在processor/renderer实现选择；当前新CLI缺少任意实现选择的完整身份闭包；不改已有Python API/云服务行为。 |
| 进程环境或--env-file | VLLM_USE_RUST_FRONTEND；默认 0 | 不可直接覆盖 | 只允许关闭状态；启用拒绝 | 潜在MM normalize变化及另一启动入口；本轮仅Python vLLM服务链。 |

覆盖机制：CLI > 原生 --config 指定的 YAML > 原生默认值；只比较最终制品依赖；不是 vLLM CLI 配置项；不要手改导出清单以规避校验。

## 环境文件

来源：--env-file 指定dotenv；可信入口默认 ./.env（默认不存在忽略，显式不存在拒绝）。

| 字段 | 默认值或推导 | vLLM启动覆盖参数 | 可信CLI支持 | 影响制品与条件 |
|---|---|---|---|---|
| VLLM_XGRAMMAR_CACHE_MB | 512 | 不可直接覆盖 | 是；仅文件读取，无任意--env覆盖 | grammar.compiler_options.cache_limit_bytes / preparation_inputs.grammar.compiler_options.cache_limit_bytes；grammar；MB×1024²。 |
| XGRAMMAR_MAX_RECURSION_DEPTH | 10000 | 不可直接覆盖 | 是；仅文件读取，无任意--env覆盖 | grammar.max_recursion_depth；grammar；原生API set优先env，须native import之前加载。 |
| VLLM_USE_MODELSCOPE | False | 不可直接覆盖 | 是；仅文件读取，无任意--env覆盖 | 资产来源选择，最终内容绑定；全部；本入口只支持原有已验证实现范围。 |
| VLLM_USE_FASTOKENS | 0 | 不可直接覆盖 | 是；仅文件读取，无任意--env覆盖 | 原tokenizer实现选择；reasoning/MM；需要原生依赖，不能推导所有tokenizer实现均等价。 |
| VLLM_ALLOW_LONG_MAX_MODEL_LEN | 0 | 不可直接覆盖 | 是；仅文件读取，无任意--env覆盖 | 原生长度合法性，MM记录有效max_model_len；普通文本不因此生成新tokenizer。 |
| VLLM_MODEL_REDIRECT_PATH | 无 / None | 不可直接覆盖 | 是；仅文件读取，无任意--env覆盖 | 原模型/config资产定位；只按最后内容绑定，不hash路径本身。 |

覆盖机制：native默认 < 进程环境 < 指定env文件；不做shell执行/变量展开；未知键只报告名称并忽略。

## 继承的文法部署配置

来源：<demo>/service/scheme31-config.json（既有T03/T05动态配置）。

这些字段与既有SQLite store的binding配套，不可只手改JSON。容量/debug/policy等可通过既有 `scripts/prepare_scheme31_demo.py` 构建参数重建；下表给出对应参数。compiler三项被统一启动的8线程、缓存开启和当前 `VLLM_XGRAMMAR_CACHE_MB` 覆盖；空白策略由当前vLLM配置覆盖。

| 字段 | 默认值或推导 | vLLM启动覆盖参数 | 可信CLI支持 | 影响制品与条件 |
|---|---|---|---|---|
| format | 来源dynamic-v1/v2；统一导出强制scheme31-dynamic-v2 | 不可直接覆盖 | 否；读取既有demo绑定 | grammar/config.json.format；仅grammar；由生产代码决定，非手工修改开关。 |
| profile_id | 既有随机profile_id | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.profile_id；仅grammar；必须与混淆tokenizer一致。 |
| artifact_digest | 既有mixed_tokenizer.json摘要 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.artifact_digest；仅grammar；内容绑定，不可手填假摘要。 |
| model_vocab_size | 既有artifact.model_vocab_size | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.model_vocab_size；仅grammar；词表宽度必须一致。 |
| tokenizer_info_digest | 既有混淆TI摘要 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.tokenizer_info_digest；仅grammar；来自受控TokenizerInfo导出。 |
| reference_tokenizer_info_digest | 既有原TI摘要 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.reference_tokenizer_info_digest；仅grammar；摘要可迁移，原TI不随新启动器上传。 |
| native_stop_token_ids | 既有原生EOS/stop控制ID集合 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.native_stop_token_ids；仅grammar；请求stop不会改此部署基础ID集合。 |
| policy | 当前jf_casefold_cjk134策略；T05profile保留尖括号子群 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.policy；仅grammar；改策略要重新生成映射/混淆tokenizer，不能只改名称。scripts/prepare_scheme31_demo.py --policy；重建匹配配置及store，非vLLM启动参数，也非本次startup CLI覆盖 |
| xgrammar_version | 固定0.2.8 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.xgrammar_version；仅grammar；原生版本必须兼容固定实现。 |
| validation_cache_capacity | 128 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.validation_cache_capacity；仅grammar；继承既有配置的实际值。scripts/prepare_scheme31_demo.py --validation-cache-capacity；重建匹配配置及store，非vLLM启动参数，也非本次startup CLI覆盖 |
| verification_options.debug_full_validation | False | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.verification_options.debug_full_validation；仅grammar；继承，默认不开启B/C调试。scripts/prepare_scheme31_demo.py --debug-full-validation；重建匹配配置及store，非vLLM启动参数，也非本次startup CLI覆盖 |
| verification_options.verified_cache_capacity | 128 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.verification_options.verified_cache_capacity；仅grammar；继承，历史名称表示运行端准入产物缓存容量。scripts/prepare_scheme31_demo.py --verified-cache-capacity；重建匹配配置及store，非vLLM启动参数，也非本次startup CLI覆盖 |
| admission_store_capacity | 1024 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.admission_store_capacity；仅grammar；继承store.capacity，初始空store不能覆盖在线状态。scripts/prepare_scheme31_demo.py --admission-store-capacity；重建匹配配置及store，非vLLM启动参数，也非本次startup CLI覆盖 |
| compiler_options.max_threads | 8 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.compiler_options.max_threads；仅grammar；来源值被统一启动器固定8覆盖，与原生backend一致。 |
| compiler_options.cache_enabled | True | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.compiler_options.cache_enabled；仅grammar；来源值被统一启动器固定true覆盖。 |
| compiler_options.cache_limit_bytes | 536870912 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.compiler_options.cache_limit_bytes；仅grammar；来源值被VLLM_XGRAMMAR_CACHE_MB实际值覆盖。 |
| disable_any_whitespace | False | --structured-outputs-config.disable_any_whitespace | 仅whitespace可通过本次原生CLI覆盖；其余否 | preparation_inputs.grammar.disable_any_whitespace；仅grammar；来源值被原生StructuredOutputsConfig实际值覆盖。 |
| admission_store | 本机绝对SQLite路径 | 不可直接覆盖 | 否；读取既有demo绑定 | 不进入preparation_inputs；新制品导出相对引用；仅grammar；来源路径不参与身份；在线schema rows不参与不可变摘要。 |

覆盖机制：上述三项compiler_options与whitespace由统一准备时重新计算；其他binding实际值继承，不能通过vLLM CLI随意覆盖。

## 不可CLI直改的内容或派生值

| 来源文件或位置 | 字段与默认 | vLLM启动覆盖参数 | 可信CLI支持 | 影响制品与条件 |
|---|---|---|---|---|
| <source-tokenizer>/tokenizer.json 和 tokenizer_config.json（按artifact中tokenizer前缀文件清单校验） | 原文件字节与文件SHA；默认 与T01 artifact.payload.source.files_sha256严格相同 | 不可直接覆盖 | 否 | 基础tokenizer绑定、reasoning控制导出；改文件后必须重做对应T01制品，启动器不能从旧混淆表推断新ID。 |
| <demo>/service/tokenizer/mixed_tokenizer.json | payload.{profile_id,model_vocab_size,permutation_commitment}, sha256；默认 T01/T05已导出内容 | 不可直接覆盖 | 否 | manifest.binding四字段；不可手改，tokenizer共享存储按内容摘要。 |
| <demo>/tokenizer-build/trusted/byte_permutation.json | profile_id / artifact_sha256 / table_base64；默认 既有随机双射，与artifact绑定 | 不可直接覆盖 | 否 | 可信输出视图；不发给云侧；只在生成新制品时加载；复用先验完整性校验。 |
| 模型来源/config.json或--hf-config-path | HF配置内容（排除_name_or_path）；默认 原生解析+hf_overrides后的实际内容 | --hf-overrides 可覆盖HF字段；--hf-config-path 选择文件；没有摘要直接覆盖参数 | 否 | catalog模型目录；MM model_config_sha256；词表宽度始终校验，普通文本不比较整个HF配置。 |
| 模型来源/preprocessor_config.json、processor_config.json等 | processor资源内容；默认 随固定模型revision的原生资产 | --revision 选择资源版本；--mm-processor-kwargs 覆盖processor参数；不能直接传资源内容 | 否 | MM dummy/预算内容；既有边界：当前catalog命中前没有单独散列全部processor资源；固定revision/内容是部署约定，不能声称任意原地修改也自动失效。 |
| 安装环境包metadata | tokenizers / transformers / vllm版本；默认 实际安装；vLLM只取不含+build后缀的公开版本 | 不可直接覆盖 | 否 | effective_config.software.dependencies；基础组件全部；具体版本来自环境非vLLM flag。 |
| 安装环境包metadata | xgrammar / msgspec版本；默认 实际安装；xgrammar固定0.2.8 | 不可直接覆盖 | 否 | effective_config.software.dependencies；仅grammar；MM也依赖msgspec。 |
| 安装环境包metadata | regex版本；默认 实际安装 | 不可直接覆盖 | 否 | effective_config.software.dependencies；仅reasoning。 |
| 安装环境包metadata | torch / numpy / msgspec / Pillow版本；默认 实际安装 | 不可直接覆盖 | 否 | effective_config.software.dependencies；仅MM。 |
| 相关Python解释源码 | mixed_tokenizer / vllm / xgrammar选择文件树摘要、文件数、字节数；默认 仅选中组件的实际源码 | 不可直接覆盖 | 否 | effective_config.software.python_sources；不扫描全服务；scheduler/launcher等无关文件不参与。 |
| XGrammar原生API | get_serialization_version()；默认 固定安装库实际ABI版本 | 不可直接覆盖 | 否 | grammar.serialization_version；仅grammar；无vLLM flag。 |
| 原生ModelConfig | get_vocab_size()；默认 实际模型HF词表宽度 | 不可直接覆盖 | 否 | effective_config.vocab_size；manifest.binding.model_vocab_size；所有混淆制品。 |
| 原生ReasoningConfig初始化 | present/enabled/start_ids/end_ids/natural_end_ids；默认 按parser和控制字符串由原tokenizer解析 | 不可直接覆盖 | 否 | reasoning-ids.json与reasoning预算状态；仅reasoning；ID不是允许直接手填的CLI字段。 |
| 原生能力解析 | structured_outputs/native_text/reasoning/multimodal/control_queries；默认 native_text=true；其余由相关参数+模型类型推导 | 不可直接覆盖 | 否 | manifest.capabilities及资产存在性；不是用户应修改的独立制品开关。 |

覆盖机制：不是 vLLM CLI 配置项；不要手改导出清单以规避校验。

## 可信程序自身参数

来源：`python -m mixed_tokenizer.scheme31_prepare_startup`。

| 字段 | 默认值或推导 | vLLM启动覆盖参数 | 可信CLI支持 | 影响制品与条件 |
|---|---|---|---|---|
| --service-config | ./vllm.yaml | 不可直接覆盖 | 构建参数，不属于vLLM参数真子集 | 完整原生服务YAML；原生vLLM自身没有该默认文件名；路径只定位输入输出，不直接进入云侧制品身份。 |
| --env-file | ./.env | 不可直接覆盖 | 构建参数，不属于vLLM参数真子集 | 受限KEY=VALUE环境输入；路径只定位输入输出，不直接进入云侧制品身份。 |
| --demo | 必填 | 不可直接覆盖 | 构建参数，不属于vLLM参数真子集 | 既有T01/T05混淆制品和可信映射根目录；路径只定位输入输出，不直接进入云侧制品身份。 |
| --source-tokenizer | 必填 | 不可直接覆盖 | 构建参数，不属于vLLM参数真子集 | 与既有artifact绑定的原tokenizer目录；路径只定位输入输出，不直接进入云侧制品身份。 |
| --output | 必填 | 不可直接覆盖 | 构建参数，不属于vLLM参数真子集 | 按模型组织的catalog根目录；路径只定位输入输出，不直接进入云侧制品身份。 |

覆盖机制：默认service/env文件不存在忽略；显式指定路径不存在报错；后三项必填。

## 不支持/不适用输入

来源：原生服务 YAML：用户 --service-config 指定；可信入口默认 ./vllm.yaml；云 vLLM 仅显式 --config 路径，无固定默认 YAML。

| 字段 | 默认值或推导 | vLLM启动覆盖参数 | 可信CLI支持 | 影响制品与条件 |
|---|---|---|---|---|
| reasoning-parser-plugin |  | --reasoning-parser-plugin | 否；YAML启用亦需拒绝（skip-tokenizer-init由本轮新CLI补齐早期拒绝） | 插件解释/跳过tokenizer与当前入口冲突；保留原有拒绝边界，不把拒绝等同于可复用。 |
| tool-parser-plugin |  | --tool-parser-plugin | 否；YAML启用亦需拒绝（skip-tokenizer-init由本轮新CLI补齐早期拒绝） | 插件解释/跳过tokenizer与当前入口冲突；保留原有拒绝边界，不把拒绝等同于可复用。 |
| skip-tokenizer-init | False | --skip-tokenizer-init | 否；YAML启用亦需拒绝（skip-tokenizer-init由本轮新CLI补齐早期拒绝） | 插件解释/跳过tokenizer与当前入口冲突；保留原有拒绝边界，不把拒绝等同于可复用。 |

覆盖机制：CLI > 原生 --config 指定的 YAML > 原生默认值；只比较最终制品依赖。

## 完整YAML可保留但禁止CLI生成覆盖

来源：原生服务 YAML：用户 --service-config 指定；可信入口默认 ./vllm.yaml；云 vLLM 仅显式 --config 路径，无固定默认 YAML。

| 字段 | 默认值或推导 | vLLM启动覆盖参数 | 可信CLI支持 | 影响制品与条件 |
|---|---|---|---|---|
| port / host / TLS / API-key | 由原生固定版本默认/服务YAML决定 | --port / --host / --ssl-* / --api-key | 否；完整YAML仍交原生解析 | 不直接进入制品投影；部署/访问条件。 |
| max-num-seqs / max-num-batched-tokens / chunked-prefill | 由原生固定版本默认/服务YAML决定 | --max-num-seqs / --max-num-batched-tokens / --enable-chunked-prefill | 否；完整YAML仍交原生解析 | 不直接进入制品投影；调度资源；保留原生资源合法性。 |
| tensor/ pipeline/data parallel / gpu-memory-utilization | 由原生固定版本默认/服务YAML决定 | --tensor-parallel-size / --pipeline-parallel-size / --data-parallel-size / --gpu-memory-utilization | 否；完整YAML仍交原生解析 | 不直接进入制品投影；运行放置；max-model-len=auto的派生例外由最终有效长度捕获。 |
| mm-processor-cache-gb/type / mm-shm-cache-max-object-size-mb | 由原生固定版本默认/服务YAML决定 | --mm-processor-cache-gb / --mm-processor-cache-type / --mm-shm-cache-max-object-size-mb | 否；完整YAML仍交原生解析 | 不直接进入制品投影；MM缓存资源。 |
| speculative-config / spec-* | 由原生固定版本默认/服务YAML决定 | --speculative-config / --spec-method / --spec-model / --spec-tokens | 否；完整YAML仍交原生解析 | 不直接进入制品投影；MTP运行；不影响当前制品字节表。 |
| generation-config / override-generation-config / seed | 由原生固定版本默认/服务YAML决定 | --generation-config / --override-generation-config / --seed | 否；完整YAML仍交原生解析 | 不直接进入制品投影；生成运行；若替换既有基础控制ID需重建T01绑定。 |
| chat-template / chat-template-content-format / exclude-tools-when-tool-choice-none | 由原生固定版本默认/服务YAML决定 | --chat-template / --chat-template-content-format / --exclude-tools-when-tool-choice-none | 否；完整YAML仍交原生解析 | 不直接进入制品投影；可信请求模板与返回形式；default-chat-template-kwargs单独作为reasoner条件依赖。 |

覆盖机制：vLLM服务CLI可以覆盖；可信生成CLI拒绝这些flags。完整YAML用于原生交叉默认解析，但不会全量hash。
