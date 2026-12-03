# 方案3.1 启动配置输入逐项对照

本表针对固定 vLLM 0.32.0 与方案3.1 T05f。逐项列出实际配置来源、字段、默认值、vLLM覆盖参数和可信生成入口支持度。33个可信生成CLI原生覆盖action包含一个模型位置参数；98行还展开JSON子字段、环境、继承配置、内容输入及运行时排除项，不能把表格行数误读为可覆盖命令行参数。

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

这些字段沿用已有文法配置结构；新服务不创建或读取 SQLite 验收库。调试开关已经从制品配置中移出，切换调试无需重制。compiler 三项被统一启动的 8 线程、缓存开启和当前 `VLLM_XGRAMMAR_CACHE_MB` 覆盖；空白策略由当前 vLLM 配置覆盖。

| 字段 | 默认值或推导 | vLLM启动覆盖参数 | 可信CLI支持 | 影响制品与条件 |
|---|---|---|---|---|
| format | 来源dynamic-v1/v2/v3；统一导出强制scheme31-dynamic-v3 | 不可直接覆盖 | 否；读取既有demo绑定 | grammar/config.json.format；仅grammar；由生产代码决定，非手工修改开关。 |
| profile_id | 既有随机profile_id | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.profile_id；仅grammar；必须与混淆tokenizer一致。 |
| artifact_digest | 既有mixed_tokenizer.json摘要 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.artifact_digest；仅grammar；内容绑定，不可手填假摘要。 |
| model_vocab_size | 既有artifact.model_vocab_size | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.model_vocab_size；仅grammar；词表宽度必须一致。 |
| tokenizer_info_digest | null | 不可直接覆盖 | 否 | 兼容字段固定为null；不生产全量TI快照基线，运行时调试开关不改变该值。 |
| reference_tokenizer_info_digest | null | 不可直接覆盖 | 否 | 兼容字段固定为null；原TI和可信侧A/B诊断不随云侧制品传输。 |
| native_stop_token_ids | 既有原生EOS/stop控制ID集合 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.native_stop_token_ids；仅grammar；请求stop不会改此部署基础ID集合。 |
| policy | 当前jf_casefold_cjk134策略；T05profile保留尖括号子群 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.policy；仅grammar；改策略要重新生成映射/混淆tokenizer，不能只改名称。scripts/prepare_scheme31_demo.py --policy；重建匹配配置，无需 store，非vLLM启动参数，也非本次startup CLI覆盖 |
| xgrammar_version | 固定0.2.8 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.xgrammar_version；仅grammar；原生版本必须兼容固定实现。 |
| validation_cache_capacity | 128 | 不可直接覆盖 | 否；读取既有demo绑定 | 历史诊断容量兼容字段；仍作为既有配置内容导出，默认服务不执行 A/B 验收。不是云侧启动时要求匹配的调试开关。 |
| admission_store_capacity | 1024 | 不可直接覆盖 | 否；读取既有demo绑定 | 历史容量兼容字段；仍作为既有配置内容导出，新服务无数据库文件、无在线状态交接。不是云侧服务参数。 |
| compiler_options.max_threads | 8 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.compiler_options.max_threads；仅grammar；来源值被统一启动器固定8覆盖，与原生backend一致。 |
| compiler_options.cache_enabled | True | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.compiler_options.cache_enabled；仅grammar；来源值被统一启动器固定true覆盖。 |
| compiler_options.cache_limit_bytes | 536870912 | 不可直接覆盖 | 否；读取既有demo绑定 | preparation_inputs.grammar.compiler_options.cache_limit_bytes；仅grammar；来源值被VLLM_XGRAMMAR_CACHE_MB实际值覆盖。 |
| disable_any_whitespace | False | --structured-outputs-config.disable_any_whitespace | 仅whitespace可通过本次原生CLI覆盖；其余否 | preparation_inputs.grammar.disable_any_whitespace；仅grammar；来源值被原生StructuredOutputsConfig实际值覆盖。 |
| admission_store | 兼容定位字段 | 不可直接覆盖 | 否 | 不进入制品身份；服务模式不创建或读取SQLite，可信侧本地A/B调试不写云侧制品。 |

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

## 运行时调试参数

调试开关不改变制品内容或唯一性，不进入配置复用key，也不参加可信生成与云侧服务的制品配置一致性校验。可信侧A/B验证仅本地执行，不要求云侧装载验收证书。

| 配置来源 | 字段 | 默认 | vLLM CLI | 可信生成CLI | 行为 |
|---|---|---|---|---|---|
| 云侧--config指定YAML；可信侧完整YAML可包含此项 | tokenizer-obfuscation-debug-ti-validation | false | --tokenizer-obfuscation-debug-ti-validation；--no-tokenizer-obfuscation-debug-ti-validation | 不允许直接覆盖；读取YAML时忽略其对制品的影响 | 仅已使能混淆时执行完整TI诊断；单独开启不强制混淆，不加载混淆模块。复用同一制品可直接切换，无需重制。 |
