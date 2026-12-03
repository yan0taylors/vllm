# 方案3.1 T05d 配置输入明细与重制诊断

可信在线π定位和Session装配边界已由后续 [T05e设计](T05E_TRUSTED_ONLINE_DESIGN.md)补齐；完整部署命令见 [操作指南](DEPLOYMENT_GUIDE.md)。本文件保留本阶段配置生成与云侧启动说明。

本轮让启动失败可以直接定位并修复：云侧在已经加载制品、发现制品依赖配置不匹配时，报告具体制品路径、配置叶字段、生产值、当前值及对应输入来源，终止启动并给出可信侧重制命令模板。可信独立程序增加服务配置文件和环境文件输入，并只允许覆盖影响制品的原生参数子集。完整配置仍由固定版本 vLLM 解析，制品身份继续采用 T05c 的最小依赖投影。

本轮基于 prototype `54948d95f695c72ba3fb0c432752afee42d79514` 和 vLLM `85ffa86063b958d2f831302c29c9b9b1cc37961b`；prototype 分支另有已发布的配对文档提交。本轮保留在两条方案3.1配对分支上，待用户检查，不 commit 或 push。vLLM 与 XGrammar 本轮无需新增改动。

## 1 具体配置来源

原 T05c 按“tokenizer、约束、reasoner、多模态”描述依赖，适合解释架构，但不足以操作部署。本轮将配置逐项展开为 `STARTUP_CONFIGURATION_REFERENCE.md` 与同名 JSON，按文件、字段、原生命令行覆盖、可信命令行支持、实际默认及影响制品列出。Word 修订报告包含这份完整清单，不要求读者再从代码字段猜测命令行参数。

必须区分三类输入。服务 YAML 是原生启动输入，具体文件由 `vllm serve --config /path/vllm.yaml` 选择；环境文件是新增可信程序读取的 dotenv 数据文件，原生 vLLM 本身并不自动加载它；`<demo>/service/scheme31-config.json` 是既有混淆 Demo 的约束部署配置，与对应 SQLite binding 配套，不能只手改 JSON 就沿用旧 store。

`./vllm.yaml` 和 `./.env` 仅是本次可信生成命令的默认路径，均相对执行命令时的工作目录。原生 vLLM 没有这两个默认文件。原 tokenizer、混淆 tokenizer、私有字节映射、模型资产以及软件版本/解释源码是内容输入，不应冒充可由 `vllm serve` 直接覆盖的配置开关。

## 2 可信生成命令

```sh
python -m mixed_tokenizer.scheme31_prepare_startup \
  --demo /trusted/scheme31-demo \
  --source-tokenizer /trusted/original-tokenizer \
  --output /trusted/artifact-catalog \
  --service-config /trusted/config/vllm.yaml \
  --env-file /trusted/config/vllm.env \
  --max-model-len 4096 \
  --structured-outputs-config.backend xgrammar
```

`--demo`、`--source-tokenizer`、`--output` 必填。后两份配置文件可以省略；默认文件不存在时不加载，使用原生默认和现有进程环境。显式指定的文件不存在或不是普通文件时拒绝，避免部署方以为文件已生效。

服务参数优先级为原生默认值、服务 YAML、显式 CLI 覆盖；若同时指定位置模型参数和 `--model`，按原生规则由位置模型参数生效。CLI 复制固定版本原生 parser action，保留布尔正反开关、JSON及 dotted 参数语义。`--help` 输出当前允许的具体参数与原生默认值。构建用的五个路径参数不属于 vLLM 参数，它们与“原生覆盖参数真子集”分开定义。

完整 YAML 交给原生解析器，不能先丢弃并发、资源或分布式参数再声称解析结果相同。例如 EC/KV consumer 角色可能使 `enable_mm_embeds` 和 `allow_missing_mm_embeddings` 变化；EC producer、tensor IPC 与平台组合可能改变实际 processor device。只有解析后的相关语义值进入制品身份，完整服务配置和文件路径都不加入身份。

显式 CLI 覆盖仅允许 33 个原生 action（含模型位置参数）。`--port`、`--host`、并发、调度、普通内存容量、MTP策略等不作为生成命令覆盖参数；它们可留在完整服务 YAML 中供原生校验。原先 Python `prepare_startup`、`prepare_model_startup` API 仍接受完整原生 argv；旧命令中这些无关覆盖项应移入 YAML。

环境优先级为原生环境默认、进程已有环境、环境文件内受支持的键。支持的键为 `VLLM_XGRAMMAR_CACHE_MB`、`XGRAMMAR_MAX_RECURSION_DEPTH`、`VLLM_USE_MODELSCOPE`、`VLLM_USE_FASTOKENS`、`VLLM_ALLOW_LONG_MAX_MODEL_LEN`、`VLLM_MODEL_REDIRECT_PATH`。具体默认值和作用见配置明细表。程序在导入原生配置模块前加载文件；dotenv 不执行 shell、变量展开或命令替换。其他键忽略并仅报告键名，不回显值；文件中的路径不自动相对环境文件目录重定位。

## 3 云侧错配诊断

启动校验仍只构造一次既有 `effective_config_snapshot`。相等时沿原路径继续；不相等时才导入诊断模块，递归展开不同的叶字段，并把字段映射到实际引用的制品和对应配置输入。不会扫描全部服务参数，不增加逐请求校验。能力缺失、reasoning 控制配置/ID 不一致和不支持的已配置后端也给出相同格式的配置诊断。

以下为本轮真实原生配置构造测试的精简示例。可信端使用 `VLLM_XGRAMMAR_CACHE_MB=96`，云侧改为 `192`，旧制品启动被拒绝：

```text
SCHEME31_STARTUP_CONFIGURATION_MISMATCH
制品 admission_config = .../grammar/configs/<digest>.json
配置 effective_config.grammar.compiler_options.cache_limit_bytes
来源 VLLM_XGRAMMAR_CACHE_MB
生产值 100663296
当前启动值 201326592
处理 回到边侧可信域重制并替换完整模型制品目录
```

```sh
python -m mixed_tokenizer.scheme31_prepare_startup \
  --demo '<TRUSTED_DEMO>' \
  --source-tokenizer '<SOURCE_TOKENIZER>' \
  --output '<MODEL_ARTIFACT_ROOT>' \
  --service-config '<CURRENT_VLLM_CONFIG.yaml>' \
  --env-file '<CURRENT_ENV_FILE>'
```

模板明确要求替换全部路径，并将云侧原生配置的最终 CLI 覆盖合入可信侧 YAML，将相关环境值同步到 env 文件。这里使用路径占位符，是因为云侧清单不保存可信机器的原 tokenizer 和私有映射位置；不能把云侧路径伪装成可信侧可直接运行的路径。能可靠反推的 MM dtype、max_model_len 差异会自动附上当前值对应的 CLI 参数。命令参数使用 shell 引用，特殊字符不会成为额外命令。

控制字符串保持摘要形式；parser kwargs 内未知文本及其嵌套列表/对象不会原样回显。模型 HF 内容或软件源码目前只保存摘要，诊断会指出具体摘要字段及其配置/版本来源，不会编造摘要背后的某一个 HF 子字段。校验和损坏、路径越界、制品自身绑定损坏继续按独立错误处理，不误报为服务配置变化。

## 4 为什么需要这些修改

| 修改模块 | 功能与修改目的 | 不修改时的问题与一致性说明 |
|---|---|---|
| `scheme31_startup_diagnostics.py` | 失败时展开叶差异、定位资产、生成重制模板 | 原来只报 grammar，无法知道是缓存大小还是空白策略；新逻辑只解释既有拒绝，不把不一致配置放行 |
| `scheme31_startup.py` | 将现有配置/能力/控制拒绝接入诊断 | 例如旧缓存96 MiB对云侧192 MiB，仍在启动边界拒绝；成功路径不导入失败诊断 |
| `scheme31_startup_cli.py` | 默认文件路径、dotenv加载、原生覆盖子集与输入来源摘要 | 旧程序要求手工拼完整argv，可能漏掉env的实际缓存值；新入口先装载指定环境，再由原生parser/EngineArgs解析 |
| `scheme31_prepare_startup.main` | CLI委托新模块，保留原Python准备API | 避免两套制品生成实现；新CLI与旧API最终调用同一个catalog、依赖投影和生成函数 |
| `validate_scheme31_startup_cli.py` | 独立进程的真实准备/云配置/重制闭环 | 防止同进程环境缓存掩盖配置差异；验证参数合并、复用和拒绝结果，而不是只测字符串格式 |

新的等价关系是输入解析一致：相同 YAML、同一有效 CLI 覆盖、相关环境值、模型/词表资产和软件解释版本，仍由原生解析得到同一制品依赖投影。生成与云侧校验没有新增 schema 改写、Grammar 编译或 token mask 算法，既有约束一致性论证的适用范围不变。

## 5 新入口限制及继承边界

新 CLI 仅支持固定 Python 启动链。非默认 `model-impl`、`model-class-overrides`、`trust-remote-code`、`runner`、`convert`，以及自定义 parser 插件、Rust frontend、`skip-tokenizer-init=true` 均明确拒绝，不通过新的配置文件入口绕过已有部署边界。原因是当前制品身份尚未完整覆盖这些自定义实现选择，不能静默接受后复用旧 processor 制品；这不是宣称它们在原理上不能适配。旧 Python API 与云侧原生非混淆服务没有增加这些限制。

配置一致并非可以任意替换底层资产。改变原词表、字节映射、模型processor资源或解释软件仍须按相应内容绑定重建；同一路径原地改变模型processor资源的完整自动发现仍是既有 catalog 边界。本轮不新增远程自动传输，不新增正式27B、910B3、真实MTP、多模型processor或所有 tokenizer 实现的验证结论，也不重做300 ms部署性能门槛验收。
