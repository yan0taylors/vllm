# 方案3.1 受限字节置换与 vLLM 集中式 Demo

> 本工具已并入 vLLM 仓，位置为 `tools/lwd_tokenizer_obfuscation/`。下文的
> `DEMO_ROOT` 均指该工具目录；历史配对记录里的独立 demo 仓链接保留用于追溯，
> 不再作为运行入口。

最新泛化缺口修复：[设计与结果](docs/scheme31/GENERALITY_FIXES_REPORT.md)、[部署说明](docs/scheme31/GENERALITY_FIXES_DEPLOYMENT.md)。DeepSeek-V4.1-Flash 支持官方缺省生成配置，旧聊天入口兼容 BatchEncoding；精确发布版本见 [配对记录](docs/scheme31/PAIRINGS.json)。下列五模型阶段的待审文字属于历史快照，已纳入此次累计修复验证。

五模型阶段历史资料：[设计与一致性论证](docs/scheme31/FIVE_MODEL_DESIGN.md)、[原生算子边界](docs/scheme31/FIVE_MODEL_NATIVE_OPERATORS.md)、[验证报告](docs/scheme31/FIVE_MODEL_REPORT.md)、[Word评审报告](docs/scheme31/混淆字节约束解码_方案3.1_五模型算子适配与验证报告.docx)、[完整词表操作指南](docs/scheme31/FIVE_MODEL_DEPLOYMENT.md)、[结果](docs/scheme31/FIVE_MODEL_RESULTS.json)。保持132字节；四个HF模型双后端、Kimi仅原生XGrammar，不新增原生不支持的能力。本轮没有修改vLLM与后端核心。当前发布状态以 PAIRINGS.json 为准，历史报告保留原审阅结论。

2026年11月20日已确认并发布模型普适性与DeepSeek增量：prototype `25492aa47826febd4d9e8f659cb0812b7e8ea4ea`，vLLM `ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1`。精确配对见[PAIRINGS](docs/scheme31/PAIRINGS.json)。下方“待检查/未提交/本地未推送”与原报告为历史审阅快照，以此发布记录为准。

2026年11月20日新增模型普适性工作树，待检查、未commit：[两后端通用设计](docs/scheme31/MODEL_BACKEND_GENERALITY.md)、[DeepSeek完整词表验证](docs/scheme31/DEEPSEEK_FLASH_REPORT.md)、[复现部署指南](docs/scheme31/DEEPSEEK_FLASH_DEPLOYMENT.md)、[结果与边界](docs/scheme31/DEEPSEEK_FLASH_RESULTS.json)。沿用132字节子集，两个后端核心及vLLM本轮无新增修改；已提交配对仍如下。

当前本地版本：**Guidance 132字节配对已commit，未推送远端**。功能commit为 prototype `9eb7aa61f53e`、vLLM `ec26b7bb691f`；见[打结记录](docs/scheme31/GUIDANCE132_LOCAL_CHECKPOINT.md)与[精确配对](docs/scheme31/PAIRINGS.json)。下文分阶段文字及原报告保留审阅时口径；最近已发布版本仍为T05f。

最新正确性结果（已确认并保存为本地commit）：[报告](docs/scheme31/GUIDANCE_CORRECTNESS_REPORT.md)、[结果JSON](docs/scheme31/GUIDANCE_CORRECTNESS_RESULTS.json)。606项单元测试通过（2项既有依赖子用例跳过）、60项HTTP检查通过；270例覆盖中的位图差异由20降至0，另有27项原生拒绝及2项原生运行错误。format最大观测增量17.049ms，保留132字节子集；时延为本地组件数据。

本轮 Guidance 正确性增补见[最新设计或操作说明](docs/scheme31/GUIDANCE_CORRECTNESS_DESIGN.md)。当前采用保留 `<`、`>` 的132字节可动子集，新增独立分词规则制品及Unicode/format语义改写；保持两后端公共制品与原生单后端生命周期，不改后端核心；本轮已本地commit，未推送。下文旧实验结果保留其历史口径。

此前后端制品复用与首次auto选择（已纳入本地Guidance配对）：[实现与验证报告](docs/scheme31/BACKEND_LIFECYCLE_IMPLEMENTATION_REPORT.md)、[最终结果](docs/scheme31/BACKEND_LIFECYCLE_RESULTS.json)、[带命令行部署指南](docs/scheme31/BACKEND_LIFECYCLE_DEPLOYMENT.md)、[设计与测试规格](docs/scheme31/BACKEND_LIFECYCLE_DESIGN.md)。显式XGrammar、显式Guidance和auto共享公共制品；auto在可信原schema上首次选择，云侧绑定同一后端，后续复用原生单后端实例与缓存。最终583方法0失败/0错误、2个依赖子用例跳过，40项CPU HTTP通过；不修复下述Guidance语义反例，未重测性能。

本地新增 **Guidance 1.7.6实验适配，待检查、未提交**：[设计与验证报告](docs/scheme31/GUIDANCE_IMPLEMENTATION_REPORT.md)、[S1/S2论证](docs/scheme31/GUIDANCE_S1_S2_DESIGN.md)、[54类270例覆盖](docs/scheme31/GUIDANCE_COVERAGE.md)、[操作补充](docs/scheme31/GUIDANCE_DEPLOYMENT.md)。默认forcing仍有实际Token ID反例，不能视为原生Guidance的全面等价替代。[XGrammar打结节点](docs/scheme31/XGRAMMAR_CHECKPOINT.json)固定下述已发布配对；本轮没有改写PAIRINGS。

最近已发布版本为 **T05f**：[精确功能配对](docs/scheme31/PAIRINGS.json)、[设计](docs/scheme31/T05F_MINIMAL_VALIDATION_DESIGN.md)、[部署指南](docs/scheme31/DEPLOYMENT_GUIDE.md)、[项目记忆](docs/scheme31/PROJECT_MEMORY.md)。功能提交为 prototype `16915930346912368359caa8d15c471b0d37f23e` 与 vLLM `45f5d321c3c576599f0e2cade9168c40531d4a00`。默认关闭A/B及全量TI诊断，调试不影响制品身份；混淆输出和可信chat模板均在启动预建。本地组件时延已测低于300ms，正式部署待验。Word与原结果保留审阅时状态，当前发布状态以配对记录为准。

首次操作请直接跟随 **[完整部署操作指南](docs/scheme31/DEPLOYMENT_GUIDE.md)**：准备环境、生成随机π和混淆tokenizer、导出两种服务清单、启动vLLM、用可信客户端自动加载π并发送普通/约束请求。指南提供逐步命令、预期结果、重制步骤和人工迁移边界。

上一功能版本为 **T05e 统一可信在线加载与装配校验**，包含累计T05d更新。入口只需部署清单和可信索引根，无需手工配对映射文件；π和索引只留可信域。设计见 [T05E_TRUSTED_ONLINE_DESIGN.md](docs/scheme31/T05E_TRUSTED_ONLINE_DESIGN.md)，结果见 [T05E_RESULTS.json](docs/scheme31/T05E_RESULTS.json)。本轮已确认并提交，功能commit为 `f36061acf9a7dd06246c7f8d1cdfb6c32ec6f2c4`，配套vLLM为 `85ffa86063b958d2f831302c29c9b9b1cc37961b`；精确版本见 [PAIRINGS.json](docs/scheme31/PAIRINGS.json)。原报告及测试文件保留审阅时状态。

此前134字节基线集成 **134字节策略、扩展schema语义前端和多规则产物准入**，复用T01 tokenizer与T02推理基础。160个定向场景、151份不同请求已通过真实Registrar、SQLite准入库和vLLM XgrammarBackend路径验证，覆盖完整248320-ID位图的有限前缀对照；这不是任意schema或全部token前缀的完整证明。该阶段测试与性能口径见 [PRODUCT_ADMISSION_RESULTS.json](docs/scheme31/PRODUCT_ADMISSION_RESULTS.json)。

历史134基线策略为 `jf_casefold_cjk134`。原schema/TI编译A，改写schema/混淆TI编译B；新版产物对应证据明确 `runtime_proof=false`。旧policy保留旧单根FSM证书路径。EngineCore继续原生编译C，默认不比较B/C，debug可选诊断。本分支不实施原方案3的Grammar内部序列化改写；该历史阶段没有修改XGrammar核心；T05f增量另见顶部设计。先读 [方案3.1运行入口](docs/scheme31/README.md)、[增补设计](docs/scheme31/PRODUCT_ADMISSION_DESIGN.md)和[文档索引](docs/DOCUMENTS.md)。

| 检查点 | prototype | 配套版本与用途 |
|---|---|---|
| XGrammar打结T05f | `16915930346912368359caa8d15c471b0d37f23e` | vLLM `45f5d321c3c576599f0e2cade9168c40531d4a00`；当前已发布功能配对 |
| 历史T05e | `f36061acf9a7dd06246c7f8d1cdfb6c32ec6f2c4` | vLLM `85ffa86063b958d2f831302c29c9b9b1cc37961b`；累计T05d/T05e |
| 历史T05c | `54948d95f695c72ba3fb0c432752afee42d79514` | vLLM `85ffa86063b958d2f831302c29c9b9b1cc37961b` |
| 历史134集成 | 实际hash见配对清单 | 按同一条PAIRINGS记录检出；不要自行混配HEAD |
| 旧方案3.1 T03 | `5125edcd182fe340f12dea04a7d7d1d083e4d67b` | vLLM `a426579da9cefcded8e90794cbbd280bfdf95b47`；历史192项与入口AB验收策略 |
| T02 | `9b1aa25b6954b49e2985ed7b7963af797a7c25b1` | 历史无约束基础，tag `demo-t02-unconstrained` |
| T01 | `fc1e3b4e463709d2fc26c3a7e3ae93d46d891c41` | 历史tokenizer基础，tag `demo-t01-tokenizer` |

权威版本见 [PAIRINGS.json](docs/scheme31/PAIRINGS.json)，更新遵循 [PAIRING_POLICY.md](docs/scheme31/PAIRING_POLICY.md)。prototype远端为 `Catherine-Chu/vllm-mixed-tokenizer-demo`；vLLM为 `Catherine-Chu/vllm` 的 `demo/scheme3.1-structured-output`，上游基线v0.32.0为 `5df63a7203cdb9328d824a27b682e77c7b9928be`。先取得两个仓库，再按同一配对记录检出精确commit；本轮功能commit不在自身正文中预写自己的hash，提交后由单独配对文档记录。

```sh
git clone --branch demo/scheme3.1 git@github.com:Catherine-Chu/vllm-mixed-tokenizer-demo.git
cd vllm-mixed-tokenizer-demo
git clone --branch demo/scheme3.1-structured-output git@github.com:Catherine-Chu/vllm.git ../vllm-scheme31
# 按docs/scheme31/PAIRINGS.json同一记录分别git checkout精确commit。
```

134仍是混淆而非加密：固定字符、注解、部分词语及公开TokenID可读或可关联。XGrammar显式TokenID跨规则缓存的原生缺陷仍单列保留；A/B相同不保证原生后端绝对正确。910B、27B正式权重、thinking、多模态、MTP、异步调度及边云拆分尚未因此通过验证。历史T03的300ms门槛未通过不能充当新版本测量；本版本性能结论只取当前结果摘要。

仓库权限由所有者配置，不转发个人token或SSH私钥。历史 `demo-t02-handoff` 保留T01/T02交付；旧“待审”等表述仅代表当时状态。阶段状态见 [CHECKPOINTS](docs/CHECKPOINTS.md)。

## 1. 选择运行路径

- **本轮后端生命周期工作树，未commit**：先按[完整部署操作指南](docs/scheme31/DEPLOYMENT_GUIDE.md)第1至第3节复用基础资产，再按[后端制品复用与首次选择](docs/scheme31/BACKEND_LIFECYCLE_DEPLOYMENT.md)操作；[设计和测试规格](docs/scheme31/BACKEND_LIFECYCLE_DESIGN.md)说明单后端边界。
- **当前版本 T05f**：按 [完整部署操作指南](docs/scheme31/DEPLOYMENT_GUIDE.md)执行；不要混用下方历史T02参数。
- **方案3.1 T03**：先按配对清单检出两个仓库，再按 [方案3.1 README](docs/scheme31/README.md)准备受限 profile、配置在线验收、预热并运行约束请求。不能仅执行下方无约束服务命令就视为启用了 T03。
- **完整复现原 T02**：检出历史 `demo-t02-handoff`，按 [CPU 环境准备](docs/CPU_REPRODUCTION.md)安装固定 vLLM，再执行第 2–7 节。
- **910B 接入验证**：保留现场匹配 vLLM 0.32.0 的 Ascend 环境，执行第 2–4 节准备制品，按第 8 节启动。不要使用 CPU 启动器、CPU 依赖或 CPU 补丁。

第 2–8 节保留为 T01/T02 基础流程与待验证的 NPU 接入说明，不代替方案3.1的约束链路命令。以下命令从仓库根目录执行，使用 Bash/Zsh；`PY` 和其他变量均为绝对路径。新开终端时重新设置。参考环境为 Python 3.12.14；T01 核心要求 Python ≥ 3.10。

资产固定为 `Qwen/Qwen3.8-27B` revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`。**当前只支持该快照，不支持任意模型/revision**。五文件 SHA 见 [reference.py](src/mixed_tokenizer/reference.py)，不应删除校验或修改黄金值绕过不匹配。

## 2. 安装项目并准备原资产

完成 CPU 环境安装后：

```sh
# 从 vLLM 仓库根目录执行；工具目录为 tools/lwd_tokenizer_obfuscation
export OBF_TOOLS="$PWD/tools/lwd_tokenizer_obfuscation"
export PY="$PWD/.venv/bin/python"
uv pip install --python "$PY" --no-deps --no-build-isolation -e "$OBF_TOOLS"
cd "$OBF_TOOLS"
export DEMO_ROOT="$OBF_TOOLS"
"$PY" -c 'import mixed_tokenizer; from importlib.metadata import entry_points; print(mixed_tokenizer.__file__); print([e.name for e in entry_points(group="vllm.general_plugins")])'
mkdir -p artifacts
```

插件列表应包含 `mixed_bytes`。仅设置 `PYTHONPATH` 不能代替 entry point 安装。910B 上将 `PY` 设置为现场环境的 Python，用该环境的包管理器执行 `"$PY" -m pip install --no-deps -e "$OBF_TOOLS"`；**不要整体安装 `requirements-task02.txt`，以免替换 torch/torch_npu 配套依赖。**

资产准备选择下面一种。**推荐使用本仓库发布附件的固定快照**，它与 T01/T02 已验证资产逐字节一致（约 3.53 MB，不含权重或私有双射），并附模型发布方许可证。

已登录且有仓库访问权限的 GitHub CLI 可执行：

```sh
gh release download demo-t02-handoff \
  --repo Catherine-Chu/vllm-mixed-tokenizer-demo \
  --pattern qwen38-27b-t01-t02-source.tar.gz --dir artifacts
"$PY" - <<'PY'
from pathlib import Path
import hashlib
p = Path('artifacts/qwen38-27b-t01-t02-source.tar.gz')
assert hashlib.sha256(p.read_bytes()).hexdigest() == '394ff37af13136077f03d5e059251463f7f59b99a2b9f62c45e5066ec9c6f389'
print('Source archive SHA256 verified')
PY
tar -xzf artifacts/qwen38-27b-t01-t02-source.tar.gz -C artifacts
"$PY" scripts/prepare_source_assets.py \
  --source-dir artifacts/qwen38-27b-t01-t02-source \
  --output-dir artifacts/source-qwen38-27b
```

没有 CLI 时，可登录浏览器从 [Release](https://github.com/Catherine-Chu/vllm-mixed-tokenizer-demo/releases/tag/demo-t02-handoff) 下载同名附件至 `artifacts/`，再执行校验、解压、准备命令。归档 SHA 与逐文件清单见 [source_archive_manifest.json](docs/source_archive_manifest.json)。

也可直接从 HF 固定 revision 下载四个原生文件（不下载权重）：

```sh
"$PY" scripts/prepare_source_assets.py \
  --output-dir artifacts/source-qwen38-27b
```

已有固定 revision 的原生模型目录时使用：

```sh
"$PY" scripts/prepare_source_assets.py \
  --source-dir /absolute/path/to/Qwen3.8-27B \
  --output-dir artifacts/source-qwen38-27b
```

不要先后写同一目标目录。脚本核验全部文件后才创建目标，拒绝覆盖。交付检查曾遇到 HF 返回截断 tokenizer，脚本会校验完整长度与 SHA 并重试；持续失败时使用上面的已核验归档，不放宽黄金 SHA。

```sh
export SOURCE_DIR="$DEMO_ROOT/artifacts/source-qwen38-27b"
```

四个原生文件是 `tokenizer.json`、`tokenizer_config.json`、`config.json`、`generation_config.json`。第五个 [model_info.json](docs/assets/model_info.json)由脚本从仓库复制，是固定来源快照，**不是模型标准运行文件**，不能从当前 HF API 重新生成。原生文件使用条件随模型发布方；仓库不包含原词表或训练权重。

## 3. 离线生成双射及混淆 tokenizer

```sh
"$PY" -m mixed_tokenizer build \
  --source-dir "$SOURCE_DIR" --output-dir artifacts/task01
export RUNTIME_ARTIFACT="$DEMO_ROOT/artifacts/task01/runtime/mixed_tokenizer.json"
export TRUSTED_MAP="$DEMO_ROOT/artifacts/task01/trusted/byte_permutation.json"
export MIXED_TOKENIZER_TEST_BUNDLE="$DEMO_ROOT/artifacts/task01"
"$PY" -m mixed_tokenizer inspect "$RUNTIME_ARTIFACT"
```

每次新构建生成随机双射与独立 `profile_id`，文件摘要不必与历史报告相同。一次实验中客户端和服务必须使用配套制品。预期真实词项 `248077`、模型词表槽 `248320`，Token ID 不变。

| 制品 | 作用及放置位置 |
|---|---|
| `task01/runtime/mixed_tokenizer.json` | 混淆 bytes、原 ID、merge/rank 与配置绑定；用于服务部署 |
| `task01/trusted/byte_permutation.json` | 完整双射；仅可信端输入混淆/输出还原使用，不能复制进服务目录 |
| 原 `SOURCE_DIR` | 离线构建、可信模板/正规化/预切分、原生对照使用 |

混淆制品不是 HF tokenizer 协议，不能仅重命名后交给 AutoTokenizer；通过下面的 `mixed_bytes` 插件加载。隐私目标是“常规服务链路不呈现明文”，不提供密码学保密性：ID 不变且原词表可对照。

## 4. 生成小模型及可加载服务目录

```sh
"$PY" -m mixed_tokenizer.tiny_model \
  --source-dir "$SOURCE_DIR" --output-dir artifacts/task02-tiny-model
"$PY" -m mixed_tokenizer.service build \
  --model artifacts/task02-tiny-model --artifact "$RUNTIME_ARTIFACT" \
  --output artifacts/task02-service
```

一个原生 Qwen full-attention block：hidden/head_dim=32、Q/KV head=1、FP32、最大上下文 512，保留全部 248320 输出槽。约 61 MiB 权重、15,903,904 参数，只验证管线、不验证语言质量。原生与混淆两路必须复用此次生成的相同权重 SHA；固定种子不能替代校验。原环境权重 SHA：`160210b9333bd9c516c3d3828fcdb20f95889cf5b583260d53b722072f12a50c`。

```text
artifacts/task02-tiny-model/       # 原生对照：小模型及原 tokenizer
artifacts/task02-service/
  launch.json                     # CPU 参考参数、模型 SHA
  model/                          # 相同权重、config、generation_config
  tokenizer/
    mixed_tokenizer.json           # 混淆 BPE 输入制品
    tokenizer.json                # 输出载体的 ID lookup，不是输入 BPE
    tokenizer_config.json         # 控制 ID、混淆协议
    deployment.json               # profile、文件 SHA
```

服务目录不含原词表、模板、双射。`bos/eos/pad` 保持原数值与配置角色；不能把全部 special token 当作 EOS，也不能手改制品后跳过摘要校验。业务插件不修改 scheduler、sampler、模型 forward 或 XGrammar；另附一个原生 CPU 平台补丁。

## 5. 启动 CPU 服务并运行可信客户端

终端 A：

```sh
"$PY" -m mixed_tokenizer.service serve \
  --deployment artifacts/task02-service --port 8127
```

启动器使用原生 `vllm.entrypoints.openai.api_server`、`--tokenizer-mode mixed_bytes` 和 `MixedRequestGuard`。固定 CPU 环境、FP32、eager、上下文 512、最大并发 4，绑定 `127.0.0.1`。**910B 不用这个启动器。**

终端 B 设置相同变量后：

```sh
curl --fail http://127.0.0.1:8127/v1/models
"$PY" -m mixed_tokenizer.client \
  --source-dir "$SOURCE_DIR" --artifact "$RUNTIME_ARTIFACT" \
  --trusted-map "$TRUSTED_MAP" --base-url http://127.0.0.1:8127 \
  --text '你好，请输出一个词。' --max-tokens 12
"$PY" -m mixed_tokenizer.client \
  --source-dir "$SOURCE_DIR" --artifact "$RUNTIME_ARTIFACT" \
  --trusted-map "$TRUSTED_MAP" --base-url http://127.0.0.1:8127 \
  --text '你好，请输出一个词。' --chat --stream --max-tokens 12
```

`--chat` 在可信端应用原模板并关闭 thinking，仍调用标准 `/v1/completions`。普通 BPE 由服务实际加载的混淆 tokenizer 执行，客户端不预计算普通 prompt ID。随机模型输出没有语言质量意义，可能很快输出 EOS。

## 6. 构造混淆 prompt 并直接调用标准 API

在可信端准备请求文件；`prompt` 是以 `mixed-input-v1:` 开头的字符串，内含 profile、摘要、普通段混淆 bytes 的 Base64 和显式 added/control ID。不是裸原文，也不是普通文本的 ID 数组。

```sh
"$PY" scripts/api_example.py prepare \
  --source-dir "$SOURCE_DIR" --artifact "$RUNTIME_ARTIFACT" \
  --trusted-map "$TRUSTED_MAP" --text '你好，测试混淆推理。' \
  --output artifacts/request.json
curl --fail-with-body --max-time 120 http://127.0.0.1:8127/v1/completions \
  -H 'Content-Type: application/json' \
  --data-binary @artifacts/request.json --output artifacts/response.json
"$PY" scripts/api_example.py decode \
  --artifact "$RUNTIME_ARTIFACT" --trusted-map "$TRUSTED_MAP" \
  --response artifacts/response.json --output artifacts/restored.json
```

`restored.json` 包含还原文本、输入/输出 ID。`prepare` 默认 temperature=0、seed=19、max_tokens=12、ignore_eos=true、skip_special_tokens=false、return_token_ids=true、stream=false；加 `--chat` 可先应用可信模板。脚本拒绝覆盖输出文件，重复测试换文件名。

API 的 `choices[].text` 是 U+E000～U+E0FF 字节载体，显示为私用字符属正常现象。还原顺序为 `carrier_to_bytes → 逆置换 → 增量 UTF-8 解码`。SSE 使用第 5 节客户端，每个 chunk 增量还原，在 `[DONE]` 后 `finish()`，不能逐 token 单独做 UTF-8 replacement。

## 7. 完整复现验收

使用固定 CPU 环境，先停止手动服务，避免多实例占用内存。新结果写 `artifacts/`，保留历史证据不变。

```sh
export MIXED_TOKENIZER_TEST_BUNDLE="$DEMO_ROOT/artifacts/task01"
"$PY" scripts/run_task02_tests.py \
  --source-dir "$SOURCE_DIR" --report artifacts/retest-segmented.json
"$PY" scripts/run_task02_e2e.py \
  --source-dir "$SOURCE_DIR" --native-model artifacts/task02-tiny-model \
  --deployment artifacts/task02-service --trusted-map "$TRUSTED_MAP" \
  --logs artifacts/retest-e2e-logs --report artifacts/retest-e2e.json
```

历史 T02 标签的分段报告应 `status=PASS`、66 tests、零失败/错误/跳过；端到端报告应 `status=PASS`、12 组 PASS。当前134方案3.1分支已扩充为231项回归，现行规格与运行命令以方案3.1 README 为准。真实冷启动两路服务，比较完整输入 ID、生成 ID、输出 bytes/text，覆盖 SSE、batch、并发隔离、special 过滤、EOS、数字 stop 和负例；不使用 mock 或普通 prompt IDs 绕过分词。

E2E 脚本要求固定 vLLM Git checkout 且恰好应用所附 CPU 补丁，**不能直接用于任意 wheel/NPU 环境，也不能删断言后冒称原验收通过**。参考 [审阅摘要](docs/task02_review.md)、[分段结果](docs/task02_segmented_results.json)、[E2E 结果](docs/task02_e2e_results.json)。跨平台数值差异应定位并记录，不自动豁免。

## 8. 910B 接入验证

### 8.1 软件栈与插件

先确认现场原生 vLLM 0.32.0 能运行，记录 CANN、torch、torch_npu、vllm、vllm-ascend 版本/commit。驱动、CANN、框架、插件按对应版本的[官方兼容矩阵](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html)配套，不能用网页最新版本直接替换项目固定版本。本项目尚无已通过 910B 验证的完整镜像。

运行时需兼容 tokenizers=0.23.2、transformers=5.19.0；可信 chat 前端还核验 Jinja2=3.1.6。若现场不兼容，先记录并适配；不要强制覆盖 NPU 软件栈。也可在 CPU 可信构建机生成制品，再复制小模型/服务目录至设备。

```sh
"$PY" - <<'PY'
from importlib.metadata import entry_points, version, PackageNotFoundError
for name in ('vllm', 'vllm-ascend', 'torch', 'torch-npu', 'transformers', 'tokenizers', 'Jinja2'):
    try:
        print(name, version(name))
    except PackageNotFoundError:
        print(name, 'NOT INSTALLED')
for group in ('vllm.platform_plugins', 'vllm.general_plugins'):
    print(group, [(ep.name, ep.value) for ep in entry_points(group=group)])
PY
```

`VLLM_PLUGINS` 同时过滤 platform/general 插件。**不能只设置 `mixed_bytes`**；已有白名单中保留现场 Ascend 插件名并追加 `mixed_bytes`，以实际 entry point 名称为准。专用受控环境也可 `unset VLLM_PLUGINS`，让 vLLM 自动发现全部已安装插件。不要照搬 `service_environment()` 的 CPU 环境。

### 8.2 原生小模型先行，随后只替换 tokenizer 入口

先单卡 TP=1（小模型 Q/KV head=1，不适合直接 4 卡 TP），保留现场设备可见性及已验证的 NPU 参数。下面 FP32/head_dim32 是与 T02 一致的**待验证起点**，不保证现场算子支持；原生路即失败时先处理平台支持。

```sh
# 先启动原生对照，采集结果后停止，再启动混淆路。
"$PY" -m vllm.entrypoints.openai.api_server \
  --model "$DEMO_ROOT/artifacts/task02-tiny-model" \
  --served-model-name mixed-tiny --host 127.0.0.1 --port 8126 \
  --dtype float32 --tensor-parallel-size 1 \
  --max-model-len 512 --max-num-seqs 4 --max-num-batched-tokens 512 \
  --enforce-eager
```

另一个终端在原生服务运行时保存对照响应（原文只发给这条可信测试基线）：

```sh
curl --fail-with-body --max-time 120 http://127.0.0.1:8126/v1/completions \
  -H 'Content-Type: application/json' \
  --data-binary '{"model":"mixed-tiny","prompt":"你好，测试混淆推理。","max_tokens":12,"temperature":0,"seed":19,"ignore_eos":true,"skip_special_tokens":false,"return_token_ids":true,"stream":false}' \
  --output artifacts/native-response.json
```

停止原生服务后，启动混淆服务：

```sh
"$PY" -m vllm.entrypoints.openai.api_server \
  --model "$DEMO_ROOT/artifacts/task02-service/model" \
  --tokenizer "$DEMO_ROOT/artifacts/task02-service/tokenizer" \
  --tokenizer-mode mixed_bytes \
  --middleware mixed_tokenizer.service_guard.MixedRequestGuard \
  --served-model-name mixed-tiny --host 127.0.0.1 --port 8127 \
  --dtype float32 --tensor-parallel-size 1 \
  --max-model-len 512 --max-num-seqs 4 --max-num-batched-tokens 512 \
  --enforce-eager
```

用第 5–6 节客户端测试。远程可用 SSH 端口转发，无需把服务公开。两路对同一原 prompt 使用相同采样参数，比较 `prompt_token_ids`、`token_ids`、还原文本；原生请求仅用于可信对照。若需改变 head_dim/dtype，应另建配置和证据、同步改变两路，不能手改已有 manifest 或复用历史 PASS。

执行第 6 节的固定示例（不加 `--chat`），得到 `restored.json` 后比较：

```sh
"$PY" - <<'PY'
import json
from pathlib import Path
native = json.loads(Path('artifacts/native-response.json').read_text())
mixed = json.loads(Path('artifacts/restored.json').read_text())
a, b = native['choices'][0], mixed['choices'][0]
assert a.get('prompt_token_ids', native.get('prompt_token_ids')) == b['prompt_token_ids']
assert a['token_ids'] == b['token_ids']
assert a['text'] == b['text']
assert a['finish_reason'] == b['finish_reason']
print('PASS: prompt IDs, output IDs, restored text and finish reason')
PY
```

如果仅文本尾部不同，须按 T02 设计中的“最终不完整 UTF-8”边界检查原始 bytes；不能直接忽略文本断言。这条 smoke test 不替代完整的 12 组端到端用例在 NPU 上重新适配和执行。

### 8.3 后续正式 27B 模型的集成入口

`service build` 只接受 tiny 模型。正式模型单独打包混淆 tokenizer：

```sh
"$PY" -m mixed_tokenizer.deployment \
  --artifact "$RUNTIME_ARTIFACT" --output artifacts/tokenizer-deployment
```

原生 `--model` 指向正式权重，`--tokenizer` 指向该目录，保留 `--tokenizer-mode mixed_bytes`、middleware 和当前客户端使用的 `--served-model-name mixed-tiny`。正式模型的特殊 ID 消费、多模态关闭、混合注意力/平台算子在 T04 验证。当前 tokenizer 配置严格固定 512，**不覆盖 3.5K 输入/1K 输出、四卡、MTP 和性能目标**，不能手改配置后声称已支持。

## 9. 模块、文档与边界

| 模块 | 功能 |
|---|---|
| `build.py` / `permutation.py` / `bpe.py` | 双射、混淆词表/merge、保留 ID 的段内 BPE |
| `frontend.py` | 可信模板、正规化、预切分、added 识别、混淆/还原 |
| `deployment.py` | 可直接加载的 tokenizer 目录及摘要 |
| `vllm_plugin.py` / `vllm_tokenizer.py` / `vllm_renderer.py` | 原生插件注册、服务分词和输出解码 |
| `service_guard.py` | 拒绝未适配入口 |
| `tiny_model.py` / `service.py` / `client.py` | 小模型、CPU 启动器、可信客户端 |
| `scheme31_schema.py` / `scheme31_verified.py` | 按policy分派、固定TI快照与真实compiler来源；旧policy保留原单根证书 |
| `scheme31_frontend.py` / `scheme31_extended_json.py` / `scheme31_extended_grammar.py` | 134扩展语义前端、数据字段与引用改写、统一资源预算 |
| `scheme31_product_compare.py` | 多规则执行字段及全部ID缓存对应；新证据明确runtime_proof=false |
| `scheme31_registration.py` / `scheme31_runtime.py` | 在线按需验证、证据与缓存、EngineCore 轻量准入及独立 Matcher |
| `patches/vllm-0.32.0-scheme31-xgrammar.patch` | vLLM XGrammar 后端四个业务接入点；已使用配套 vLLM commit 时不要重复应用 |
| `patches/vllm-0.32.0-cpu-slot-mapping.patch` | CPU fallback 参数绑定/PAD 尾部修复，两路同时应用，不是 NPU 补丁 |

方案3.1受限路径 S1/S2、S3、历次实现修订及当前入口 A/B 设计见 [文档索引](docs/DOCUMENTS.md)；当前代码修改理由和反例见 [IMPLEMENTATION_REVIEW](docs/scheme31/IMPLEMENTATION_REVIEW.md)。原方案3文档保留为历史架构背景；T01/T02 代码增补仍是本分支复用基础，不能用其“无约束已验证”结论替代 T03 证据。

| 能力 | 当前状态 |
|---|---|
| 无约束文本、完整 prompt ID、输出还原 | CPU 已验证 |
| 可信 chat（thinking 关闭）、SSE、batch、低并发 | CPU 已验证 |
| 数字 stop、EOS、special/non-special added 过滤 | CPU 已验证 |
| 文本 stop、服务端 chat、echo、logprobs 文本、裸 ID、embedding、多模态输入 | Demo 拒绝，未完成适配 |
| 134语义改写、实际产物准入及逐token bitmap | 160场景、316路径、2303前缀已对照；多规则证据不声称全前缀证明；旧policy保留单根强证书 |
| thinking 分段约束、工具文本解析 | 尚未适配 |
| MTP/其他投机、27B 正式权重、混合注意力/视觉、910B、设备异步调度 | 尚未验证，CPU 原生关闭异步调度 |
| 历史134编译时延 | 当时156样本：first_use新增最大478.134ms，cold最大471.842ms；当时未过300ms门槛。T05f最新默认路径重测见T05F_RESULTS.json |
| 边云拆分、长上下文、TTFT/吞吐目标 | 未验证；本机组件计时不构成目标系统性能结论 |

常见失败：来源 SHA 错误→检查 revision/五文件；插件未发现→同一 Python 安装及 `VLLM_PLUGINS`；profile/摘要不匹配→两端是否混用不同构建；输出私用字符→执行还原；NPU 原生路失败→平台支持；CPU slot mapping→固定 CPU 补丁，不能盲目用于 NPU。

原资产、实际随机双射、模型、制品、请求和日志放在忽略的 `artifacts/`，不进入 Git 历史。远端代码仓库仅含必要代码、固定来源元数据和文档证据；Release 另附公开的固定原 tokenizer/config 快照及许可证用于复现，不含权重或实际双射。
