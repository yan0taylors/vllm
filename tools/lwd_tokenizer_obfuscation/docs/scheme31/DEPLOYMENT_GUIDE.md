# 方案3.1 集中式 Demo 部署操作指南

DeepSeek-V4.1-Flash 官方生成配置回退及通用 BatchEncoding 聊天容器已适配。固定来源与复现命令见 [泛化修复部署说明](GENERALITY_FIXES_DEPLOYMENT.md)；不要手工补 generation_config.json，不要猜测生成的 startup 清单文件名。下方五模型待审文字保留原审阅快照，当前版本见 PAIRINGS.json。

五模型阶段历史资料：[设计与一致性论证](FIVE_MODEL_DESIGN.md)、[原生算子边界](FIVE_MODEL_NATIVE_OPERATORS.md)、[验证报告](FIVE_MODEL_REPORT.md)、[完整词表操作指南](FIVE_MODEL_DEPLOYMENT.md)、[结果](FIVE_MODEL_RESULTS.json)。保持132字节；四个HF模型双后端、Kimi仅原生XGrammar，不新增原生不支持的能力。本轮没有修改vLLM与后端核心。当前发布状态以 PAIRINGS.json 为准，历史报告保留原审阅结论。

2026年11月20日已确认并发布模型普适性与DeepSeek增量：prototype `25492aa47826febd4d9e8f659cb0812b7e8ea4ea`，vLLM `ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1`。精确配对见[PAIRINGS](PAIRINGS.json)。下方“待检查/未提交/本地未推送”与原报告为历史审阅快照，以此发布记录为准。

DeepSeek-V4-Flash及新模型来源配置请使用[模型配置与双后端复现指南](DEEPSEEK_FLASH_DEPLOYMENT.md)，先阅读[算子支持边界](MODEL_BACKEND_GENERALITY.md)。这是未commit的模型通用性增量；下方旧Qwen命令及已提交配对保留原状。

本轮 Guidance 正确性增补见[最新设计或操作说明](GUIDANCE_CORRECTNESS_DEPLOYMENT.md)。当前采用保留 `<`、`>` 的132字节可动子集，新增独立分词规则制品及Unicode/format语义改写；保持两后端公共制品与原生单后端生命周期，不改后端核心；本轮已本地commit，未推送，见[打结记录](GUIDANCE132_LOCAL_CHECKPOINT.md)。下文旧实验结果保留其历史口径。

本文从现有工作区的 CPU 环境开始，依次完成基础 tokenizer 与私有 π 生成、按服务配置生成启动制品、启动原生 vLLM、通过统一可信入口发送普通请求和约束请求。操作者不需要手工选择映射文件、tokenizer 文件或 admission 配置。

> 并入 vLLM 仓后，本文所有相对路径（`scripts/`、`src/`）都以
> `tools/lwd_tokenizer_obfuscation/` 为工作目录；启动清单生成统一改用
> `python -m mixed_tokenizer.scheme31_prepare_startup`。

当前已发布的是 **T05f 用户已确认提交版本**，精确功能配对见 `PAIRINGS.json`。本轮已本地commit的后端生命周期增量，先使用本文第1至第3节准备基础资产，再按[后端复用与首次选择操作指南](BACKEND_LIFECYCLE_DEPLOYMENT.md)生成新清单和启动服务；它覆盖下文T05f的后端准备步骤。新版默认auto会离线准备XGrammar和Guidance两个候选，云侧启动仍不加载未选后端，普通请求不触发文法。历史T05f复现继续使用本文原步骤与[T05f设计](T05F_MINIMAL_VALIDATION_DESIGN.md)。本机验证使用macOS CPU、完整目标词表和随机权重小模型，不代替910B3/27B/MTP实机验收。

默认不执行 A/B 验收，不创建或共享证书数据库。可信入口只发送改写后的正常请求，云侧使用混淆 TI 原生编译。调试是进程运行选项，不参与制品唯一性；同一份制品可用于默认和本地调试模式。仅混淆服务预建输出视图；混淆可信客户端启动时也预建 chat 模板 tokenizer。未启用混淆则保持原生 tokenizer 与 decoder 流程。

## 1 准备运行环境

在终端 A 执行。以下工作区和 Python 环境已经存在；不在 910B/NPU 上套用这些 CPU 设置。

```sh
cd /Users/chuwenjie/Documents/ChatGPT/StructuredOutput/worktrees/scheme31-prototype
source artifacts/scheme31-env/activate.sh
export SCHEME31_RUN="$SCHEME31_PROTO/artifacts/t05f-guide"
export SCHEME31_SOURCE="$SCHEME31_PROTO/../../report/work/obfuscated_s1/evidence"
export SCHEME31_BASE="$SCHEME31_RUN/base"
export SCHEME31_CATALOG="$SCHEME31_RUN/catalog"
export SCHEME31_NATIVE_MODEL="$SCHEME31_RUN/native-model"
export VLLM_XGRAMMAR_CACHE_MB=512
export XGRAMMAR_MAX_RECURSION_DEPTH=10000
export VLLM_PLUGINS=""
export VLLM_USE_RUST_FRONTEND=0
mkdir -p "$SCHEME31_RUN/config"

git branch --show-current
git -C "$SCHEME31_VLLM" branch --show-current
"$SCHEME31_PY" -B - <<'PY'
from importlib.metadata import version
from pathlib import Path
import os
import mixed_tokenizer
import vllm
for name in ('vllm', 'torch', 'transformers', 'tokenizers', 'xgrammar'):
    print(name, version(name))
print('prototype', mixed_tokenizer.__file__)
print('vllm', vllm.__file__)
source = Path(os.environ['SCHEME31_SOURCE'])
for name in ('tokenizer.json', 'tokenizer_config.json', 'config.json',
             'generation_config.json', 'model_info.json'):
    if not (source / name).is_file():
        raise SystemExit(f'原始资产缺失：{name}')
PY
```

两条分支应分别是 `demo/scheme3.1`、`demo/scheme3.1-structured-output`。导入路径应指向这两个工作树。参考环境为 Python 3.12、vLLM 0.32.0 CPU、XGrammar 0.2.8；完整依赖以已有环境和配对记录为准。`VLLM_PLUGINS=""` 关闭无关自动插件发现，本分支启动 hook 会注册所需混淆 tokenizer。

如果缺少原始资产，先用仓库 `scripts/prepare_source_assets.py --source-dir <已下载的固定模型目录> --output-dir <新的可信资产目录>` 校验并准备，再把 `SCHEME31_SOURCE` 改为该目录。不要把它指向混淆 tokenizer 目录。原词表与模型权重不在 Git 仓库中。

若缺少整个 Python/vLLM CPU 环境，应先准备固定版本依赖。`docs/CPU_REPRODUCTION.md` 记录的是 T02 历史环境，不能用其中“上游源码加单个补丁”替代当前配对 vLLM 工作树。正式 910B3 环境、27B 权重与真实 MTP 不在本文安装和验证范围内。

后续终端 B 也先执行本节变量设置。每次新实验请使用新的 `SCHEME31_RUN`；基础模型和基础混淆目录已存在时，第2节会拒绝覆盖。

## 2 生成本机小模型和基础混淆制品

```sh
"$SCHEME31_PY" -B -m mixed_tokenizer.tiny_model \
  --source-dir "$SCHEME31_SOURCE" \
  --output-dir "$SCHEME31_NATIVE_MODEL"

"$SCHEME31_PY" -B scripts/prepare_scheme31_t05_demo.py \
  --source-dir "$SCHEME31_SOURCE" \
  --native-model "$SCHEME31_NATIVE_MODEL" \
  --output "$SCHEME31_BASE" \
  > "$SCHEME31_RUN/base-build.log" 2>&1
```

第一条命令产生固定随机权重的小模型，保留完整目标词表，仅验证系统行为，不用于判断语言质量。第二条默认随机生成符合 T05 规则的 π；本指南不传测试专用的 `--test-cycle`。

完成后有两类目录：

| 路径 | 用途与放置要求 |
|---|---|
| `base/tokenizer-build/trusted/byte_permutation.json` | 唯一私有 π 文件，留在可信域 |
| `base/service/tokenizer/` | 对应同一 π 的混淆 tokenizer 部署文件 |
| `base/service/model/` | 服务使用的小模型权重和模型配置，不含原词表 |
| `base/service/scheme31-config.json` | 基础约束配置，后续由统一制品程序按实际服务配置生成对应变体 |

基础程序只导出约束配置，不构造双路 TI，不创建证书库，也不离线枚举未来 schema。普通在线请求不会进行 schema 改写或文法编译。新约束配置中的历史 TI 摘要字段为 null；调试开关不写入制品。

## 3 写入服务配置和环境文件

下面生成共享服务配置。普通与约束服务只在是否显式选择 XGrammar 上有区别。

```sh
"$SCHEME31_PY" -B - <<'PY'
import os
from pathlib import Path
import yaml
root = Path(os.environ['SCHEME31_RUN'])
config = {
    'model': str(Path(os.environ['SCHEME31_BASE']) / 'service/model'),
    'served-model-name': 'mixed-tiny',
    'host': '127.0.0.1',
    'port': 8127,
    'dtype': 'float32',
    'max-model-len': 512,
    'max-num-seqs': 4,
    'max-num-batched-tokens': 512,
    'language-model-only': True,
    'enforce-eager': True,
    'distributed-executor-backend': 'uni',
    'async-scheduling': False,
}
(root / 'config/vllm.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
(root / 'config/vllm.env').write_text(
    'VLLM_XGRAMMAR_CACHE_MB=512\n'
    'XGRAMMAR_MAX_RECURSION_DEPTH=10000\n'
    'VLLM_USE_RUST_FRONTEND=0\n'
)
PY
```

原生 vLLM 通过显式 `--config` 读取 YAML，不自动读取 `.env`。可信生成程序通过 `--env-file` 读取上面的环境文件；云侧启动使用第1节显式 `export` 的同值环境。服务命令行覆盖优先于 YAML，YAML 优先于原生默认值。改变会影响制品的覆盖参数时，必须在制品生成与服务启动两侧同时应用。

## 4 生成普通与约束两种启动清单

```sh
"$SCHEME31_PY" -B -m mixed_tokenizer.scheme31_prepare_startup \
  --demo "$SCHEME31_BASE" \
  --source-tokenizer "$SCHEME31_SOURCE" \
  --output "$SCHEME31_CATALOG" \
  --service-config "$SCHEME31_RUN/config/vllm.yaml" \
  --env-file "$SCHEME31_RUN/config/vllm.env" \
  > "$SCHEME31_RUN/prepare-plain.log" 2>&1

"$SCHEME31_PY" -B -m mixed_tokenizer.scheme31_prepare_startup \
  --demo "$SCHEME31_BASE" \
  --source-tokenizer "$SCHEME31_SOURCE" \
  --output "$SCHEME31_CATALOG" \
  --service-config "$SCHEME31_RUN/config/vllm.yaml" \
  --env-file "$SCHEME31_RUN/config/vllm.env" \
  --structured-outputs-config '{"backend":"xgrammar"}' \
  > "$SCHEME31_RUN/prepare-grammar.log" 2>&1
```

每个日志末尾应有 `status: READY`、`startup_manifest`、`model_directory`、`trusted_online_root`。下面自动提取路径，不需要手工复制长摘要文件名：

```sh
"$SCHEME31_PY" -B - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['SCHEME31_RUN'])
records = {}
for kind in ('plain', 'grammar'):
    text = (root / f'prepare-{kind}.log').read_text()
    candidates = []
    for pos, ch in enumerate(text):
        if ch != '{':
            continue
        try:
            value, _ = json.JSONDecoder().raw_decode(text[pos:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get('status') == 'READY' and 'startup_manifest' in value:
            candidates.append(value)
    if len(candidates) != 1:
        raise SystemExit(f'{kind} 准备未成功或 READY 记录不唯一，请检查日志')
    records[kind] = candidates[0]
    (root / f'{kind}-manifest.path').write_text(candidates[0]['startup_manifest'])
if records['plain']['trusted_online_root'] != records['grammar']['trusted_online_root']:
    raise SystemExit('两种配置选择的可信映射目录不同')
(root / 'trusted-root.path').write_text(records['plain']['trusted_online_root'])
for kind, value in records.items():
    print(kind, value['startup_manifest'])
print('可信映射目录', records['plain']['trusted_online_root'])
PY

export SCHEME31_PLAIN_MANIFEST="$(cat "$SCHEME31_RUN/plain-manifest.path")"
export SCHEME31_GRAMMAR_MANIFEST="$(cat "$SCHEME31_RUN/grammar-manifest.path")"
export SCHEME31_TRUSTED_ROOT="$(cat "$SCHEME31_RUN/trusted-root.path")"
```

同一模型目录下，两份启动清单共享混淆 tokenizer。可信目录新增 `bindings/<绑定摘要>.json`，索引指向已有 π 文件，不再复制 π。新建和命中复用都会检查并登记索引。在线客户端只需所选 `startup_manifest` 与 `trusted_online_root`；程序根据绑定自动找到 π，选错目录或制品会在发送请求前拒绝。

## 5 启动普通文本服务并发送请求

终端 A 保持前面的环境，启动前台服务：

```sh
"$SCHEME31_PY" -B -m vllm.entrypoints.openai.api_server \
  --config "$SCHEME31_RUN/config/vllm.yaml" \
  --enable-tokenizer-obfuscation \
  --tokenizer-obfuscation-artifacts "$SCHEME31_PLAIN_MANIFEST"
```

出现服务启动完成日志后，在终端 B 执行第1节变量设置，再执行：

```sh
export SCHEME31_PLAIN_MANIFEST="$(cat "$SCHEME31_RUN/plain-manifest.path")"
export SCHEME31_TRUSTED_ROOT="$(cat "$SCHEME31_RUN/trusted-root.path")"
curl --fail --max-time 10 http://127.0.0.1:8127/health

"$SCHEME31_PY" -B -m mixed_tokenizer.client \
  --source-dir "$SCHEME31_SOURCE" \
  --startup-manifest "$SCHEME31_PLAIN_MANIFEST" \
  --trusted-root "$SCHEME31_TRUSTED_ROOT" \
  --base-url http://127.0.0.1:8127 \
  --text '你好，请输出一个词。' --max-tokens 16
```

客户端打印的是可信域还原后的结果。随机小模型可能输出无意义文本或立即结束；这本身不构成功能失败。服务收到混淆 envelope，普通请求不会创建约束改写器。不要把明文直接 `curl` 到混淆服务的 `/v1/completions`，该接口要求可信入口生成的 envelope。

> 搭配 vllm-data-comm release/main 线（PR#107/#125 合入后）启动时，上面的
> `--enable-tokenizer-obfuscation --tokenizer-obfuscation-artifacts <清单>` 两个
> CLI 旗标已并入 `--additional-config` 的 `tokenizer_obfuscation` 块，等价写法为
> `--additional-config '{"tokenizer_obfuscation":{"artifacts":"<清单路径>"}}'`
> （`enabled` 可省略，由 `artifacts` 推导）；本文其余命令按 v0.32 CPU 配对线
> 保留旗标写法。

终端 A 按 `Ctrl+C` 停止服务，等待进程退出后再进行下一节。不要同时启动两个占用 8127 端口的实例。

## 6 启动约束服务并发送动态 schema

终端 A：

```sh
export SCHEME31_GRAMMAR_MANIFEST="$(cat "$SCHEME31_RUN/grammar-manifest.path")"
"$SCHEME31_PY" -B -m vllm.entrypoints.openai.api_server \
  --config "$SCHEME31_RUN/config/vllm.yaml" \
  --enable-tokenizer-obfuscation \
  --tokenizer-obfuscation-artifacts "$SCHEME31_GRAMMAR_MANIFEST" \
  --structured-outputs-config '{"backend":"xgrammar"}'
```

终端 B：

```sh
export SCHEME31_GRAMMAR_MANIFEST="$(cat "$SCHEME31_RUN/grammar-manifest.path")"
export SCHEME31_TRUSTED_ROOT="$(cat "$SCHEME31_RUN/trusted-root.path")"
cat > "$SCHEME31_RUN/config/constraint.json" <<'JSON'
{"choice":["ready"]}
JSON

curl --fail --max-time 10 http://127.0.0.1:8127/health
"$SCHEME31_PY" -B -m mixed_tokenizer.client \
  --source-dir "$SCHEME31_SOURCE" \
  --startup-manifest "$SCHEME31_GRAMMAR_MANIFEST" \
  --trusted-root "$SCHEME31_TRUSTED_ROOT" \
  --base-url http://127.0.0.1:8127 \
  --text '请按约束返回状态。' \
  --constraint-file "$SCHEME31_RUN/config/constraint.json" \
  --max-tokens 16
```

这是最小约束连通性用例，预期结果为 `ready`。`--constraint-file` 自动启用可信侧约束入口，按同一 π 改写 schema，再发往服务；默认不执行 A/B 编译或发布证书。无需手工传 `--artifact`、`--trusted-map` 或 `--scheme31-config`。新 schema 仍受现行语义改写规则和原生编译检查；默认不再逐请求证明产物一致，不能把编译成功推导为所有原生 schema 都一致。

在该服务上不传 `--constraint-file` 发送普通请求，同样不会执行文法混淆；服务具有约束能力不意味着每条请求都使用约束。客户端和服务必须选择相同绑定的制品；目录可分别复制，不需要共享 admission store。动态 schema 直接随请求发送。

## 7 配置变化后的制品重制与停止

服务提示 `SCHEME31_STARTUP_CONFIGURATION_MISMATCH` 时，先看制品名、具体配置项、生产值与当前值。不要编辑带摘要的启动清单、混淆 tokenizer 或私有 π 来绕过检查。

只改变服务配置时：

1. 停止正在运行的服务。
2. 将新的制品相关参数写入第3节 YAML/环境文件；若使用命令行覆盖，也须同步到可信生成命令。
3. 保留原 `SCHEME31_BASE` 和 π，重新执行第4节对应的准备命令与路径提取。
4. 使用新返回的清单执行第5或第6节启动命令。未改变的 tokenizer 和私有映射继续复用。

需要轮换 π 时：选择新的基础输出目录，重新执行第2节及后续步骤，并整体切换客户端与服务。不能把新映射覆盖到旧 `byte_permutation.json`，也不能让在途请求混用新旧 profile。

所有命令返回非零时停止当前步骤，查看该步骤日志并修复原因；不要继续使用旧路径文件冒充新构建结果。以 `Ctrl+C` 停止前台服务，本指南不使用模糊进程匹配或批量杀进程命令。

## 8 手工迁移到另一台机器时的边界

下面是制品交付说明，不是已实现的动态边云协同协议。

| 留在可信域 | 人工交付云侧 |
|---|---|
| 原 tokenizer 资产；`base/tokenizer-build/trusted/` 下 π 与绑定索引；原请求和原 schema | READY 返回的完整 `model_directory`；服务所需权重和配置；配对运行代码与兼容环境 |

不要复制整个 `base`、整个可信运行根或原始 tokenizer 目录到云侧。复制整个 `model_directory`，保留共享组件和相对路径；只复制单个 startup JSON 不够。私有映射根目录与 portable 模型目录必须互不包含。

云侧通过 `--config <云侧配置>`、`--tokenizer-obfuscation-artifacts <云侧模型目录中的清单>` 启动，模型和目录路径可换为云侧本地路径；制品相关实际参数和软件版本须匹配。原生 vLLM 不自动加载可信侧的环境文件，要由云侧启动环境显式配置。

**本轮 A/B 调试不产生跨机器证书交接。**普通约束请求只携带改写后的 schema，默认和本地调试都不要求在线同步 admission DB。已有请求级 reasoner context、可追加控制查询和多模态输入的跨机器交付属于单独边云设计，不能由本轮文本集中式验证推导为全部完成。

后续代码发布仍使用这两个配对分支；prototype 代码现位于本仓的 `tools/lwd_tokenizer_obfuscation/`，下文的独立 clone 仅用于追溯历史配对：

```sh
git clone --branch demo/scheme3.1 \
  https://github.com/Catherine-Chu/vllm-mixed-tokenizer-demo.git
git clone --branch demo/scheme3.1-structured-output \
  https://github.com/Catherine-Chu/vllm.git
```

部署时按 `PAIRINGS.json` 的已验证 commit 配对，不能仅因两个分支都最新就判定兼容。本轮T05f功能配对为prototype `16915930346912368359caa8d15c471b0d37f23e`、vLLM `45f5d321c3c576599f0e2cade9168c40531d4a00`；后续文档提交可沿用此功能配对。原Word和结果中的待审状态属于审阅快照，不代表当前发布状态。

## 9 可选本地调试

开启 A/B 调试不需重制基础 tokenizer 或启动清单。在第6节可信客户端命令末尾添加 `--debug-ab-validation`。Python 长驻客户端对应：

```python
from mixed_tokenizer.client import TrustedInferenceClient

client = TrustedInferenceClient.from_startup(
    source_dir, startup_manifest, trusted_root,
    enable_constraints=True,
    debug_ab_validation=True,
    base_url="http://127.0.0.1:8127",
)
```

该调试仅在可信进程建立原始与混淆编译上下文，并对实际产物验收。失败拒绝并报警；成功只发送正常混淆请求，进程内缓存结果，不写云侧要读取的证书文件。不要每请求重新创建 client；构造它的成本属于可信服务启动。默认和调试模式都会在该阶段预建 chat 模板 tokenizer，首条 chat 复用，不再重复构造。

云侧需要检查完整 TI 时，在第6节 vLLM 启动命令末尾添加：

```sh
--tokenizer-obfuscation-debug-ti-validation
```

仍使用原来的 `SCHEME31_GRAMMAR_MANIFEST`。完整服务 YAML 对应字段为 `tokenizer-obfuscation-debug-ti-validation: true`。可信制品生成程序读取该 YAML 时忽略此运行策略；该参数不是影响唯一性的覆盖项，不能作为 `prepare_scheme31_startup.py` 的直接覆盖参数。它也不会单独启用混淆。

云侧本地 TI 调试不要求可信侧写新摘要：它用已导入的混淆词表重建本地参考，比较实际 TI 全量词表、排序与 trie。该调试会增加首次约束 TI 初始化成本；性能验收须用默认关闭状态。

## 10 未启用混淆的原生服务

使用具有原生 tokenizer 的原模型目录，不传混淆使能、制品或显式约束后端等会强制启用混淆的部署参数：

```sh
"$SCHEME31_PY" -B -m vllm.entrypoints.openai.api_server \
  --model "$SCHEME31_NATIVE_MODEL" \
  --served-model-name native-tiny \
  --host 127.0.0.1 --port 8127 \
  --dtype float32 --max-model-len 512 \
  --max-num-seqs 4 --max-num-batched-tokens 512 \
  --enforce-eager --distributed-executor-backend uni --no-async-scheduling
```

原生默认 backend=auto 不会强制混淆。此时按原生 OpenAI 请求协议发送明文，原生 decoder 复用原生 tokenizer；不会预建混淆输出视图。不要将混淆服务的 `base/service/model` 作为此命令的原模型目录，因为它故意不包含原词表。

## 11 常驻部署与本地复测

逐条CLI命令适合连通性检查，每次都会初始化新可信进程。实际在线入口应在接收请求前创建一个 TrustedInferenceClient，后续普通、chat 和约束请求复用该客户端；云侧先完成正常服务启动再开放流量。独立直接使用 TrustedFrontend 的程序应在自己的启动阶段调用 `frontend.prepare_chat_tokenizer()`；标准客户端已自动完成，无需手动调用。

下面重测已准备好的本机路径。`SCHEME31_RUN` 下须已按前文生成 `plain-manifest.path`、`grammar-manifest.path`、`trusted-root.path` 以及 `config/vllm.yaml`。评估期间不要并行运行其他CPU测试；输出目录请选择新目录。

```sh
"$SCHEME31_PY" -B scripts/measure_scheme31_startup_plain.py \
  --run "$SCHEME31_RUN" --source-dir "$SCHEME31_SOURCE" \
  --output "$SCHEME31_RUN/startup-plain-latency.json"

"$SCHEME31_PY" -B scripts/measure_scheme31_minimal_latency.py \
  --startup-manifest "$SCHEME31_GRAMMAR_MANIFEST" \
  --trusted-root "$SCHEME31_TRUSTED_ROOT" \
  --source-dir "$SCHEME31_SOURCE" \
  --output "$SCHEME31_RUN/compile-latency"
```

这两项是组件计时，排除网络、模型前向和调度队列。正式TTFT/吞吐目标必须在实际910B3边云环境另测，不能用本机数值替代。

## 12 边云明文 chat 入口（裸 curl）

2026年12月1日新增，设计见[边侧明文 chat 设计](EDGE_PLAINTEXT_CHAT_DESIGN.md)。该增量只在 demo 仓库；vLLM 与 vllm-ascend 无改动。边进程按现有混淆部署启动（`--additional-config` 的 `tokenizer_obfuscation.artifacts` 或等价旗标，role=edge），并在边进程环境导出下列变量——`MIXED_TOKENIZER_STARTUP_MANIFEST` 由启动 hook 从制品参数自动设置，后两项须由操作者导出：

```sh
export MIXED_TOKENIZER_TRUSTED_ROOT="<trusted_online_root>"
export MIXED_TOKENIZER_SOURCE_DIR="$SCHEME31_SOURCE"
export MIXED_TOKENIZER_TEXT_CONFIG="<text 输出视图配置路径>"
```

设置 `MIXED_TOKENIZER_TRUSTED_ROOT` 即声明边意图；残缺三元组会在服务启动时直接报错，不会静默退回信封-only 行为。仅设置 `MIXED_TOKENIZER_SOURCE_DIR` 的进程（如测试运行器）不是边。云侧进程不得导出这两个可信变量。服务旗标按需加 `--reasoning-parser qwen3` / `--tool-call-parser qwen3_xml`（输出解析在边内还原后的明文上原生运行）；不要设置 `--chat-template` 与 `--enable-auto-tool-choice`（stage 1 边界，见设计文档）。

启动完成后即可用标准 OpenAI 明文请求（端口按实际边服务）：

```sh
curl http://<边地址>:<端口>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6",
    "messages": [{"role": "user", "content": "what is deep learning?"}],
    "max_tokens": 200,
    "temperature": 0
  }'
```

加 `"stream": true` 走 SSE；`"chat_template_kwargs": {"enable_thinking": true}` 输出 reasoning 分离；`response_format` 约束走既有边内 schema 改写（服务需带约束清单启动）；`stop` 为明文字符串，边内转换后生效。同一请求分别用第5节的 CLI 可信客户端（信封路径）与本节明文 curl 发送，生成 token ID 应逐一致；这是该入口的核心一致性验收。明文仅存在于 curl 与边进程之间，WAN 上仍只有信封、混合 schema 与张量。

集中式部署（未导出可信变量）行为不变：chat 入口继续报"render chat in the trusted frontend"，`/v1/completions` 仍只接受信封。
