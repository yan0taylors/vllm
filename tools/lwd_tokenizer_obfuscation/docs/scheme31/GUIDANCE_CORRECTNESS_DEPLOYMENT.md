# Guidance 正确性增补部署步骤

本轮待检查，暂不commit。先完成[公共制品与显式及auto操作指南](BACKEND_LIFECYCLE_DEPLOYMENT.md)的环境和基础T05制品准备。当前使用保留 `<`、`>` 的132字节可动子集；不重新生成π，继续使用可信域注册的同一映射。旧Guidance附加制品因解释源码改变需要重新导出，公共tokenizer内容保持不变。

## 1 检查环境

在prototype仓库根目录操作。以下变量沿用完整部署指南，均指真实存在的路径：`SCHEME31_PY`是已安装配对vLLM的Python；`SCHEME31_BASE`是包含service和tokenizer-build的原T05根目录；`SCHEME31_SOURCE`是原tokenizer目录；`SCHEME31_NATIVE_MODEL`是原模型路径；`SCHEME31_RUN`是此次公开输出根目录。

```sh
source artifacts/scheme31-env/activate.sh
"$SCHEME31_PY" -c 'from importlib.metadata import version; print({n: version(n) for n in ("llguidance", "tokenizers", "transformers", "numpy")})'
```

固定llguidance1.7.6，当前环境tokenizers0.23.2、transformers5.19.0；不要自行升级。仓库自带公共Unicode规则包及许可文件。正常部署不需要Rust工具链或联网下载规则，也不需要修改llguidance/XGrammar安装包。

仅维护者重建公共规则包时使用 `scripts/export_guidance_unicode_rules.py --help` 查看固定官方源码输入；导出程序核对crate摘要。该包没有π，可跨模型共享。

## 2 可信侧导出或复用

```sh
"$SCHEME31_PY" -m mixed_tokenizer.scheme31_prepare_startup \
  --demo "$SCHEME31_BASE" \
  --source-tokenizer "$SCHEME31_SOURCE" \
  --output "$SCHEME31_RUN/guidance-catalog" \
  --model "$SCHEME31_NATIVE_MODEL" \
  --dtype float32 --max-model-len 512 \
  --structured-outputs-config '{"backend":"auto"}'
```

该例是CPU小模型配置；实际模型沿用已审核的部署参数。若明确使用Guidance或XGrammar，将auto替换为guidance或xgrammar。也可按原指南指定服务配置文件、环境文件和受支持的命令行覆盖参数。

首次导出Guidance候选时，可信程序通过Guidance公开接口查询原生归一化/预分词规则，生成混淆坐标制品。重复相同身份配置时复用已存在的完整制品。输出的模型目录内应包含：

```text
<model-directory>/
  startup-<configuration-id>.json
  tokenizers/<artifact-digest>/...
  text/...
  grammar/configs/<digest>.json
  grammar/tokenization/<digest>.json
```

检查清单中的 `constraint_backends.backends.guidance.tokenization`。显式Guidance与auto应引用相同的该文件及公共tokenizer；仅XGrammar不需要分词附加文件。文件内没有π或原词表。π仍在可信映射目录。

将输出的公开模型目录手工完整复制到云侧，保持内部相对目录。不要复制 `tokenizer-build/trusted`、原tokenizer、可信映射索引或任何 `byte_permutation.json`。

## 3 云侧启动

将 `GUIDANCE_MANIFEST` 设置为云侧复制后的 `startup-<configuration-id>.json` 路径。

```sh
"$SCHEME31_PY" -m vllm.entrypoints.openai.api_server \
  --model "$SCHEME31_BASE/service/model" \
  --served-model-name mixed-tiny --host 127.0.0.1 --port 8127 \
  --dtype float32 --max-model-len 512 --max-num-seqs 4 \
  --max-num-batched-tokens 512 --enforce-eager \
  --enable-tokenizer-obfuscation \
  --tokenizer-obfuscation-artifacts "$GUIDANCE_MANIFEST" \
  --structured-outputs-config '{"backend":"auto"}'
```

显式backend必须与生成清单一致。auto模式由可信客户端在原约束上沿原生逻辑选择，并携带绑定字段；云侧不再次根据混淆schema自动猜测。普通请求只用公共制品。选中Guidance时才验证附加文件摘要并绑定forcing回调；XGrammar不加载它。后续仍按原生单后端生命周期运行。

无需手工设置 `MIXED_GUIDANCE_TOKENIZATION_CONFIG`，启动/路由模块自动设置。该变量只用于内部传递选中的不可变制品路径。配置或文件错配时按原重制诊断回到可信侧导出，替换整套对应清单；不要在线修改制品或π。

## 4 可信客户端及诊断

沿用 `TrustedInferenceClient.from_startup` 或 `TrustedNativeSession` 的统一可信入口。它根据清单绑定信息定位正确π；原schema选择后端后再进行对应语义改写。

```python
from pathlib import Path
from mixed_tokenizer.client import TrustedInferenceClient

client = TrustedInferenceClient.from_startup(
    Path(source_dir), Path(trusted_manifest), Path(trusted_mapping_root),
    "http://127.0.0.1:8127", enable_constraints=True,
    debug_ab_validation=False,
)
```

A/B默认关闭。开发期将其设为True，可信侧会使用同一Guidance分词附加制品，比较实际Matcher位图。诊断结果只保存在可信进程；不生成证书，不写在线部署文件，不要求云侧匹配debug开关。

## 5 复现功能与组件耗时

```sh
"$SCHEME31_PY" -m unittest discover -s tests -p 'test_scheme31_guidance*.py' -v
"$SCHEME31_PY" scripts/verify_scheme31_guidance.py --help
"$SCHEME31_PY" scripts/validate_scheme31_guidance_online.py --help
"$SCHEME31_PY" scripts/validate_scheme31_backend_lifecycle.py --help
"$SCHEME31_PY" scripts/benchmark_scheme31_guidance_formats.py --help
"$SCHEME31_PY" scripts/benchmark_scheme31_guidance_unicode.py --help
```

覆盖和组件计时脚本的 `--tokenization-artifact` 指向上述Guidance附加文件。省略该参数会使用历史单段BPE实验桥接，不能作为本轮正确性结论。HTTP脚本自动通过清单加载正确制品，无需该参数。正式计时不要与测试、导出或其他重负载并行。

本轮仅验证本地CPU小模型和完整词表，正式27B模型、910B3、真实MTP前向及整机性能仍需单独验收。
