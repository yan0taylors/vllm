# 五模型完整词表验证与部署增量指南

本轮支持范围以固定 vLLM 的原生入口为准。Qwen3.8-27B、DeepSeek-V4-Flash、GLM-5.3、MiniMax-M3 验证 XGrammar 与 Guidance；Kimi-K3 仅验证原生可用的 XGrammar。固定 vLLM Guidance 不接受 Kimi 的 slow tokenizer，本项目不增加后端桥接。以下命令用于完整词表、随机小模型的集中式功能验证，不替代原模型权重、MTP、多模态及目标 NPU 验收。

本轮代码尚待检查、未提交。已发布的前轮功能配对见 [PAIRINGS.json](PAIRINGS.json)。部署总体步骤继续使用 [完整指南](DEPLOYMENT_GUIDE.md)，本文补充五模型来源、算子及验证命令。

## 1 准备环境与独立目录

在 prototype 仓库根目录执行。环境应使用配对 vLLM、XGrammar 0.2.8、llguidance 1.7.6、transformers 5.19.0、Python tokenizers 0.23.2。Guidance 内嵌 Rust tokenizers 为 0.21.2，不能用 Python 版本替代其规则语义。Kimi 可信侧另需 tiktoken 0.14.0；云侧混淆 BPE 无需加载它。

```sh
source artifacts/scheme31-env/activate.sh
export SCHEME31_FIVE_ROOT="$PWD/artifacts/five-model-review"
mkdir -p "$SCHEME31_FIVE_ROOT/sources"
"$SCHEME31_PY" -m pip install tiktoken==0.14.0
```

不要覆盖已有测试输出目录。正式服务使用的原始 tokenizer、私有 π 和官方自定义 Python loader 均留在可信域。

## 2 获取固定版本文件并生成可信来源清单

[FIVE_MODEL_ASSETS.json](FIVE_MODEL_ASSETS.json) 记录五个精确型号、revision、原生 tokenizer mode、文件 SHA256 和后端支持边界。它不包含权重、原始词表或私有映射。以下脚本只下载列出的源配置，核对每个文件后生成 `scheme31-source.json`；Kimi 的依赖版本清单由可信侧生成，不从模型仓库下载。

```sh
HF_HUB_OFFLINE=0 "$SCHEME31_PY" - <<'PY'
import hashlib, json, os
from pathlib import Path
from huggingface_hub import snapshot_download
from mixed_tokenizer.codec import canonical_json

root = Path(os.environ["SCHEME31_FIVE_ROOT"])
spec = json.loads(Path("docs/scheme31/FIVE_MODEL_ASSETS.json").read_text())
rows = []
for entry in spec["models"]:
    dest = root / "sources" / entry["name"]
    manifest = entry["source_manifest"]
    files = manifest["files_sha256"]
    generated = "scheme31-native-dependencies.json"
    snapshot_download(entry["model_id"], revision=entry["revision"],
                      allow_patterns=[name for name in files if name != generated],
                      local_dir=dest)
    if "trusted_dependency_manifest" in entry:
        (dest / generated).write_bytes(canonical_json(entry["trusted_dependency_manifest"]) + b"\n")
    for name, expected in files.items():
        actual = hashlib.sha256((dest / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"source checksum mismatch: {entry['name']}/{name}")
    (dest / "scheme31-source.json").write_text(json.dumps(manifest, ensure_ascii=False))
    rows.append({key: entry[key] for key in (
        "name", "model_id", "revision", "tokenizer_mode",
        "selected_backends", "reference_backends")}
        | {"source_dir": str(dest.resolve())})
(root / "matrix.json").write_text(json.dumps(
    {"format": "scheme31-tokenizer-matrix-v1", "models": rows},
    ensure_ascii=False, indent=2))
PY
```

Kimi 需要执行已审核且逐文件绑定的官方 Python tokenizer。源文件或 tiktoken 版本改变时，旧来源清单不能直接沿用。HF 模型从原生加载后的有效配置取算子，不只读取磁盘 tokenizer.json；因此 MiniMax 的 identity TemplateProcessing 也会进入能力检查。

## 3 生成随机小模型与混淆制品

```sh
"$SCHEME31_PY" scripts/validate_scheme31_tokenizer_matrix.py \
  --matrix "$SCHEME31_FIVE_ROOT/matrix.json" \
  --output "$SCHEME31_FIVE_ROOT/run" --phase prepare
```

每模型输出 `native-tiny/`、`demo/`、`http/plan.json` 和 `run.json`。小模型保留官方完整 embedding/head 宽度，原生与混淆服务使用相同权重。模型原始架构没有被模拟；模型 mode 来自真实来源配置，不由替代的 Llama 网络猜测。每份制品默认生成固定尖括号的132字节受限随机 π；需要重用已审核映射时可显式传 `--reuse-bundle /trusted/tokenizer-build`。

HF 模型可信输入复用原生归一化、预分词并发送混淆字节分段。Kimi 可信输入执行完整原生 encode，保留 chat 分段特殊标记权限，再将普通 token 字节混淆、按段发送；云侧 BPE 返回原 ID。Kimi 并非“可信侧只做预分词”的实现。其小输出配置另保存原生 added/special ID 集合，云侧委托原生 SlowIncrementalDetokenizer；四个 HF 模型继续使用原 Fast 路径。

## 4 运行原生与混淆 HTTP 对照

```sh
"$SCHEME31_PY" scripts/validate_scheme31_tokenizer_matrix.py \
  --matrix "$SCHEME31_FIVE_ROOT/matrix.json" \
  --output "$SCHEME31_FIVE_ROOT/run" --phase verify

MIXED_FIVE_MODEL_RUN="$SCHEME31_FIVE_ROOT/run" \
  "$SCHEME31_PY" -m unittest discover -s tests \
  -p test_scheme31_five_model_inputs.py -v

"$SCHEME31_PY" scripts/validate_scheme31_tokenizer_masks.py \
  --runs-root "$SCHEME31_FIVE_ROOT/run" --phase all

"$SCHEME31_PY" scripts/validate_scheme31_kimi_auto.py \
  --run "$SCHEME31_FIVE_ROOT/run/kimi-k3/run.json" \
  --output "$SCHEME31_FIVE_ROOT/run/kimi-auto"
```

矩阵程序运行9个原生可用组合，分别启动原生和混淆 CPU 服务。查看 `run/matrix-results.json`、各 `http/results.json` 和 `run/tokenizer-input-output-results.json`。Kimi Guidance 单列 `NATIVE_UNSUPPORTED`，不计入成功生成或混淆失败。测试会比较完整 Token ID、还原文本和结束原因，并检查普通请求不初始化文法后端。模板测试使用官方 tokenizer API，不宣称覆盖全部 vLLM renderer、parser 或多模态链。

## 5 正式服务制品与加载

验证通过后，仍由可信侧独立执行 `prepare_scheme31_startup.py`，按实际服务配置导出公共制品和后端小配置，再手工复制云侧目录。每模型目录内公共 tokenizer/text 制品跨后端复用；后端配置、Guidance forcing 制品单独保存。不要将 `demo/tokenizer-build/trusted` 或 `sources` 复制到云侧。

```sh
"$SCHEME31_PY" -m mixed_tokenizer.scheme31_prepare_startup \
  --demo /trusted/model-demo \
  --source-tokenizer /trusted/model-source \
  --output /trusted/export-model \
  --service-config /trusted/service.yaml \
  --env-file /trusted/service.env
```

`service.yaml` 的 `structured-outputs-config.backend` 可指定 xgrammar、guidance 或 auto。Kimi 显式 guidance 会按原生能力拒绝；auto 目录保存该不可用标记，不生成假 Guidance 适配。auto 保留原生单后端生命周期：可信侧依据原 schema 首次选择后端、改写并携带选择结果，云侧按该结果加载后端附件；后续原生校验与复用逻辑保持不变。启动与请求调试开关不改变制品身份。

Kimi 的有效配置还需保留 `tokenizer-mode: kimi_k3` 和 `trust-remote-code: true`，对应命令行 `--tokenizer-mode kimi_k3 --trust-remote-code`。后一个值用于可信侧官方原生 loader 和配置身份；混淆 tokenizer 工厂接受该布尔值后仍只读绑定的本地 JSON，不转发给 HF 或动态源码 loader。HF 四模型的模式取资产清单中的实际值。不要因为小网络架构为 Llama 就自动改掉这些模式。

云侧按完整部署指南启动 vLLM，显式传 `--enable-tokenizer-obfuscation --tokenizer-obfuscation-artifacts /cloud/model/startup.json`；模型网络配置和有效 tokenizer mode 必须与可信准备输入一致。未启用混淆时维持原生 tokenizer/decoder 路径。可信在线程序使用统一加载入口定位私有 π，校验 profile、映射承诺和来源绑定，不手工指定另一份映射。

## 6 复用边界

相同算子族可复用代码，不等于不同模型可复用同一词表制品。同一模型的源词表、模板、有效特殊角色和依赖版本不变时按既有内容寻址机制复用；变化时只重制受影响对象。132字节范围不变，也不意味着不同随机 π 的制品能混用。

本轮不增加原生不支持的模型/后端能力。原生可达但尚未实现的 tokenizer 算子在制品生成阶段明确报能力缺口；在线 schema 不因“尚未证明”提前拒绝。正式权重、MTP、多模态与所有模型 parser 组合仍需单独验收。
