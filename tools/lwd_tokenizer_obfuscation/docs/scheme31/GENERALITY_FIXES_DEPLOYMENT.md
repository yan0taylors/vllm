# DeepSeek V4.1 和通用聊天容器修复部署说明

本增量继续使用[完整部署指南](DEPLOYMENT_GUIDE.md)的统一可信生成、手工传输和云侧启动流程。固定配对见 [PAIRINGS.json](PAIRINGS.json)。公共词表跨 XGrammar/Guidance 复用，132字节可动范围不变；未启用混淆的原生流程不变。

## 1 获取和绑定官方来源

以下命令在 prototype 根目录执行；使用已有配对环境。四个泛化模型的固定 revision 和文件摘要保存在 [GENERALITY_FIXES_ASSETS.json](GENERALITY_FIXES_ASSETS.json)。不要将来源目录、私有 π 或官方 tokenizer Python 文件传到云侧。

```sh
source artifacts/scheme31-env/activate.sh
export SCHEME31_FIX_ROOT="$PWD/artifacts/generality-fix-review"
mkdir -p "$SCHEME31_FIX_ROOT/sources"
HF_HUB_OFFLINE=0 "$SCHEME31_PY" - <<'PY'
import hashlib, json, os
from pathlib import Path
from huggingface_hub import snapshot_download
from mixed_tokenizer.codec import canonical_json

root = Path(os.environ['SCHEME31_FIX_ROOT'])
spec = json.loads(Path('docs/scheme31/GENERALITY_FIXES_ASSETS.json').read_text())
rows = []
for entry in spec['models']:
    dest = root / 'sources' / entry['name']
    manifest = entry['source_manifest']
    files = manifest['files_sha256']
    generated = 'scheme31-native-dependencies.json'
    snapshot_download(entry['model_id'], revision=entry['revision'],
                      allow_patterns=[name for name in files if name != generated],
                      local_dir=dest)
    if 'trusted_dependency_manifest' in entry:
        (dest / generated).write_bytes(
            canonical_json(entry['trusted_dependency_manifest']) + b'\n')
    for name, expected in files.items():
        if hashlib.sha256((dest / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"source checksum mismatch: {entry['name']}/{name}")
    if 'generation_config.json' not in files and (dest / 'generation_config.json').exists():
        raise ValueError('use a clean source directory; do not add generation_config.json')
    (dest / 'scheme31-source.json').write_text(json.dumps(manifest, ensure_ascii=False))
    rows.append({key: entry[key] for key in (
        'name', 'model_id', 'revision', 'tokenizer_mode',
        'selected_backends', 'reference_backends')}
        | {'source_dir': str(dest.resolve())})
(root / 'matrix.json').write_text(json.dumps(
    {'format': 'scheme31-tokenizer-matrix-v1', 'models': rows},
    ensure_ascii=False, indent=2))
PY
```

DeepSeek-V4.1-Flash 指定快照原本没有 `generation_config.json`。不要手工创建；独立模块会复用原生 `try_get_generation_config` 回退。有效 model/generation BOS/EOS/PAD 为0/1/2，tokenizer PAD为1，差异应保留。来源绑定中没有 generation 文件键表示该文件原本不存在，后续私自新增会被拒绝。

## 2 生成完整词表的随机小模型并验证

```sh
"$SCHEME31_PY" scripts/validate_scheme31_tokenizer_matrix.py \
  --matrix "$SCHEME31_FIX_ROOT/matrix.json" \
  --output "$SCHEME31_FIX_ROOT/run" --phase prepare
"$SCHEME31_PY" scripts/validate_scheme31_tokenizer_matrix.py \
  --matrix "$SCHEME31_FIX_ROOT/matrix.json" \
  --output "$SCHEME31_FIX_ROOT/run" --phase verify
"$SCHEME31_PY" scripts/validate_scheme31_tokenizer_masks.py \
  --runs-root "$SCHEME31_FIX_ROOT/run" \
  --model deepseek-v41-flash --model kimi-k26 --phase all
```

小模型的派生 generation 文件仅写入 `run/<model>/native-tiny/`，官方来源不改写。`matrix-preparation.json` 和 `native-tiny/TINY_MODEL_BUILD.json` 记录回退来源，`matrix-results.json` 记录HTTP对照。Kimi-K2.6 的 Guidance 仍为固定 vLLM 原生不支持；不计为混淆失败，也不增加桥接。

## 3 正式制品与服务启动

先按完整指南准备真实模型的 demo，再执行已有可信生成命令。DeepSeek 模式须保持 `deepseek_v41`，不能因为本地验证网络为 Llama 就改掉 tokenizer mode。

```sh
"$SCHEME31_PY" -m mixed_tokenizer.scheme31_prepare_startup \
  --demo /trusted/deepseek-v41-demo \
  --source-tokenizer /trusted/deepseek-v41-source \
  --output /trusted/deepseek-v41-export \
  --service-config /trusted/service.yaml \
  --env-file /trusted/service.env
```

在 `service.yaml` 中指定 `tokenizer-mode: deepseek_v41`，`structured-outputs-config.backend` 可选 `xgrammar`、`guidance` 或 `auto`。生成命令返回的 `READY.startup_manifest` 才是实际启动清单，文件名为 `startup-<摘要>.json`。将 `READY.model_directory` 对应的整个模型目录手工复制为云侧 `/cloud/export`，不复制 trusted 或 sources 目录。以下示例要求该目录只含本次导出的一份启动清单；若同时存放多个版本，应按 READY 指定的文件名明确选择。

```sh
SCHEME31_CLOUD_MANIFEST="$("$SCHEME31_PY" -c 'from pathlib import Path; paths=list(Path("/cloud/export").glob("startup-*.json")); assert len(paths)==1, "请按 READY 选择唯一启动清单"; print(paths[0])')"
vllm serve /cloud/deepseek-v41-model \
  --config /cloud/service.yaml \
  --enable-tokenizer-obfuscation \
  --tokenizer-obfuscation-artifacts "$SCHEME31_CLOUD_MANIFEST"
```

真实权重架构、硬件及 MTP 尚未因本轮随机小模型测试而验收。正式路径和文件位置以完整指南及生成命令输出为准。若升级触发已有软件身份检查，重新执行可信生成并替换对应启动配置；不要编辑摘要绕过检查。五个已有来源的角色及源绑定经本轮比较保持不变，但不能据此忽略软件版本绑定。

## 4 可信在线调用

完整请求继续使用统一 `TrustedNativeSession` 和原生 renderer。旧 `TrustedFrontend` 的两个聊天入口现在都接受平铺 ID 列表和含 `input_ids` 的 Mapping，包括 `BatchEncoding`；不要求调用者加 `return_dict=False`，不修改原生特殊 token 识别权限。

旧便捷入口仍只接受布尔 `enable_thinking` 模板参数。DeepSeek 的 `reasoning_effort`、`drop_thinking`、`thinking` 参数应走统一入口，不通过扩展旧白名单逐模型维护。统一入口本轮官方来源测试已覆盖这些参数。批次和 tensor 返回值仍不属于旧单输入入口合同，遇到时明确拒绝，不静默压平。
