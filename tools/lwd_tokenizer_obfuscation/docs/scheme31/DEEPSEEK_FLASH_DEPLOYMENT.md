# DeepSeek完整词表小模型验证操作

本节是集中式验证流程，不是DeepSeek原模型权重部署或性能测试。使用官方DeepSeek-V4-Flash的完整129280个ID，随机单层Llama模型只替代网络计算；原生与混淆两侧加载同一份权重。当前vLLM识别替代模型为Llama，因此原生侧必须明确传入deepseek_v4 tokenizer模式，不能让替代模型的auto选择改变原始消息编码方式。

保持132字节可动子集。π文件、源tokenizer和可信source manifest只保存在可信域；云侧导出目录保持现有公共制品与后端小配置结构。正式服务部署仍以 [完整部署指南](DEPLOYMENT_GUIDE.md)、[两后端装配](BACKEND_LIFECYCLE_DEPLOYMENT.md) 为主。

## 1 固定环境和官方资产

在prototype仓库根目录执行，使用与当前配对vLLM相同的Python环境。本机可先source artifacts/scheme31-env/activate.sh；其他机器按完整指南安装固定依赖并设置SCHEME31_PY。

```sh
source artifacts/scheme31-env/activate.sh
export SCHEME31_MODEL_TEST="$PWD/artifacts/deepseek-flash-model-test"
mkdir -p "$SCHEME31_MODEL_TEST/source-assets"
```

联网下载仅发生在可信准备阶段。固定仓库deepseek-ai/DeepSeek-V4-Flash，revision为60d8d70770c6776ff598c94bb586a859a38244f1；不下载原模型权重。若已具有相同版本文件，直接放入source-assets并核对摘要。

```sh
HF_HUB_OFFLINE=0 "$SCHEME31_PY" - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
root = Path(os.environ["SCHEME31_MODEL_TEST"])
snapshot_download(
    "deepseek-ai/DeepSeek-V4-Flash",
    revision="60d8d70770c6776ff598c94bb586a859a38244f1",
    allow_patterns=["tokenizer.json", "tokenizer_config.json", "config.json",
                    "generation_config.json", "LICENSE", "README.md"],
    local_dir=root / "source-assets",
)
PY
```

## 2 声明源配置和原生加载模式

此manifest绑定影响原生tokenizer解释的输入。遇到special_tokens_map.json、added_tokens.json、chat_template.jinja等原生辅助文件时也必须纳入，不能只绑定tokenizer.json。当前适配只接受直接文件，不支持引用子目录的versioned tokenizer或chat_templates目录；这属于部署适配限制，不是schema门禁。

```sh
"$SCHEME31_PY" - <<'PY'
import hashlib, json, os
from pathlib import Path
root = Path(os.environ["SCHEME31_MODEL_TEST"]) / "source-assets"
names = ["tokenizer.json", "tokenizer_config.json", "config.json",
         "generation_config.json"]
for name in ["special_tokens_map.json", "added_tokens.json", "chat_template.jinja",
             "vocab.json", "merges.txt", "tokenizer.model", "spiece.model",
             "sentencepiece.bpe.model"]:
    if (root / name).is_file():
        names.append(name)
names.extend(p.name for p in root.glob("tokenizer*.json") if p.name not in names)
spec = {
    "format": "scheme31-source-v1",
    "model_id": "deepseek-ai/DeepSeek-V4-Flash",
    "revision": "60d8d70770c6776ff598c94bb586a859a38244f1",
    "native_tokenizer_mode": "deepseek_v4",
    "files_sha256": {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in names},
}
(root / "scheme31-source.json").write_text(json.dumps(spec, ensure_ascii=False))
PY
```

模式来自真实服务的vLLM有效配置。本例使用当前vLLM对原DeepSeek架构的原生选择deepseek_v4；不按照文件名猜测，不使用官方preview encoding替换当前vLLM内置编码器。manifest不是来源认证服务，操作者仍需确保下载源与固定revision正确。

## 3 构造相同完整词表的随机小模型

以下命令只分配约33MB权重，保留129280宽度。生成目录必须不存在，以免覆盖既有测试证据。复制的三个官方文件保持原字节；不新增聊天模板，不替换词表。

```sh
"$SCHEME31_PY" - <<'PY'
import os, shutil, torch
from pathlib import Path
from transformers import LlamaConfig, LlamaForCausalLM
root = Path(os.environ["SCHEME31_MODEL_TEST"])
dest = root / "native-tiny"
if dest.exists():
    raise FileExistsError(dest)
config = LlamaConfig(vocab_size=129280, hidden_size=32, intermediate_size=64,
                     num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
                     head_dim=32, max_position_embeddings=512,
                     bos_token_id=0, eos_token_id=1, tie_word_embeddings=False)
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(20261120)
    model = LlamaForCausalLM(config).float()
model.save_pretrained(dest, safe_serialization=True)
for name in ["tokenizer.json", "tokenizer_config.json", "generation_config.json"]:
    shutil.copyfile(root / "source-assets" / name, dest / name)
PY
```

固定seed不是跨库版本权重字节相同的承诺；验证入口会检查两侧实际safetensors摘要和embedding/head维度。

## 4 生成混淆测试制品

```sh
"$SCHEME31_PY" scripts/prepare_model_tokenizer_fixture.py \
  --source-dir "$SCHEME31_MODEL_TEST/source-assets" \
  --native-model "$SCHEME31_MODEL_TEST/native-tiny" \
  --output "$SCHEME31_MODEL_TEST/demo"
```

输出包含tokenizer-build/runtime、tokenizer-build/trusted、service/tokenizer、service/model，以及Guidance分词制品。新的随机π固定尖括号，仅使用132字节子集。不要把整个demo目录当云包；trusted目录及源文件仅限可信域。

## 5 准备并运行双后端原生对照

```sh
"$SCHEME31_PY" scripts/validate_scheme31_model_tokenizer.py \
  --phase prepare \
  --source-dir "$SCHEME31_MODEL_TEST/source-assets" \
  --native-model "$SCHEME31_MODEL_TEST/native-tiny" \
  --demo "$SCHEME31_MODEL_TEST/demo" \
  --tokenizer-mode deepseek_v4 \
  --output "$SCHEME31_MODEL_TEST/http"

"$SCHEME31_PY" scripts/validate_scheme31_model_tokenizer.py \
  --phase verify --output "$SCHEME31_MODEL_TEST/http"
```

prepare按现有统一准备程序产生两个后端的清单。verify顺序启动XGrammar原生、XGrammar混淆、Guidance原生、Guidance混淆四个CPU HTTP服务，运行后停止。普通请求、约束请求和缓存复用分别比较prompt ID、输出ID、还原文本、finish_reason（包含stop字符串触发用例）；普通请求检查不初始化文法后端。

查看http/results.json。PASS表示实际对照成功；两侧HTTP拒绝单列BOTH_HTTP_REJECTED，不记作成功生成。不要在验证期间修改代码或制品；需要修改时使用新结果目录重新执行。

## 6 可信在线入口与独立回归

正式调用仍使用TrustedInferenceClient.from_startup或TrustedNativeSession统一入口。新source模式的TrustedFrontend若被直接实例化，必须传入expected_source_files=runtime.source_files_sha256，防止另一份合法source与当前混淆词表混用。原native_session可以显式指定source_tokenizer为官方source目录，替代模型目录不应冒充官方source配置。

```sh
MIXED_DEEPSEEK_TEST_ROOT="$SCHEME31_MODEL_TEST" \
  "$SCHEME31_PY" -m unittest discover -s tests \
  -p test_scheme31_model_sources.py -v
```

本轮未把其他模型的远程自定义代码、任意tokenizer算法、真实DeepSeek网络、MTP、多模态或全部reasoning/tool parser组合纳入验收。新增模型应先复用原生加载流程，确认实际算子满足当前能力，再做完整词表对照。
