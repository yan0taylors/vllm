# Guidance 1.7.6 实验操作补充

本轮 Guidance 正确性增补见[最新设计或操作说明](GUIDANCE_CORRECTNESS_DEPLOYMENT.md)。当前采用保留 `<`、`>` 的132字节可动子集，新增独立分词规则制品及Unicode/format语义改写；保持两后端公共制品与原生单后端生命周期，不改后端核心，待检查、未commit。下文旧实验结果保留其历史口径。

本轮为方案3.1实验工作树，尚未commit。默认forcing、部分Unicode类和URI格式已有实际位图反例，不应将本说明当作生产一致性验收。XGrammar已发布打结点见[XGRAMMAR_CHECKPOINT.json](XGRAMMAR_CHECKPOINT.json)。

## 1 准备运行环境

先按[完整部署指南](DEPLOYMENT_GUIDE.md)完成Python/vLLM环境、原模型资产、原生小模型和T05混淆基础制品。保留已设置的`SCHEME31_PY`、`SCHEME31_BASE`、`SCHEME31_SOURCE`、`SCHEME31_NATIVE_MODEL`、`SCHEME31_RUN`变量。所有命令在prototype仓库根目录执行，使用配对的vLLM工作树。

```sh
"$SCHEME31_PY" -c 'from importlib.metadata import version; assert version("llguidance") == "1.7.6"; print(version("llguidance"))'
```

如环境缺少依赖，用已有uv环境工具安装固定版本：`uv pip install --python "$SCHEME31_PY" 'llguidance==1.7.6'`。不升级其他已固定依赖。vLLM增量补丁`patches/vllm-0.32.0-scheme31-guidance.patch`基于XGrammar打结commit `45f5d321c3c576599f0e2cade9168c40531d4a00`，只增加6行backend hook；已在本轮配对工作树存在，勿重复应用。

## 2 在可信侧生成Guidance制品

继续使用原134映射，不更换π、不把π放入云侧目录。T05当前模型控制路线要求尖括号固定。以下示例与原小模型演示一致；正式模型需替换model/dtype等实际配置并重新准备对应依赖制品。

```sh
"$SCHEME31_PY" -m mixed_tokenizer.scheme31_prepare_startup \
  --demo "$SCHEME31_BASE" \
  --source-tokenizer "$SCHEME31_SOURCE" \
  --output "$SCHEME31_RUN/guidance-catalog" \
  --model "$SCHEME31_NATIVE_MODEL" \
  --dtype float32 --max-model-len 512 \
  --structured-outputs-config '{"backend":"guidance"}'
```

程序输出模型目录下的`startup-*.json`路径。将其记为`GUIDANCE_MANIFEST`。同一模型tokenizer共享存储，Guidance小配置放在该模型目录下；debug开关、端口、普通调度参数不写入Guidance制品身份。也可按既有指南使用`--service-config`和`--env-file`，后接显式参数覆盖；实际生效backend必须为guidance。

将输出模型目录完整手工复制到云侧，保持内部相对路径。仅复制公开制品目录；不要复制原始tokenizer、可信映射注册目录或`byte_permutation.json`。重新指向云侧的`GUIDANCE_MANIFEST`。

## 3 启动云侧实验服务

```sh
"$SCHEME31_PY" -m vllm.entrypoints.openai.api_server \
  --model "$SCHEME31_BASE/service/model" \
  --served-model-name mixed-tiny --host 127.0.0.1 --port 8127 \
  --dtype float32 --max-model-len 512 --max-num-seqs 4 \
  --max-num-batched-tokens 512 --enforce-eager \
  --enable-tokenizer-obfuscation \
  --tokenizer-obfuscation-artifacts "$GUIDANCE_MANIFEST" \
  --structured-outputs-config '{"backend":"guidance"}'
```

服务根据制品自动加载混淆tokenizer及输出视图。普通请求不创建LLTokenizer/Matcher；首个约束请求按原生Guidance初始化LLTokenizer，后续请求复用该对象、各自创建Matcher。后端、相关布尔选项或软件版本错配时会给出重制提示并停止启动。

Guidance使用自己的LLTokenizer，不存在XGrammar那四个TI字段。当前接口只校对公开词表宽度/EOS及固定配置绑定。`--tokenizer-obfuscation-debug-ti-validation`仍属于XGrammar TI诊断，不能将它视为Guidance全词表检验；Guidance全词表A/B核验由开发脚本完成。

## 4 可信客户端与debug

```python
from pathlib import Path
from mixed_tokenizer.client import TrustedInferenceClient

client = TrustedInferenceClient.from_startup(
    Path(source_dir), Path(trusted_manifest), Path(trusted_mapping_root),
    "http://127.0.0.1:8127", enable_constraints=True,
    debug_ab_validation=False,
)
rewritten = client.constraint_registrar.register(
    "json", {"type": "integer", "minimum": 0, "maximum": 128, "multipleOf": 8}
)
```

`trusted_manifest`为可信侧同一制品的manifest，`trusted_mapping_root`沿用原部署指南中按profile查找π的可信目录。发送/还原过程继续使用已有client接口。普通请求可令`enable_constraints=False`，即使服务支持Guidance也不初始化约束改写器。

仅开发诊断需要时，将`debug_ab_validation=True`。它在可信进程建立A/B tokenizer，沿3条最多32 token的确定性路径比较完整mask；同一配置内使用128项本地LRU。检测到真实差异或编译错误时报警、拒绝本次转发。通过只能表示有限探针未发现反例，不能当作证书或全前缀证明。切换开关不生成或改写制品，不需要云侧同步开关。

## 5 重跑覆盖与HTTP

```sh
"$SCHEME31_PY" -m unittest discover -s tests -p 'test_scheme31_guidance*.py' -v
"$SCHEME31_PY" scripts/verify_scheme31_guidance.py --help
"$SCHEME31_PY" scripts/validate_scheme31_guidance_online.py --help
```

270例实际调用命令、完整54类表与反例详见[覆盖记录](GUIDANCE_COVERAGE.md)。HTTP脚本需要`--demo`、`--source-dir`、`--native-model`、新的`--output`；它自动拉起并关闭两个CPU服务，需允许监听本地端口。报告会保留默认forcing的实际ID差异，不应把“脚本跑完”解读为全部业务一致。

本轮没有评估请求新增300ms、正式TTFT、吞吐或真实MTP性能。已发布XGrammar版本的性能数字不能直接移作Guidance结论。
