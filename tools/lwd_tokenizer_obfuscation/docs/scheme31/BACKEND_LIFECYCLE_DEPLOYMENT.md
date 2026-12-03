# 方案3.1后端制品复用与首次选择操作指南

本轮 Guidance 正确性增补见[最新设计或操作说明](GUIDANCE_CORRECTNESS_DEPLOYMENT.md)。当前采用保留 `<`、`>` 的132字节可动子集，新增独立分词规则制品及Unicode/format语义改写；保持两后端公共制品与原生单后端生命周期，不改后端核心，待检查、未commit。下文旧实验结果保留其历史口径。

本说明适用于本轮尚未commit的方案3.1配对工作树。它在既有集中式部署之上增加公共制品复用、显式后端加载和auto首次选择；不修复Guidance已知forcing、Unicode和URI位图差异。选择Guidance的命令用于实验检查，不能据此认为已通过生产一致性验收。

## 一 准备已有基础资产

先按[完整部署指南](DEPLOYMENT_GUIDE.md)第1至第3节完成运行环境、原tokenizer、原生小模型、基础混淆制品以及服务YAML/环境文件。不需要为每种后端重新生成π或基础tokenizer。以下命令在prototype仓库根目录执行：

```sh
source artifacts/scheme31-env/activate.sh
export SCHEME31_SOURCE="$SCHEME31_PROTO/../../report/work/obfuscated_s1/evidence"
export SCHEME31_BASE="$SCHEME31_PROTO/artifacts/t05f-guide/base"
export SCHEME31_NATIVE_MODEL="$SCHEME31_PROTO/artifacts/t05f-guide/native-model"
export SCHEME31_LIFECYCLE_RUN="$SCHEME31_PROTO/artifacts/backend-lifecycle-guide"
export SCHEME31_LIFECYCLE_CATALOG="$SCHEME31_LIFECYCLE_RUN/catalog"
mkdir -p "$SCHEME31_LIFECYCLE_RUN"

"$SCHEME31_PY" -B - <<'PY'
from importlib.metadata import version
for package, expected in [('xgrammar', '0.2.8'), ('llguidance', '1.7.6')]:
    actual = version(package)
    if actual != expected:
        raise SystemExit(f'{package}: expected {expected}, got {actual}')
    print(package, actual)
PY
```

如果原指南资产使用其他路径，只修改上述变量指向已经验证的基础目录。后续命令不覆盖原模型，也不重制π。auto离线生成需要两个候选后端依赖；云侧auto启动阶段尚未选择时，不检查这两个候选后端的版本或打开其小配置。

两条代码分支仍为`demo/scheme3.1`与`demo/scheme3.1-structured-output`，本轮增量需要两端配套代码，不能只更新prototype。已发布配对仍见[PAIRINGS.json](PAIRINGS.json)；当前工作树尚未发布为新功能配对。

本轮vLLM改动由`patches/vllm-0.32.0-scheme31-backend-lifecycle.patch`承载，基于T05f `45f5d321c3c576599f0e2cade9168c40531d4a00`，3文件增加72行；它与上一轮6行的`patches/vllm-0.32.0-scheme31-guidance.patch`分别修改不同文件，可叠加。两份补丁反向检查均通过。当前配对工作树已包含补丁，不要重复应用；只拿已发布远端HEAD而没有本轮未提交增量，不能复现本说明的新生命周期。

## 二 在同一模型目录准备三种模式

下面依次准备显式XGrammar、显式Guidance和auto。三种模式都使用同一基础制品、同一输出catalog，因此公共tokenizer与公共控制资产按内容共享。只生成一个服务模式时，可只运行循环中对应的一项。

```sh
for SCHEME31_MODE in xgrammar guidance auto; do
  "$SCHEME31_PY" -B -m mixed_tokenizer.scheme31_prepare_startup \
    --demo "$SCHEME31_BASE" \
    --source-tokenizer "$SCHEME31_SOURCE" \
    --output "$SCHEME31_LIFECYCLE_CATALOG" \
    --model "$SCHEME31_NATIVE_MODEL" \
    --dtype float32 --max-model-len 512 \
    --structured-outputs-config "{\"backend\":\"$SCHEME31_MODE\"}" \
    > "$SCHEME31_LIFECYCLE_RUN/prepare-$SCHEME31_MODE.log" 2>&1
done
```

也可沿用既有`--service-config`和`--env-file`代替这里的模型及环境参数；显式参数按原规则覆盖配置文件。新版准备程序省略backend时等价于auto，生成两份候选小配置。原生默认auto的“能力可用”不意味着未启用混淆的服务也必须进入混淆流程。

提取准备结果，避免手工抄写摘要文件名：

```sh
"$SCHEME31_PY" -B - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['SCHEME31_LIFECYCLE_RUN'])
for mode in ('xgrammar', 'guidance', 'auto'):
    text = (root / f'prepare-{mode}.log').read_text()
    matches = []
    for pos, char in enumerate(text):
        if char != '{':
            continue
        try:
            value, _ = json.JSONDecoder().raw_decode(text[pos:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get('status') == 'READY' and 'startup_manifest' in value:
            matches.append(value)
    if len(matches) != 1:
        raise SystemExit(f'{mode}: 请检查准备日志，READY记录必须唯一')
    result = matches[0]
    (root / f'{mode}-manifest.path').write_text(result['startup_manifest'])
    (root / f'{mode}-trusted-root.path').write_text(result['trusted_online_root'])
    manifest = json.loads(Path(result['startup_manifest']).read_text())
    index = manifest['constraint_backends']
    print(mode, result['startup_manifest'])
    print('candidate backends:', sorted(index['backends']))
PY

export SCHEME31_AUTO_MANIFEST="$(cat "$SCHEME31_LIFECYCLE_RUN/auto-manifest.path")"
export SCHEME31_XG_MANIFEST="$(cat "$SCHEME31_LIFECYCLE_RUN/xgrammar-manifest.path")"
export SCHEME31_GUIDANCE_MANIFEST="$(cat "$SCHEME31_LIFECYCLE_RUN/guidance-manifest.path")"
export SCHEME31_TRUSTED_ROOT="$(cat "$SCHEME31_LIFECYCLE_RUN/auto-trusted-root.path")"
```

期望显式模式的候选集合只有对应后端，auto包含XGrammar和Guidance。清单中的`constraint_backends`保存模式、候选配置相对路径/摘要及相关选项和软件绑定；它不是schema注册表。不要手工修改索引或复制私有π到公开目录。

本轮同一catalog真实生成样例中，三模式引用同一个21,852,519字节tokenizer文件，约21.85 MB；XGrammar和Guidance小配置分别680、477字节；对应显式XGrammar、显式Guidance和auto清单分别4,632、4,442、6,203字节。操作者可用文件路径和摘要核对共享，不要求自己的模型制品达到相同大小；这些是当前样例，不是大小上限。

## 三 手工传输公开制品

把准备输出的模型目录完整复制到云侧，保持其内部相对路径；模型目录由READY记录中的`model_directory`给出。复制同目录多个清单时，共享的公共文件只传一次。云侧启动参数改为复制后的清单路径。

仅传输公开制品目录。`trusted_online_root`、`byte_permutation.json`、原tokenizer和可信原生模型资产保留在可信域。可信在线进程继续用本地原清单与可信索引定位π；云侧不需要π。

## 四 启动auto服务

在云侧终端A设置本机混淆模型和清单路径，然后启动：

```sh
"$SCHEME31_PY" -B -m vllm.entrypoints.openai.api_server \
  --model "$SCHEME31_BASE/service/model" \
  --served-model-name mixed-tiny --host 127.0.0.1 --port 8127 \
  --dtype float32 --max-model-len 512 --max-num-seqs 4 \
  --max-num-batched-tokens 512 --enforce-eager \
  --enable-tokenizer-obfuscation \
  --tokenizer-obfuscation-artifacts "$SCHEME31_AUTO_MANIFEST" \
  --structured-outputs-config '{"backend":"auto"}'
```

启动时加载公共制品、输出视图与索引，暂不加载候选后端小配置，不构造文法运行对象。普通请求不选择后端。首次约束由可信会话在原schema上执行原生选择；云侧按附带路由选择同一后端。

如果只需要确定的后端，将上述清单和最后一项同时改为以下一组：

| 启动模式 | 清单变量 | structured outputs配置 |
|---|---|---|
| 显式XGrammar | `SCHEME31_XG_MANIFEST` | `{"backend":"xgrammar"}` |
| 显式Guidance | `SCHEME31_GUIDANCE_MANIFEST` | `{"backend":"guidance"}` |

显式模式启动时加载并核对选中后端小配置，不加载另一后端。原生TI/LLTokenizer/Compiler实例仍按首次约束需要建立。清单与启动模式必须匹配；配置变化应回可信域重制对应小配置及清单。

若完全不启用混淆，使用原模型和原生tokenizer，去掉混淆使能和制品参数，继续走原生vLLM流程；不要把混淆模型目录当作原生tokenizer资产。

## 五 可信客户端发送请求

可信会话必须与所选清单、原tokenizer和私有π绑定；不得自行从另一会话复制路由字段。继续使用统一加载入口：

```python
from pathlib import Path
from mixed_tokenizer.client import TrustedInferenceClient

client = TrustedInferenceClient.from_startup(
    Path(source_dir),
    Path(trusted_manifest),
    Path(trusted_mapping_root),
    "http://127.0.0.1:8127",
    enable_constraints=True,
    debug_ab_validation=False,
)
```

`source_dir`是可信原tokenizer目录，`trusted_manifest`为auto或显式模式的本地清单，`trusted_mapping_root`为对应READY结果中的可信索引根。沿用[完整部署指南](DEPLOYMENT_GUIDE.md)中的client请求方法提交原prompt、原schema；客户端负责模板、混淆与还原，不手工编辑`vllm_xargs`。

可信侧首次选择候选时核对对应配置摘要、后端软件和选项，之后复用handler，不重复扫描。可信改写程序升级也可能要求重制该后端小配置；不能只确认云侧版本正确便跳过可信侧的软件绑定。auto启动仍不预读两个候选配置。

auto会话首次约束选择XGrammar的简单例子为`{"type":"string","enum":["apply","skip"]}`。首次选择Guidance的例子为`{"type":"integer","minimum":0,"maximum":128,"multipleOf":8}`。要分别验证这两种“首次选择”，必须使用两个独立服务生命周期，每次重启服务并新建对应可信会话。不能在已经选定XGrammar的服务上发第二种请求来验证自动切换。

后续schema继续使用已选后端原生验证及编译。相同schema可命中原生缓存，新schema也可以编译；本轮不增加已证明范围白名单。Guidance样本仍可能触发已记录的真实位图差异，默认不做双路诊断；需要开发检查时开启`debug_ab_validation=True`，该开关不重制制品，也不要求云侧同步。

## 六 冲突和失败的处理

同一可信会话首次原生验证、改写或debug失败，不固定后端；之后可以重新提交合法首请求。`register`成功后会话即固定，即使网络发送失败也不会自动改选。云侧原生schema编译失败按原生机制失败该请求，不销毁已经初始化的后端。

多个客户端同时选择不同后端时，EngineCore第一个有效绑定确定服务后端，其他后端路由被拒绝。不要把被拒请求中的混淆schema直接改标签重发；应使可信会话与实际服务后端一致，必要时显式配置并重启服务。本轮没有多后端池或在线切换功能。

若原生auto选择Outlines，本轮会明确报告尚无该后端的混淆适配器，不改为Guidance。若选中小配置摘要、profile、映射承诺或软件版本不一致，按错误提示回可信域重制并手工替换；不能通过关闭身份校验规避。

错误提示会区分阶段：显式模式在启动发现错配，停止该次启动；auto在首个约束请求加载时发现错配，拒绝该请求，服务进程仍运行。后者不会误报“服务启动终止”。诊断列出选中后端、小配置路径、具体不一致字段与可信侧重制命令。修复制品后重新启动对应服务生命周期，不在运行中覆盖已加载制品以尝试切换后端。

## 七 检查结果

设计、不变量、首次失败锁定规则与S3用例见[生命周期设计](BACKEND_LIFECYCLE_DESIGN.md)。实际执行的命令、测试计数、制品复用、首次选择HTTP和限制以本轮结果文件为准；本指南命令不能替代测试证据。

普通请求不触发文法的结论，需要检查本轮初始化计数及HTTP证据。首次选择新增延迟应独立测量，不沿用旧XGrammar的300ms结论。正式27B、910B3、真实MTP和边云吞吐仍不在本轮操作验收范围。
