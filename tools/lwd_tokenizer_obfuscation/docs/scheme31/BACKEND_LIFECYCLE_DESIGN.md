# 方案3.1后端制品复用与运行生命周期设计

本轮将公共制品与约束后端制品分离，支持显式选择XGrammar或Guidance，并增加首次约束请求的可信侧自动选择。公共tokenizer、输出视图、模板和多模态控制资产不因后端名称变化而重复制备。一个EngineCore生命周期仍只使用一个约束后端；本轮不实现请求间切换后端。

本文为本轮设计、有限一致性论证与测试规格。实现和实际执行结果以本轮结果记录为准，未执行的规格不能视为通过。当前仍在方案3.1配对工作树，未经用户确认不commit、不推送；已发布XGrammar阶段节点保持不变。

## 一 范围与原生机制

原生vLLM的`auto`包含两个不同的过程。`SamplingParams._validate_structured_outputs`根据本次约束选择`_backend`：优先XGrammar；特定Tekken Lark直接选择Guidance；XGrammar不接受时按原生条件选择Guidance或Outlines。显式指定后端时不回退。

但是，固定版本的`StructuredOutputManager.grammar_init`只在`self.backend is None`时创建后端，后续`_create_grammar`继续使用同一个对象。它不是多后端实例池。因此不能将请求校验层的自动选择说成运行时支持任意后端切换。本轮保留单后端生命周期，补齐可信改写后端与云侧实际使用后端之间的必要绑定。

本轮后续请求复用原生后端实例、原生编译与缓存、每请求Matcher以及原生错误处理。新schema、缓存未命中、尚未理论证明都不构成新增拒绝条件。Guidance默认forcing、Unicode集合和URI反例不在本轮修复范围；本轮证明的是后端选择和制品装配对应，不是这些反例已经消失。

原生依据为项目固定版本：`vllm/sampling_params.py`中的`_validate_structured_outputs`，`vllm/v1/engine/input_processor.py`中的`params.verify`，以及`vllm/v1/structured_output/__init__.py`中的`grammar_init`和`_create_grammar`。

## 二 制品分层与目录

| 层级 | 内容 | 身份由什么决定 | 何时加载 |
|---|---|---|---|
| 公共制品 | 混淆tokenizer、输出视图所需数据、模板及已选reasoner/MM控制资产、profile与映射承诺 | 对应模型与tokenizer资产、π绑定、实际控制配置及公共解释依赖 | 服务或可信会话启动 |
| 后端索引 | 模式、候选后端、小配置相对路径及摘要、后端选项和软件绑定、可信选择所需配置 | 索引内容；不将后端变化重新灌入公共制品身份 | 服务或可信会话启动，只读取索引 |
| XGrammar小配置 | 已有编译选项、词表宽度/控制ID、XGrammar版本及解释依赖 | XGrammar实际使用的配置 | 云侧显式模式在启动；可信侧及auto在首次选中XGrammar |
| Guidance小配置 | Guidance布尔选项、词表宽度/控制ID、llguidance版本及解释依赖 | Guidance实际使用的配置 | 云侧显式模式在启动；可信侧及auto在首次选中Guidance |
| 运行时对象 | TI或LLTokenizer、原生Compiler/后端缓存、Matcher | 已选后端和其绑定；不是新发布制品 | 按原生首次约束初始化，Matcher按请求创建 |

后端索引合同如下。路径相对模型目录；π文件不在该目录，也不在索引中。

```json
{
  "constraint_backends": {
    "mode": "auto",
    "selection_config": {"backend": "auto"},
    "model_is_diffusion": false,
    "native_tokenizer_options": {
      "tokenizer_mode": "auto",
      "trust_remote_code": false,
      "revision": null
    },
    "backends": {
      "xgrammar": {
        "config": "grammar/configs/<xgrammar-config-digest>.json",
        "sha256": "<config digest>",
        "options": {},
        "software": {}
      },
      "guidance": {
        "config": "grammar/configs/<guidance-config-digest>.json",
        "sha256": "<config digest>",
        "options": {},
        "software": {}
      }
    }
  }
}
```

上述JSON只展示结构，`options`、`software`与`selection_config`的实际字段由准备程序按固定版本生成，不由操作者手填。`selection_config`保存原生选择实际需要的选项；`model_is_diffusion`使可信选择保留原生扩散模型限制。`native_tokenizer_options`绑定`tokenizer_mode`、`trust_remote_code`、`revision`三个原生加载输入，revision来自`tokenizer_revision`或空值；可信会话优先复用已绑定的原tokenizer，否则按这些输入加载。不能强制改用默认auto加载，因为Tekken/非Tekken等类别参与原生后端选择。调试开关、端口、请求schema和本地诊断缓存不进入制品唯一性。

按模型组织文件。相同公共内容只存一份；显式XGrammar、显式Guidance和auto清单可以引用同一公共对象。只改变XGrammar缓存选项时，重新生成受影响的小配置及引用它的清单，不能重新复制相同tokenizer。auto必须事先准备两个候选小配置，不能在可信在线处理请求时写制品再要求云侧加载。

新版准备程序默认的`backend=auto`即生成两个候选小配置，也可显式传入`--structured-outputs-config '{"backend":"auto"}'`。这表示离线制品具有候选能力，不表示云侧已经选择后端，也不改变“原生默认auto本身不强制启用混淆”的规则。旧`capabilities.structured_outputs`仍表达显式配置的功能意图；新`constraint_backends`独立表达已准备的可用后端。显式XGrammar或Guidance只准备所选候选。

当前真实制品样例在同一catalog内生成三种模式，得到下表。三个清单引用同一个混淆tokenizer文件；这些数字只代表本次固定模型/profile和选项，不是格式或任意模型的理论上限。

| 对象 | 实测字节数 | 复用关系 |
|---|---:|---|
| 混淆tokenizer | 21,852,519 | 约21.85 MB，三模式引用同一文件 |
| XGrammar小配置 | 680 | 显式XGrammar与auto引用相同内容 |
| Guidance小配置 | 477 | 显式Guidance与auto引用相同内容 |
| 显式XGrammar清单 | 4,632 | 仅引用XGrammar候选 |
| 显式Guidance清单 | 4,442 | 仅引用Guidance候选 |
| auto清单 | 6,203 | 引用两个候选；不复制tokenizer |

## 三 集中式与未来跨机器流程

离线可信程序读取最终生效配置，生成或复用公共制品和候选小配置，输出清单。制品跨机器复制仍由人执行；复制公开模型目录，不复制原tokenizer和私有π。可信在线程序通过清单绑定从私有索引找到π。

显式模式在服务启动时加载并检查选中后端的小配置及软件版本。不加载另一后端配置，也不要求另一后端通过版本绑定。这里的“加载”指制品和绑定检查；TI、LLTokenizer、Compiler等原生执行对象仍在首次约束时按原生路径初始化。

auto模式启动只验证公共制品和后端索引。它不打开候选后端的小配置，不检查候选后端软件版本，也不构造TI、LLTokenizer或文法编译器。普通请求经过输入混淆、分词、模型和输出还原，不触发选择、schema改写或文法处理。

可信侧首次选中候选时同样必须检查该小配置摘要、选中后端的`software`与`options`，通过后才创建/缓存改写器。仅校验配置文件摘要不够：可信程序中的后端语义改写代码可能独立升级，云侧对自己软件的检查不能发现可信侧版本不同。这个检查每个成功加载的handler生命周期执行一次，后续复用不重复扫描；auto启动不因此提前核查未选后端。

首次约束请求的逻辑为：

```text
可信会话
  原始约束与原生tokenizer
    → 调用固定版本原生backend选择及验证
    → 确认该backend存在本轮适配器
    → 按需加载对应小配置并核对版本与绑定
    → 用该backend的语义改写器改写约束
    → 可选本地A/B诊断
    → 固定本会话backend并附带路由绑定

云侧API进程
  混淆请求与路由绑定
    → 核对公共身份与索引
    → 按需加载选中小配置并执行绑定检查
    → 用指定backend执行原生请求验证
    → 交给EngineCore

EngineCore
  第一个有效绑定确定唯一backend
    → 原生backend初始化及约束编译
    → 原生缓存、Matcher、位图与采样
  后续请求
    → 核对route与已有backend一致
    → 继续原生编译或缓存命中及独立Matcher
```

API进程中的路由读取只做字段、公共身份和索引检查；后续原生请求校验通过后才固定该API进程的后端。首次小配置加载后原生验证失败时，撤销临时环境绑定，不把失败候选标为已选。各API进程的选择仍由EngineCore实际后端再次核对；进程本地成功不等于获得全服务选择权。

本轮集中式部署使用同样的逻辑边界。未来边云拆分时，仅将可信会话移到边侧；请求中无需携带原schema、π或A/B证书。后端路由不是新的编译产物传输流程。

## 四 路由接口

请求使用原生可接受的平面`vllm_xargs`字段，不扩展OpenAI协议结构：

```json
{
  "vllm_xargs": {
    "scheme31_backend": "guidance",
    "scheme31_profile_id": "<profile>",
    "scheme31_artifact_digest": "<common artifact digest>",
    "scheme31_permutation_commitment": "<mapping commitment>"
  }
}
```

这四个值表达“该混淆约束由哪个已装配后端语义改写器、在什么公共身份下生成”。它们不是验收证书，不包含π，不证明schema本身的一致性。云侧不能在核对后再根据混淆schema执行`auto`另选后端。

`SamplingParams.structured_outputs._backend`是原生内部字段，原生禁止用户任意指定请求级后端；本方案不要求用户填写它。云侧hook在验证可信路由与服务配置后，按内部接口使原生校验和后续编译使用一致后端。普通请求不应只因存在公共混淆服务而添加文法路由或加载文法制品。

`profile_id`、制品摘要、映射承诺或实际后端不匹配时必须拒绝。这个拒绝防止把一种字节/文法语义交给另一种执行环境，不是“尚未证明”的schema能力门禁。

### 实现模块与接口

| 模块 | 本轮职责 | 不改时的具体问题 |
|---|---|---|
| `scheme31_backend_artifacts.py` | `prepare_backend_inputs`生成候选配置，`export_backend_inputs`导出小配置及索引；`backend_options`只读取选中后端参数 | 后端变化混入公共制品身份，或者auto没有可延迟加载的明确候选 |
| `scheme31_prepare_startup.py`与`scheme31_startup_catalog.py` | 保留原生auto配置；公共文件按内容复用；候选配置独立摘要与路径 | 旧路径提前将auto固定XGrammar，Guidance原生能力不能被首次选择 |
| `scheme31_startup_identity.py` | 公共解释依赖与`backend_software_identity`分层 | 未选择Guidance也可能因其版本变化使普通服务启动失败 |
| `scheme31_startup.py` | 新清单公共验证、显式小配置激活、auto仅建立索引 | 启动扫描全部后端配置与依赖，失去按需加载边界 |
| `scheme31_backend_router.py` | `TrustedBackendRouter.register`对原schema执行原生选择/固定后端验证；首次handler加载核对配置摘要、后端软件和选项，随后改写；`merge_backend_route`合并四个路由字段 | 云侧重新auto可能另选；仅核对文件摘要无法发现可信改写代码已升级；并发首请求可能产生不同路由 |
| `client.py`与`scheme31_native_session.py` | 统一可信入口使用router；文本与原生模板/工具接入均转发绑定 | 直接HTTP路径正常但tools或NativeSession遗漏路由，实际编译对象不明确 |
| `scheme31_backend_route.py` | `validate_native_request`包装原生验证；`prepare_engine_backend`及`confirm_engine_backend`核对EngineCore实际后端 | API进程选择不等于EngineCore实际后端，跨客户端冲突可能进入错误编译器 |
| `service_guard.py` | 只核对路由字段、身份及原生约束入口类型，不新增schema语义白名单 | 请求结构检查可能提前拒绝证明外schema，误把门禁结果当作编译不一致 |
| vLLM `sampling_params.py`与轻量bridge | 原生验证函数体保留，由hook提供已绑定的具体backend配置 | 原生auto覆盖可信选择，或普通未启用服务被改变 |
| vLLM `v1/structured_output/__init__.py` | 原生构造前后增加绑定核对；保留单实例、原生编译缓存和Matcher路径 | 第二个请求的元数据可能与首次建立的后端不同，原生manager却仍复用第一次的实例 |

这些接口只负责制品与后端装配，不替换XGrammar或Guidance核心编译器。具体增删行数应从本轮最终源码diff记录，不能沿用上一轮“只增加Guidance backend hook六行”的统计。

本轮vLLM生命周期补丁为`patches/vllm-0.32.0-scheme31-backend-lifecycle.patch`，基于T05f的vLLM功能commit `45f5d321c3c576599f0e2cade9168c40531d4a00`，共3个文件增加72行、删除0行：`sampling_params.py`增加20行、`utils/tokenizer_obfuscation.py`增加38行、`v1/structured_output/__init__.py`增加14行。上一轮`vllm-0.32.0-scheme31-guidance.patch`另外增加`backend_guidance.py`的6行。两份补丁不改同一文件，可叠加；各自反向应用检查均通过。当前工作树已包含两者，不要再次应用。

实际服务从启动Namespace构造EngineArgs时会丢弃未声明的临时属性。实现因此从已绑定manifest中的`constraint_backends`重新识别新生命周期，不能只依赖`_scheme31_backend_catalog`临时标记；否则真实服务可能误走旧的启动身份规则，虽然离线准备或直接调用单元测试已成功，正式启动仍报错。

## 五 生命周期与失败边界

可信会话使用进程内互斥保护首次选择，避免同一会话两个首次请求分别选择不同后端。首次选择、原生验证、加载改写器、改写及可选debug全部成功后才记录选中后端。`register`成功即视为本会话选定，不等待HTTP成功；网络失败或之后云侧编译失败不自动撤销可信选择。

首次原生验证成功后，候选改写器可能已创建，但随后改写或debug失败；此时会话仍未选定。已经创建的失败候选对象可留在可信进程缓存，下一次仍按原生auto选择。承诺的是最多一个成功选定并对外使用的后端，不是失败尝试绝不会分配任何候选对象。

后续请求使用已选后端的原生验证及改写器。它可以是全新schema，不需要命中既有缓存，也不需要在已证明集合内；由选中后端的原生规则决定是否合法。若希望用另一后端，需要新的服务生命周期和匹配配置，不能在当前EngineCore中重置后端。

| 失败位置 | 未选择的可信会话是否选定 | 云侧处理原则 |
|---|---|---|
| 首次原schema原生验证失败 | 否 | 请求未发送，不初始化云侧后端 |
| 原生auto选中Outlines但本轮无适配器 | 否 | 明确“不支持所选后端”，不换成Guidance或XGrammar |
| 首次小配置加载、改写或debug失败 | 否 | 不转发，不生成在线制品或证书 |
| register成功后网络发送失败 | 是 | 若请求未到EngineCore，EngineCore仍可能未选择；客户端不能据此擅自切换 |
| API进程路由绑定或原生验证失败 | 可信会话已选 | 不进入EngineCore；API是否已缓存配置不等于EngineCore已选定 |
| EngineCore后端已初始化，随后schema编译失败 | 是 | 按原生流程失败该请求；保留已初始化后端及其生命周期 |
| 后续请求路由指向不同后端 | 保留原选 | 必要的绑定冲突拒绝，不重建或切换后端 |

EngineCore的准确选定提交点需与实现及测试保持一致：有效绑定及后端构造完成后固定；构造前失败不得留下“已就绪”的半初始化对象。实际schema编译位于后端初始化之后，失败不改变原生单后端生命周期。异步编译错误继续由原生Future及scheduler路径返回。路由或构造阶段异常继续由`EngineCore.preprocess_add_request`的原生调用方捕获并失败该请求；不新增另一套Future封装或改变失败范围。

显式模式的制品错配发生在启动阶段，停止该次服务启动。auto选中后才发现的小配置、软件或绑定错配发生在请求阶段，仅拒绝本次请求，不将诊断误写为“服务启动已终止”。诊断指出选中后端、配置路径及具体期望/实际字段，并沿用可信域重制命令提示；源文件缺失时也提示完整手工传输或重制。普通服务请求和未选后端不因此被强行初始化。

多个可信客户端或API进程可能同时发出不同首次候选。API进程内的缓存不能充当全服务仲裁；最终以EngineCore实际绑定为准。EngineCore的先到有效绑定胜出，冲突请求拒绝，不切换。被拒绝的客户端不能静默把已经改写的请求换后端重发；应使用一致配置重新建立会话。当前不增加分布式共识、跨进程后端池或在线制品同步协议。

## 六 为什么必须先选后端再改写

改写器具有后端语义：XGrammar与Guidance的grammar语法、choice表示、Unicode规则和内置format不是同一合同。即使schema外观结构相似，也不能把一种后端的改写结果交给另一种后端。

还有一个具体选择反例。原schema包含业务属性名`patternProperties`，其值为整数且具有`multipleOf: 2`。原生XGrammar特性检查不接受数值multipleOf；原生Guidance回退检测又递归检查任意字典键，误将业务属性名`patternProperties`看成特性，得到`skip_guidance=True`。合法置换`i↔g`把业务属性名变为`patternPropertges`，同一检测返回False。若云侧对混淆schema重新auto，候选路径就由Outlines变成Guidance。

这个例子证明选择谓词不一定与π交换，不依赖两条候选后端最终都编译成功。正确顺序是原schema原生选择、选中后端语义改写、云侧绑定同一后端。不能靠“只改值不改关键字”推断所有原生选择检查均不变。

## 七 有限一致性论证

设公共身份为`K=(profile_id, artifact_digest, permutation_commitment)`，后端为`b`，可信后端改写函数为`R_b`，原生后端验证/编译为`C_b`。本轮要求可信生成`R_b(S)`后，云侧实际调用的必须是同一绑定下的`C_b`。是否有`C_b(R_b(S))`与`C_b(S)`逐token一致，继续依赖该后端原有证明前提；生命周期改动不增加这条语义结论。

以下不变量足以防止本轮装配改动引入新的后端错用：

1. 公共制品内容由公共身份和实际公共依赖决定；不因只改变后端模式而重新定义π或Token ID。后端小配置仍引用相同`K`。
2. 首次可信选择使用原始`S`、原生tokenizer及固定版本原生选择配置，得到`b`后才调用`R_b`。未安装适配器的原生结果明确失败，不替代选择。
3. 路由携带`b,K`。云侧在后端原生验证和编译前核对`K`及已选后端；不重新对`R_b(S)`做auto。
4. 在同一EngineCore生命周期，后端从未选到`b`最多发生一次；后续实际编译始终是`C_b`。不根据缓存未命中或schema类型切换。
5. 配置与软件绑定按对应对象生命周期检查一次。后续复用原生不可变编译结果或缓存时，每请求仍创建独立Matcher；不共享请求推进状态。

由不变量1，公共资源复用不会改变字节表或控制ID；由2和3，改写与编译后端对应；由4，后续请求不会被另一个后端解释；由5，生命周期复用不引入跨请求Matcher状态污染。因此在已有后端语义前提成立的输入上，这次装配改动保持其一致性。在Guidance已知反例上，仍应观察到原反例，不能把正确拒绝后端冲突当作修复了位图差异。

本轮不证明跨后端编译产物相同，不证明自动选择后的所有schema一致，也不宣称原生固定版本请求层auto与单后端manager的矛盾被扩展为多后端能力。后续固定后端原生验证是本轮明确的生命周期行为，应与首次选择行为分开说明。

## 八 S3测试规格

测试按最便宜且能观察行为的层级执行，结果记录区分未执行、通过、实际失败和依赖跳过。以下为要求，不是执行统计。

| 编号 | 场景及输入 | 必须观察的结果 | 层级 |
|---|---|---|---|
| L01 | 同模型同π，分别准备XGrammar、Guidance、auto | 公共对象路径/摘要相同；小配置按内容分开；私有π不复制到云包 | 制品集成 |
| L02 | 只改变XGrammar缓存/递归参数 | 受影响XGrammar小配置变化；Guidance与公共对象复用 | 制品集成 |
| L03 | 改变Guidance相关布尔选项或版本 | 对应小配置变化；公共对象不因后端字段重复生成 | 单元及制品集成 |
| L04 | 显式XGrammar启动，Guidance配置无法读取或版本不同 | 不读取/核对未选Guidance；选中XGrammar正确加载 | 启动单元 |
| L05 | auto启动，监控配置读取/导入次数 | 只读common与索引；候选小配置/后端版本检查为0 | 启动单元 |
| L06 | auto服务的普通请求及普通chat | 无路由、无schema选择/改写/文法初始化；输出ID与既有普通链路一致 | HTTP |
| L07 | 首个简单JSON或choice | 原schema原生选择XGrammar，可信改写及cloud实际后端均为XGrammar | 集成 |
| L08 | 首个数值multipleOf、allOf等原生Guidance候选 | 按原生结果选择Guidance；其小配置首次加载一次 | 集成 |
| L09 | 原生选择Outlines | 明确无适配器错误；不得fallback到已安装的其他后端；会话保持未选 | 单元 |
| L10 | 业务属性名patternProperties的选择反例 | 选择发生在原schema，改写后谓词不同也不改变路由 | 单元 |
| L11 | 重复相同schema | 保持后端，原生缓存复用；每请求Matcher独立 | 原生后端集成 |
| L12 | 全新schema及证明外合法schema | 不因新schema/cache miss/未证明而拒绝；进入已选后端原生验证及编译 | 集成 |
| L13 | 同会话两个并发首次请求 | 一次选定、无双重初始化；后请求遵循已选后端 | 并发单元 |
| L14 | 不同可信会话/不同API进程首次候选冲突 | EngineCore只有一个实际后端；不同route被拒绝，既有请求继续 | manager及HTTP |
| L15 | 四个路由字段逐项错配、缺项、未知后端 | 进入错误后端前拒绝；不泄露π、不执行全量TI扫描 | 单元 |
| L16 | 首次原生validation、改写、debug失败 | 会话不选定；后续合法首请求仍可正常选定 | 单元 |
| L17 | backend已初始化后schema编译失败 | 原生仅失败该请求；已有后端保留；同backend后续合法schema可成功 | manager |
| L18 | post-register网络失败及EngineCore尚未见请求 | 可信侧保留选定；不自动改后端/在线重制 | 单元 |
| L19 | thinking、投机validate/rollback、stop、max_tokens | 既有原生状态逻辑不变；结果按原后端证据边界解释 | 回归 |
| L20 | 未启用混淆服务 | 原生配置与路由过程不被hook改变 | 单元及HTTP |
| L21 | Guidance forcing/URI/Unicode既有反例 | 不被生命周期改动掩盖；debug仍能检测实际差异 | 回归 |
| L22 | 已选小配置摘要、软件或选项错配，分别发生在可信侧和云侧 | 各侧在该后端首次使用前定位并拒绝；不因未选后端差异失败；同handler复用不重复检查 | 启动及懒加载 |
| L23 | 原生tokenizer模式、Tekken/非Tekken类别或已加载模板tokenizer | 可信选择使用实际绑定的原tokenizer类别；不因重新按默认auto加载而误选 | 单元及原生校验 |

性能记录应分别给出：common启动校验、索引读取、显式小配置加载、auto首次小配置加载、可信原schema选择/验证、改写、云侧原生验证、EngineCore首次后端初始化、首次schema编译、缓存命中。不要把延迟从启动移到首请求后称为开销消失。既有T05f的300ms结果不自动覆盖本轮新增首次选择路径。

## 九 操作与验收边界

按[生命周期部署补充](BACKEND_LIFECYCLE_DEPLOYMENT.md)生成制品和启动服务。详细Guidance能力仍看[Guidance设计](GUIDANCE_S1_S2_DESIGN.md)、[覆盖结果](GUIDANCE_COVERAGE.md)与[实验报告](GUIDANCE_IMPLEMENTATION_REPORT.md)。

本轮完成后应提交用户检查：具体代码修改、制品复用实测、普通与两种首次选择HTTP、失败/并发回归、当前限制及源码摘要。未获确认不commit，不更新已发布功能配对。正式27B、910B3、真实MTP前向、多模态模型组合和边云TTFT/吞吐仍需独立验收。
