# 机械臂数据生成

从仓库根目录运行 `python -m data_pipeline`。输入是一份 JSON 任务清单，输出是两种可直接读回的多轮样本。每条样本对应一条通过物理重放的轨迹。模型权重、第三方代码、原始轨迹和图像都保存在仓库外。

## 环境与启动

本节点使用已有的 `toolarm` Conda 环境。先激活环境，再加载路径配置。配置保留调度器分配的可见设备，不下载模型。

```bash
conda activate toolarm
source data_pipeline/env.sh
out="$TOOLARM_SHARED/datasets/data_pipeline/batch-001"
plan=data_pipeline/example.json
```

在已获调度的 GPU 作业里，运行完整流程。

```bash
python -m data_pipeline run "$out" --plan "$plan" --workers 4
```

也可以分阶段运行，只在采集与标注时申请显卡。本节点的单卡调度示例如下，`gpu` 为调度器使用的物理编号。两卡作业会把 Fast-RUA 与 SAM3 分别放到首尾两张卡，单卡作业在同一张卡上顺序加载两者。标注只用首卡。

```bash
scheduler="${TOOLARM_SCHEDULER:?请指定 GPU 调度脚本}"
gpu=4
logs="$out-logs"
mkdir -p "$logs"
python "$scheduler" --gpu "$gpu" --lease "$logs/collect-lease.json" -- \
    python -m data_pipeline collect "$out" --plan "$plan" --logs "$logs"
python -m data_pipeline build "$out" --workers 4
python "$scheduler" --gpu "$gpu" --lease "$logs/label-lease.json" -- \
    python -m data_pipeline label "$out" --logs "$logs"
python -m data_pipeline verify "$out"
```

只含离线示范的清单可直接在 CPU 上运行 `run`。同目录重复执行会沿用已经完成的采集、重放与标注，重新执行验收。每个目录同时只运行一个写入作业。清单、权重、代码或提示词改变时请使用新输出目录。不要开启 Python 的 `-O`，它会禁用验收断言。

## 清单

参见 [基础清单](example.json) 和 [干预恢复清单](example_recovery.json)。每项的 `key` 唯一，可使用字母、数字、下划线和连字符。

| 输入 | 含义 |
| --- | --- |
| `offline` 和 `seed` | 默认使用 LIBERO HDF5 的 `demo_<seed>`。可填写 `drawer`、`milk` 或相对于 `datasets/libero` 的兼容文件名。也支持 LIBERO-Pro2 与 MimicGen，建议用配方为这些来源生成带运行时路径与来源元数据的清单 |
| `task` 和 `seed` | Fast-RUA 在 LIBERO 中从对应初态实时执行。可用 `turns` 设置轮数上限，默认 14 |
| `view` | 离线和 RUA 相机配置。支持 `native`、`plus`、`minus`、`jump`、`sway`、`wrist`。主视角左右各 25°，跳变从第 20 个物理步开始。采集时同步改变 RGB、深度和相机几何，重放时按同一时序渲染 |
| `gain` | 离线和 RUA 六轴正增益，顺序为 X、Y、Z、Rx、Ry、Rz。按缩放后的码本直接匹配原始控制，再在对应增益的控制器上重放。学生输入里不显示增益。设 `lock_first: until_effect` 可锁住受影响轴首次非零动作及此前的编码 |
| `recovery` | 用于抓取放置任务。抓起后强制打开夹爪，额外等待 400 ms，保留会话并用新图像和状态重新规划。原始和离散轨迹都要还原实际抬升与掉落，掉落超过 4 cm，随后重新抓取并放置 |

## 按配方分批运行

[训练配方](configs/train.yaml) 管理数据来源、训练范围、目标数量、增益、视角和采样权重。先核对本地库存。配方里的目标数量独立于当前本地可用量。缺少的文件可以用 `python -m data_pipeline.fetch --help` 查看下载选项。每次运行使用独立目录，同目录续跑会校验配置和清单。

```bash
cfg=data_pipeline/configs/train.yaml
out="$TOOLARM_SHARED/datasets/data_pipeline/mix-001"
python -m data_pipeline.recipe "$cfg"
python -m data_pipeline.mix plan "$cfg" "$out"
# 在已调度的 GPU 作业中执行采集和标注。这里示例为两卡采集、单卡标注。
python -m data_pipeline.mix collect "$cfg" "$out" --replicas 2 --environments 8
python -m data_pipeline.mix build "$cfg" "$out" --workers 24
python -m data_pipeline.mix label "$cfg" "$out" --label-concurrency 16
python -m data_pipeline.mix verify "$cfg" "$out" --verify-workers 8
python -m data_pipeline.mix status "$cfg" "$out"
```

每张卡的采集副本有自己的 Fast-RUA 和 SAM3 服务。多张卡分别运行时，`--replicas` 应等于调度器分配的可见卡数。标注时按轨迹并发，单条轨迹内部保留 Think 顺序。验收后按来源与配额去重，RUA 仅计入带 Think 的轨迹。未满时从 `plan` 开始下一轮，完成时自动导出两个阶段。固定清单也可用 `--also DIR` 合并多个已初始化分片的服务请求。

`mix build` 和 `build --also` 跨分片调度，`--workers` 限制整个命令同时执行的轨迹数。不同仿真运行时使用隔离的进程池，因此含空闲进程的总进程数可能更高。恢复轨迹优先进入对应队列。分片完成后按原清单顺序写出，最后发布 `replays.json`。中断后重跑会跳过已完成分片。

`run`、`verify` 和对应的 `mix` 命令都支持 `--verify-workers`，默认同时验收 4 个分片。设为 1 可串行验收。每个验收进程只加载一次学生模型处理器，独立读回整个分片并原子写入 `verify.json`。只有所有分片都验收成功后，`mix` 才会汇总本轮结果。验收进程与 `--workers` 控制的重放进程分别计数，两个阶段重叠时需要为两者预留 CPU 和内存。

### RUA 补采

在已调度的 8 张卡上，可用下面的命令让未填满的常规和干预恢复配额共用 64 个采集环境。每次调用沿用输出目录里的配方与已发布的清单。

```bash
python -m data_pipeline.mix run "$cfg" "$out" --sources rua recovery \
    --replicas 8 --environments 8 --oversample --workers 32 --verify-workers 24
```

`--oversample` 在普通队列不足时给未完成的配额追加不同初态，优先补给在途候选少的配额。候选遵守原配额的增益和相机类型。每个追加候选单独成片，重放通过且可解析 Think 决策点后便停止给该配额追加任务。已启动的候选正常收尾。来源的 `batch`、可用初态和 `--rounds` 仍会限制并发。此选项不扩充离线任务。

最终入选仍需通过标注、读回和去重。一个配额最多入选一条，按清单顺序选取。多余的合格候选计入 `surplus`，保留在分片中供追溯，合并后的两个训练文件均不包含这些候选。

## 5 Hz 重编码

1. 原始控制按原生增益重放。B+2 在新增益对应的码本下搜索，输出名义档位。首次任务成功即停、执行到当拍结束两条分支都要通过松手检查。
2. 离线轨迹先尝试 B+2。已触达目标但松手不稳时，尝试重排末段的两个同夹爪状态动作。仍未通过则用接触事件、源轨迹的控制积分和相对位姿重规划，并允许一次同样的末段搜索。RUA 保留原始时序、决策边界和干预掩码。
3. 对合格输入执行三拍和五拍窗口稀疏化，分别至多尝试 8 和 10 次。锁住末两拍、增益前缀和干预拍，禁止跨越决策或夹爪切换。搜索中约束机器人状态以及夹爪、物体、目标间的相对位姿，最终从双重放成功的版本中保留满足松手后几何约束的最简版本。过程和最终上限 16 均为加权分数。
4. 整拍重放时记录稀疏化所需的检查点。改写后仍从初态独立复核两种终止条件。RUA 放置在执行完整程序时同步渲染并检查掉落恢复。失败时丢弃本次图像，恢复相机并回到此前通过的输入。相机变化使用实际执行时钟，离线重规划的源时间映射单独记录。

## 数据与验收

- `raw/<key>/` 保存 RUA 的原始 20 Hz OSC 控制、工具调用、状态、视角记录与干预边界。离线来源直接读取原 HDF5。
- `build` 将原始控制编码为 5 Hz 稀疏文本。平移、旋转各用九档，夹爪三档。每拍对应一张动作前的 448×224 双视图，左侧主视角，右侧腕部。除最后一拍允许提前达到终点，每拍覆盖四个物理步。
- RUA 放置任务执行完触发成功的整段程序。最终任务必须成立，最后一次真实松手起的 12 个物理步中后 6 步必须全部成功。撤离距离只记作诊断。其他任务与离线示范在首次成功后额外模拟 600 ms 的开爪保持，按后 6 步检验，诊断动作不加入监督。
- `stage1.jsonl` 保存所有通过的纯动作样本。与干预区间有任何重叠的拍保留在上下文里，整条回复连同结束标记设为零损失。无法保留脉冲时长和干预区间的轨迹会被拒收。
- `stage2.jsonl` 保存可对齐的 RUA 样本，使用相同图像和动作。Qwen3.8 根据原生意图、数值读数与目标、当前和上次决策的图像、上一条 Think 生成简短英文计划。每个有运动的决策至多一条 Think，落在干预掩码内的决策不单独监督。无需人工审批。缺失、截断或无法对齐的标注只保留对应纯动作样本。两个文件包含重复轨迹，切分训练集时按来源分组。
- `replays.json` 记录重放结果。`refinement` 保存 B+2 哈希、稀疏化前指令、每拍源时间边界、实际采纳的编辑、两条验收序列和回退原因。`gripper_offsets` 记录初始 B+2 对齐，变速后的切换位置以 `source_at_tick` 为准。`manifest.json` 关联样本行号、拒收原因、标注请求与原始回答，仅用于追踪。`verify.json` 记录读回结果、哈希和数量。验收从源控制重算 B+2，校验时钟、夹爪边界、受保护区间与逐次编辑，重建请求和动作序列，用学生模型处理器检查图像、回复、结束标记与损失掩码，不判断自然语言的语义质量。

训练端用 [collate.py](collate.py) 中的 `iter_stream(path, processor)` 逐条读入。路径相对于 JSONL 所在目录。每次返回 `(batch, info)`，历史 Think 原样保留。回归测试可以用 `python -m unittest discover -s data_pipeline/tests` 运行。

## 学生模型输出协议

新生成的两阶段 JSONL 采用 [toolarm-thought-v2](protocol.py)。动作按 X、Y、Z、rx、ry、rz、G 顺序紧邻书写，零轴省略。直接执行和带计划的回复示例如下。

```text
<|action_start|>X+1ry-2
<|thought_start|>The cup is still to the right. Move closer.<|action_start|>X+1ry-2
```

完全静止写作 `<|action_start|>0`。Qwen3.5-9B 的动作起始 ID 为 248077，计划起始 ID 为 248078。计划结束处直接写动作起始标记。每个计划最多 64 个学生 token。回复中没有原生 `<think>`、额外结束标签或占位空段。训练组批时补上 `<|im_end|>`。直接使用基础模型时，在生成训练输入或导出学生模型前调用 `data_pipeline.protocol.register_tokens(processor.tokenizer)`，推理加载已导出的 tokenizer 时调用 `validate_tokens`。教师和标注器继续使用各自的模板。

已有的 v1 合并数据可用 [离线转换程序](convert.py) 一次性发布到新目录。输入目录保持原样。

```bash
python -m data_pipeline.convert "$TOOLARM_SHARED/datasets/toolarm-sft-v1" "$TOOLARM_SHARED/datasets/toolarm-sft-v2"
```

目标目录必须尚未存在。输出包括两阶段合并 JSONL、原采样元数据和带源文件哈希及统计的 `protocol.json`。分片图像及 manifest 通过相对链接复用，迁移时要保留两个目录的相对位置。转换版只用于读取和训练。要继续采集新样本，给 `mix` 指定单独的 v2 生成目录，避免混用历史分片。

## 本节点依赖

[env.sh](env.sh) 给出可覆盖的本地路径。默认共享根目录为 `$HOME/.local/share/robolumine`。`RUA_HARNESS` 指向 [Fast-RUA harness](https://github.com/roboterax/Fast-RUA/tree/bba5aa2b754c86c197594027b56680a32a670ad8/harness) 的独立副本，需同时保留 `src`、提示和 SAM3 服务。SAM3 使用环境下的 `rua-deps`。LIBERO 需要 BDDL、初态、资产和示范文件。可通过 `TOOLARM_CONFIG` 指定可写的配置及缓存目录。

当前适配 Python 3.11、LIBERO 0.1.1、robosuite 1.4.0、MuJoCo 3.3.7、vLLM 0.20.2+cu129、PyTorch 2.11.0+cu129 和 Transformers 5.5.3。仿真采集用 EGL，CPU 重放用 OSMesa。共享盘权重默认并发预读，设置 `PARALLEL_WEIGHT_READ=0` 可使用 vLLM 默认加载器。工具程序由上游隔离工作进程执行，采集仅用于本地仿真。
