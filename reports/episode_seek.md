# 从真实视频查一段没有拿哑铃的时间

> 找出没拿哑铃至少26秒的片段。

两端都看对也可能误推。一个人放下哑铃后，过了一会儿把器械挪了挪，随后再次离手。每三秒看一次可能漏掉中间两秒。这里把“在哪里看图”“有没有抓住”“现有观察能否支持时长”拆开记录。只处理固定机位、单人、可清楚看到手的短视频。

## 快速试用

在仓库根目录运行。前两个命令只依赖 Python 标准库，使用合成像素和确定性读数，检验时钟、补看与缓存，不代表模型效果。

```shell
python episode_seek.py demo
python -m unittest -q test_episode_seek
```

实拍视频需要自行提供且有使用权。下面路径都是示例，使用真正的模型时，建议提取与查询各用独立的环境。视频、裁图、SQLite 和返回的轨迹请仅在本地保留。查询日志可能包含可识别的素材与路径信息。

1. **提取**。准备 [两份 ONNX 权重](../README.md#用自己的视频)，安装 PyAV、NumPy、OpenCV、RTMLib、ONNX Runtime。`--click` 是首帧目标人物身上的归一化横纵坐标，示例取中心。预先裁好不超过十分钟的单人视频，确保解码器能提供单调递增的 PTS。目标档案须是新文件。

```shell
python -m pip install av numpy opencv-python rtmlib==0.0.15 onnxruntime
python episode_seek.py extract clip.mp4 --out clip.sqlite --weights ./pose_models --click 0.5 0.5
```

2. **先报价再初检**。计算档案可在 CPU 完成，只有在需要新读数时才加载 GPU 模型。推理需要支持 CUDA 的 PyTorch、Transformers（开发环境 5.8 系列，需提供 Glm4vForConditionalGeneration）、accelerate、Pillow 和本地完整 [GLM-4.6V-Flash](https://huggingface.co/zai-org/GLM-4.6V-Flash) 权重。无模型预览将初次请求按全新读图报价。换用 `--model` 会校验权重内容，启动时需读取分片。以预览里的 `cost.new_images` 决定预算，下面的 40 只是示例。若超额则在推理前停止，不会悄悄降低采样率。

```shell
python episode_seek.py query --archive clip.sqlite --journal reads.sqlite --text "找出没拿哑铃至少26秒的片段" --request first --preview --max-images 40
python episode_seek.py query --archive clip.sqlite --journal reads.sqlite --text "找出没拿哑铃至少26秒的片段" --request first --model ./GLM-4.6V-Flash --max-images 40
```

3. **检查边界和反例**。初检默认 `--stride 3`，在一秒索引上选取，保留首尾。跟进要求同一档案、同一读者、同一初检步长。默认只看待核，`--target all` 同时查已匹配的候选。每个原候选累计最多补四个时刻，跨全部候选只允许新读八张图。先加 `--preview` 可查看预算和将选择的位置。多个候选可能超过这个限额。

```shell
python episode_seek.py query --archive clip.sqlite --journal reads.sqlite --text "找出没拿哑铃至少26秒的片段" --request inspect --model ./GLM-4.6V-Flash --follow --target all --policy motion --limit 4 --max-images 8
```

4. **零新增图复查**。把 REV 替换成首次成功记录中的 `revision` 字段。已知图可跨新阈值复用；所需图不在日志时会要求补齐，不会编造。旧请求 ID 精确重放原快照，新请求 ID 继承随后新增的证据。要比较两种策略，用两个从同一初检起点出发的独立日志，避免后跑的策略提前看到前一轮结果。

```shell
python episode_seek.py query --archive clip.sqlite --journal reads.sqlite --text "找出没拿哑铃至少10秒的片段" --request shorter --revision REV --max-images 0
```

文本只接受“找出 + 没拿哑铃或拿着哑铃 + 至少、超过、不超过、少于或恰好 + 1 至 3600 的整数 + 秒的片段”。超出语法会明确报错。模型负责看裁图。这里用限定语法避免把解析误差混入视觉验证。

## 三个层次的问题

- **取证**。按有理时间基和显示顺序解码两遍，校验缩放图、时钟与源文件。第一遍按秒算肩髋和腕的位置，第二遍从原始帧裁双腕。姿态只用来定位和安排检查。间隔不确定时先缩短边界，已有支持时优先查内部。默认 `spacing` 选离已查时间最远处，同分取早。`motion` 在内部优先查腕框中心与前后观察按真实时间线性插值偏离最大处。没有足够共同腕时偏离量为零。此规则使用离线索引，不能称实时预测。跃动、出框、跟错人都可能误导选择。
- **识别**。一张 112×112 腕图对应 16 个视觉 token。每个腕图单独判断，直接比较 A/B 的首步分数，同时校验整词表最高项。单手阳性足以支持有抓握，两手均为阴性才支持未拿，其余记未知。可用 `--task visible` 做物体可见性对照。可见不代表抓住，检查 `proxy` 字段。
- **计算**。区间左、右边界各需变更前后的观察。两侧证据不全的开放区间不参与确认。已观测点相隔超过四秒断开。最短长度等于最早结束减最晚开始，最长长度等于最晚结束减最早开始。全部可能值都满足才记匹配；阈值跨界或证据冲突转待核。任何匹配都只在离散观测下成立。

| JSON 字段 | 该怎样读 |
|---|---|
| `observations` | 源显示帧序号从 0 起、PTS、相对秒数、框、图像内容键、分数与三态。实际视频的时间基为 native_tick_units / ticks_per_second |
| `intervals` | 逐个核查原候选。遇到 interior_disagreement 等冲突保留原假设并报告待核 |
| `rebuilt` | 合并本次可见证据后重建的完整候选。分裂后可查多个更短的区间 |
| `historical` | 为真时有了更新的图。保留旧回执用于审计，想要当前结果请换请求 ID |
| `selection_trace` | 补查的目标、优先顺序、偏离与距离。一次批量选定，未逐图调用模型重新决策 |
| `cost` | 需要的图、已经持有的图、实际新读图和视觉 token。没有包含姿态提取和校验成本 |

`outcome=candidates` 只表示有可检查的提议。使用前还要看每条的 `status`、`reasons`、`gap_s`、`unknown_frames` 与时间空洞。单个 `exclude` 只排除对应假设。没有完整候选不能直接断言未发生。

## 可核查的回归案例

用三段已看过的开发视频、同一套原始 PTS 和每秒腕图档案分别运行两版，第二次用全新推理日志。下表是同一真实短暂抓握案例的匿名观察。初查 15 个时刻、30 张腕图。时间均相对本地片段起点。

| 条件 | 新看时刻（秒） | 对“至少 26 秒”的处理 |
|---|---|---|
| 每三秒初检 | 无 | 27–33 秒，匹配，漏了中断 |
| 按空隙补看 | 7、8、10、11 | 仍匹配 |
| 按手腕偏离补看 | 28、31、29、20 | 28、29 秒看到抓握，原提议待核。重建得 21–25 与 3–7 秒，两段均排除 |
| 补齐每秒证据 | 共 41 个时刻 | 重建得 22–24 与 3–5 秒，两段均排除 |

三段共 98 个时刻，2 个边界无法确定。关系问题和物体可见性对照分别与事先参考一致 95/96，错在不同位置。一段视频里错误地提前一秒判定松手，足以令“超过 12 秒”从待核变为匹配。高逐帧分数不保证时长正确。回看规则是在看到漏检后提出的，同一人的录像会重复，这些数字只作功能与失败回归。完整研究流程和不同评测口径见[更大范围的离线复核](episode_check.md)。

## 实现与已知限制

[解码和档案](../episode_video.py) · [本地读者](../episode_reader.py) · [选点与快照](../episode_seek.py) · [逐区间验收](../episode_check.py) · [重试和计费边界](batch_read.md) · [自动测试](../test_episode_seek.py)

只缓存已落库的读数。程序在模型已计算、尚未落库时被中断，重试可能重复计算。相同 ID 不能更改目标、预算、策略或实现版本。同一份 SQLite 用于本机任务恢复，不能替代跨主机事务。日志中的图像摘要用于一致性检查，未提供数据加密或访问控制。使用者须自行保护包含人像的文件。
