# 在真实录像上逐张验证检索结果

问“在我的录像里，找一次放下哑铃后再拿起前，手里拿着手机的间歇。”第一次查看候选秒，第二次可能去找更好的动作，或回到边缘检查是否仍握着器械。离线批量评测里两个时刻经常一次算完。上线时第二张图要等第一张的答案，这两种路径会给出相同推荐吗？

[两次取图的控制器](personal_search.md) · [单图模型接口](../personal_reader.py) · [原片回查与验收](../personal_session.py) · [测试](../test_personal_session.py) · [时钟绑定](../evidence_origin.py)

## 复用一次视觉编码

每张 280 × 280 的 RGB 图包含双腕局部。GLM-4.6V-Flash 产生 100 个合并后视觉向量，将它们散射回各自的图像占位位置。不同文字问题独立计算文本嵌入、三轴位置和语言前向。动作复查同时问握持和指定动作，边缘复查问握持和两手都可见且未握。每题翻转 A/B 对应关系，保留原始分差和全词表赢家。每图四行。握持和明确空手都得正分时，边缘复查给未决。动作图只为握持分配了两行，不能用动作图的弱否定证明空手。

将 [PersonalSearch](../personal_search.py) 与原始 [Reel](../motion_events.py)、[Binding](../evidence_origin.py)、[Video](../review_seek.py) 同时使用。只接受两条明确题面，分别询问拿手机和触碰头脸。调用方准备同一个人、同一秒级采样频率和可比分数的受信索引。构建时用可信清单保存计划的摘要，按需打开实际访问的文件。动作图只能支持该次动作，核对握持的图不会变为第二个动作。计算得出的持续时间状态始终为未确证。

```python
import personal_session as ps
from personal_reader import Reader
from personal_search import PersonalSearch

# plans, reels and bindings come from the trusted index builder.
search = PersonalSearch(plans, policy="compare")
books = {k: ps.Recording.from_index(reels[k], bindings[k], p)
         for k, p in search.items.items()}
question = ps.QUESTIONS[search.claim]
reader = Reader(model, processor, revision, check=True)
doc = ps.inspect(search, books, question, attach, reader, revision)
# Open the same original clock and consult a separate, trusted store.
decision = ps.verify(search, books, question, attach, lookup, revision, doc)
```

`attach(recording)` 通过绑定的归档和显示时钟返回本地视频句柄。`lookup(rgb, claim, task)` 从独立记录读取当前图、问题、模型版本的四行，找不到就拒绝。验收时从原片重新跳转、核对帧和像素、重演路线和最终推荐。校验摘要只能检测与已信任输入的差异。受信清单、读数表以及同一人归属需要另行维护。

## 对照结果

沿用 [MM-Fit](https://zenodo.org/records/7672767) 的 187 个既有开发片段，10 人，按组与人组成 37 份候选库。74 问里可知有解 45，无解 19，未定 10。同人及相邻时刻有重复，使用项目助手复核，未独立人评。联合命中要求同一录像同一次间歇内有正确的动作秒，边界符合原有宽限。严格列去掉一秒宽限。这里只更换已建索引后的读图方式。

|逐次取图策略|读取图数|发出|联合命中|严格|有解错推|无解误推|未定仍推|
|---|---:|---:|---:|---:|---:|---:|---:|
|只查一次|61|43|30|27|9|1|3|
|再查一次动作|118|45|28|25|13|1|3|
|复查简单内端点|119|45|33|30|8|1|3|
|比较多个边界假设|119|45|34|31|7|1|3|

- 预先枚举首图所有离散答复可能访问的第二个位置。对 260 张实际图片独立执行 444 个单图请求，包括反向提问控制。共 1,776 行，复用前向与原生前向逐行核对。实际策略仅可查看所选地址的响应。主方案共 476 行，不能拿预先穷举的耗时代表服务时延。
- 8 个策略共 592 个计划。换成逐张推理，首次判断未让任何第二次访问换址。比较多个边界的方案有 2 次右端点改变，宽限命中仍是 34，严格从 30 到 31。专查动作的对照有一问在两个相邻秒之间改选，连带改变预计间歇，联合命中从 29 到 28。把姿态预测改为保持或匀速，主方案仍是 34。
- 控制实验只交换付费复查时的“拿手机”和“手碰头脸”。主方案 47 问第二次访问的地点或任务改变，其中 46 问换了实际地址，联合命中为零。它说明需要与动作匹配的问题。简化为专用分类器或视觉近邻也可能提供这种信号，尚不能归为语言模型独有收益。
- 另在一次同进程分解中，38 个严格握持样本从单图切至 12 张一批，仅改视觉侧有 1 个双序票改变，仅改语言侧有 2 个，同时改有 4 个。原生与共享视觉向量路径的 672 行核对一致。运行布局可能影响临界回答，部署要测逐问结果。

## 原片核验

39 段早期录像组成 10 份个人库。20 个问题都从原片读取并再次独立回放，40 次读取共解码 2,134 帧，按关键帧定位，无从头回退。13 条推荐中 10 条符合旧联合口径。重新计算回执摘要也不能让人为偏移的帧号通过。此步骤使用已存单图读数，20 问均属于上表，没有增加评测样本。

## 本地复核

用 `python -m unittest -q test_personal_session test_personal_search` 在合成视频上测试时钟回放、候选为空、问题错配、边界改写和修改图像的情况。公开仓库不包含个人录像、模型、预测表或私人索引。
