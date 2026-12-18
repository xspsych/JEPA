# 沁梦 QinMeng · NAVHARD 异地测试版

**2026 年 12 月 14 日 · 离线研究包 · 从本页开始**

这版用于检查一个具体问题。面对同一组 25 条候选，加入周车记忆和预测道路边界后，能否修复困难场景，同时保持普通场景表现？包内有可执行推理代码、已训练的数值参数、测试、研究源码和汇总分数。解压后可在 CPU 上自检。运行代码无需联系原机器。

| 你手头有什么 | 可以做什么 |
|---|---|
| 只有本压缩包 | 跑 18 种配置、两种道路网络和 62 项单元测试。合成输入即时生成 |
| 已有同规格历史观测、候选及上游特征 | 对自己的窗口做推理，逐候选检查风险、资格、收益和最后的选择 |
| 另有 OpenScene 数据和原生评测环境 | 按文档补齐上游特征、候选与评分链，再做独立 Hard 和普通集回放 |

**读分先看口径。** 本地 34 组 Hard 的原策略为 41.2611，补充实验最高 42.2641。增益集中在一个组，移去该组后为 0。原策略 `cf` 仍为项目基线。便携命令默认展示 `speed / C8_memory`，方便检查该次改动。这里的分数来自既有开发组，未提交完整榜单。测试包不包含数据集，合成自检不计算 Hard 分。

## 1　解压后约定

进入包含 `README.md` 的目录，用 Python 3.12。先用标准库检查清单。建议新建环境，以下命令在 Windows PowerShell 和 Linux 终端均可从项目根目录执行。

```text
python -B verify.py
python -m venv .venv
```

Windows PowerShell 如不便激活脚本，可直接使用环境内的解释器。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m qm_eval check
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

Linux 或 macOS 使用下面的命令。

```sh
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B -m qm_eval check
python -B -m unittest discover -s tests
```

已有合适的环境可跳过建环境和安装。后文的 `python` 指该环境里的解释器。安装依赖需可用的包源或同平台离线 wheel 目录，包内未附解释器和第三方安装包。已有离线依赖可运行 `python -m pip install --no-index --find-links wheels -r requirements.txt`。完成安装后，自检与推理无网络依赖。

预期自检显示 `PASS`、`configurations = 18`、`complete = 2`、`fallback = 1` 和 `hard_score = null`。三窗分别覆盖一般决策、锁定非零动作、单角出界触发整窗回退。单元测试预期 `Ran 62 tests` 和 `OK`。如果校验失败，先重新解压，避免在改过的文件上比对。

## 2　跑通一次文件输入和输出

```sh
python -B -m qm_eval template --output demo.npz
python -B -m qm_eval evaluate --input demo.npz --output result.npz
python -B -m qm_eval evaluate --input demo.npz --output b8.npz --version v2 --arm B8_memory
python -B -m qm_eval evaluate --input demo.npz --output history.npz --version v2 --arm C8_history
python -B -c "import numpy as np; a=np.load('result.npz',allow_pickle=False); print(a.files); print(a['anchor'],a['action'],a['complete'])"
```

每次写新文件，已有同名文件会被保护。所有动作编号为 0 到 24。`anchor` 是原策略选择，`action` 是实验策略选择，`complete` 是道路网格是否完整覆盖全部候选。演示里的相机向量和道路由程序生成。产生不同概率但选中相同动作，是可能且正常的结果。

## 3　从哪份说明开始

- [接入自己的数据](docs/INTERFACE.md) 给出数组形状、坐标约定、上游输入、概率列和对比方法。
- [技术方案](docs/TECHNICAL.md) 说明关联、道路双路线、反事实预测、硬约束与有限最优性的边界。
- [当前困境与优先实验](docs/CHALLENGES.md) 讨论为什么离 Hard 70 仍远，以及怎样检验潜状态还有没有丢失历史信息。
- [复核记录与回传模板](docs/VALIDATION.md) 区分无数据运行检查、原机数值一致性与真实评测。附 [三版全部汇总](docs/scores.csv)。
- [研究源码地图](examples/README.md) 标出训练、校准、评分脚本以及复现实验所缺的外部资源。

`qm_eval/` 是异地入口，`weights/` 为数值权重与校准参数，`qinmeng_worldmodel/` 和 `worldmodel/` 是核心源码。`examples/` 供查阅研究实现。请勿将历史脚本当作安装或自检命令。没有配套上游时，不要拿随机向量替代真实特征报告成绩。仅供离线研究与仿真评测，不能据此认定具备实车安全性。
