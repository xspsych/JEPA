# 研究源码地图

本目录保留 `wa_jepa_fusion/` 中与最新实验有关的 Python 研究脚本和本目录内可静态识别的导入依赖。需要复核公式、训练目标和对照口径时，从下表查起。核心网络在上一级的 `qinmeng_worldmodel/`。可直接运行的异地入口见 [首页](../README.md)。

| 目的 | 建议阅读顺序 |
|---|---|
| 生成两种道路场 | `gsroad_inputs.py` → `gsroad_eight.py` → `gsroad_train.py` → `roadmargin_infer.py` |
| 控制器与车角几何 | `social70_control.py` → `roadmargin_poses.py` → `roadfix_inputs.py` |
| 历史与周车输入 | `suff70_history.py`、`mem70_objects.py`、`mem70_appearance.py`、`mem70_context.py` |
| 反事实世界模型 | `failure70_train.py` 的 `observed`、`forecast` 和 `predictions` → `failure70_issue.py` |
| 关联和速度消融 | `mem70_cache.py` → `mem70_v2_cache.py` → `mem70_speed.py` |
| 标注、拟合与决策冻结 | `mem70_train.py` 的 `build_targets` → `mem70_issue.py` → `mem70_score.py` |
| 潜状态检验 | `suff70_inputs.py`、`suff70_probe.py`、`mem70_eval.py`、`mem70_placebo.py` |
| 门槛与得分归因 | `mem70_calibration.py`、`mem70_threshold.py`、`mem70_threshold_summary.py`、`mem70_verify.py` |
| 候选覆盖和提分上界 | `gap70_ceiling.py`、`roadfix_audit.py`、`roadfix_bound.py` |

## 复现实验前的缺口

历史脚本来自多轮实验，部分在导入时就读取旧清单，有些会访问第三方资源、写实验目录或要求 CUDA。原机绝对工作盘路径已改为相对的 `external/`，硬编码的单窗对照标识已替换为 `REPLACE_WITH_LOCAL_CONTROL_ID`。不要混用旧文件摘要与新实验产物。请用独立目录为自己的输入和模型重新生成来源清单，保留数据隔离检查。

从原始日志完整复跑还需要以下外部资源。

1. 有权使用的 OpenScene 对应分片、传感器与标定、路线和地图、原生评测依赖 NAVSIM / nuPlan、场景分组与指标缓存。只做前向推理不需要真实未来和地图真值。
2. 匹配的图像编码器、拟合时的 PCA 基与标准化、检测器、上游 WA 与学生风险模型、候选和后继生成器、控制器与历史策略产物。便携版从这些产物的约定接口开始。FPD 原仓库、模型和官方预训练感知权重均未附。
3. 如要重训，需要独立行程划分、拟合与校准标签、留折预测和对应清单。研究脚本还涉及 OpenCV、Pillow、torchvision、pandas、Shapely、PyQuaternion、ONNX Runtime 等。根目录依赖文件只覆盖便携推理和测试。

同事已有上游特征时，可直接对照 [输入协议](../docs/INTERFACE.md) 组装 NPZ，绕开历史目录依赖。使用自己的传感器系统时，请单独标记特征分布变化。
