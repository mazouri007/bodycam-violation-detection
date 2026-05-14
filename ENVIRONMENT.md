# 运行环境说明

## 结论

环境需求不再完全等同于原来的粗识别 demo。现在 demo 包含三阶段：

1. 静态违规检测：YOLO26，依赖 `torch / opencv / ultralytics`。
2. 动态粗识别：自定义二分类时序模型，依赖 `torch / torchvision / opencv`。
3. 动态精细识别：MMAction2 SlowOnly 时空动作检测，额外依赖 `mmaction2 / mmdet / mmcv / mmengine / moviepy / decord`。

如果只跑 `--only static` 或 `--only coarse`，可以沿用原环境；如果跑 `--only fine` 或 `--only all`，必须确认环境里有 MMAction2 + MMDetection。

## 本机已验证环境

本机 `E:\anaconda\envs\openmmlab` 已完成 `--only fine` 冒烟测试，关键版本如下：

```text
Python: 3.10
torch: 2.1.2+cu118
torchvision: 0.16.2+cu118
mmengine: 0.10.7
mmcv: 2.1.0
mmaction2: 1.2.0
mmdet: 3.2.0
opencv-python: 4.13.0
numpy: 1.24.4
moviepy: 1.0.3
decord: 0.6.0
```

静态 YOLO 阶段优先使用本目录自带的 `vendor/ultralytics_yolo26`，所以本机环境里即使没有全局安装 `ultralytics`，静态阶段也可以通过 vendor 包加载。

## 服务器环境要求

服务器上建议继续复用你训练模型时的环境，但需要补齐精细识别依赖。最低要求是：

```text
torch
torchvision
opencv-python
numpy
Pillow
pyyaml
mmengine
mmcv
mmaction2
mmdet
moviepy
decord
```

版本建议优先对齐本机已验证组合：

```bash
pip install mmengine==0.10.7 mmcv==2.1.0 mmdet==3.2.0 moviepy==1.0.3 decord==0.6.0
pip install -e /path/to/mmaction2
```

如果服务器已经安装了 MMAction2，不要盲目重装；先检查版本，避免破坏原来的粗识别环境。

## 环境检查命令

Windows：

```powershell
E:\anaconda\envs\openmmlab\python.exe -c "import torch,mmcv,mmengine,mmaction,mmdet,cv2,numpy,moviepy,decord; print('env ok')"
```

Linux：

```bash
python -c "import torch,mmcv,mmengine,mmaction,mmdet,cv2,numpy,moviepy,decord; print('env ok')"
```

## 运行命令

Windows：

```powershell
cd E:\mmaction2\mmaction2\bodycam_violation_demo
E:\anaconda\envs\openmmlab\python.exe .\run_demo.py --source ..\demo\fight2.mp4 --only fine --device cuda:0
```

Linux 服务器：

```bash
cd /root/autodl-tmp/bodycam_violation_demo
python run_demo.py --source /path/to/video.mp4 --only fine --device cuda:0
```

完整三阶段：

```bash
python run_demo.py --source /path/to/video.mp4 --only all --device cuda:0
```

## 训练说明

当前目录是推理 demo，不包含重新训练流程。

如果后续要训练或微调精细识别 SlowOnly，需要额外准备 AVA 风格标注文件，并使用 MMAction2 的 spatio-temporal action detection 训练配置；这和当前粗识别二分类训练不是同一套数据格式。
