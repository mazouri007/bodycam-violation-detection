# Bodycam Violation Detection Demo

执法记录仪违规范动作检测演示项目。当前项目用于迁移、演示和后续迭代维护，包含静态违规检测、动态粗识别和动态精细动作复核三个阶段。

## 功能范围

- 静态违规检测：基于 YOLO 权重检测抽烟等静态违规画面。
- 动态粗识别：基于时序二分类模型输出 `non_fight / fight`，用于筛选疑似冲突片段。
- 动态精细识别：基于 MMAction2 SlowOnly 时空动作检测，对候选片段输出带人框和动作标签的视频。
- Web 演示：FastAPI 后端 + Vite/React 前端，支持上传视频、后台分析、查看报告和按需触发精细复核。

精细识别阶段当前使用公开 AVA/AVA-Kinetics 预训练权重，主要用于验证链路和展示“哪个人做了什么动作”。它还不是针对执法违规类别微调后的最终模型。

## 目录结构

```text
bodycam_violation_demo/
├── backend/                  # FastAPI 服务和报告生成
├── frontend/                 # React/Vite 前端
├── models/                   # 模型权重和配置，使用 Git LFS 管理大文件
├── src/                      # 推理代码
├── vendor/                   # 随项目携带的 YOLO 兼容代码
├── video_example/            # 示例视频
├── demo_config.json          # 模型路径和阈值配置
├── run_demo.py               # 命令行推理入口
├── verify_portable.py        # 迁移后模型文件检查
├── start_web.ps1             # Windows 一键启动 Web 服务
└── requirements_*.txt        # 依赖说明
```

运行产物位于 `workdir/`、`outputs/`、`runs/`，这些目录不会提交到 Git。

## 硬件和系统建议

目标电脑 GPU 为 Quadro M1200 时，建议使用 Windows + NVIDIA 驱动 + CUDA 11.8 对应的 PyTorch。

- Quadro M1200 是 Maxwell 架构，Compute Capability 为 5.0。
- 不建议安装 CUDA 12 版 PyTorch，老卡兼容性风险更高。
- 推荐 PyTorch `2.1.2+cu118`、torchvision `0.16.2+cu118`。
- `static` 和 `coarse` 阶段通常可以用 `cuda:0`。
- `fine` 或 `all` 阶段可能受 4GB 显存限制，显存不足时改用 `--device cpu`，速度会慢。

## 新电脑部署

### 1. 安装基础软件

在新电脑安装：

- NVIDIA Quadro 驱动，安装后确认 `nvidia-smi` 可用。
- Git for Windows。
- Git LFS。
- Miniconda 或 Anaconda。
- Node.js 20 或 22。

确认 Git LFS：

```powershell
git lfs install
git lfs version
```

### 2. 克隆项目和模型

```powershell
git clone https://github.com/mazouri007/bodycam-violation-detection.git
cd bodycam-violation-detection
git lfs pull
```

如果 `models/` 里的 `.pt` / `.pth` 文件只有几 KB，说明 LFS 没有拉到真实权重，重新执行：

```powershell
git lfs install
git lfs pull
```

### 3. 创建 Python 环境

```powershell
conda create -n bodycam python=3.10 -y
conda activate bodycam
python -m pip install --upgrade pip setuptools wheel
```

安装 PyTorch CUDA 11.8：

```powershell
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url https://download.pytorch.org/whl/cu118
```

安装 OpenMMLab 和推理依赖：

```powershell
pip install openmim==0.3.9
mim install "mmcv==2.1.0"
pip install mmengine==0.10.7 mmdet==3.2.0 mmaction2==1.2.0
pip install ultralytics==8.0.239 opencv-python==4.13.0 numpy==1.24.4 moviepy==1.0.3 decord==0.6.0 pyyaml Pillow
pip install -r requirements_web.txt
```

验证环境：

```powershell
python -c "import torch,cv2,mmcv,mmengine,mmaction,mmdet; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(cv2.__version__, mmcv.__version__)"
python verify_portable.py
```

### 4. 安装前端依赖

```powershell
cd frontend
npm ci
cd ..
```

### 5. 命令行验证

先分阶段验证，不要一开始跑 `all`：

```powershell
python run_demo.py --source .\video_example\fight2.mp4 --only static --device cuda:0
python run_demo.py --source .\video_example\fight2.mp4 --only coarse --device cuda:0
```

精细识别：

```powershell
python run_demo.py --source .\video_example\fight2.mp4 --only fine --device cuda:0
```

如果报 CUDA out of memory：

```powershell
python run_demo.py --source .\video_example\fight2.mp4 --only fine --device cpu
```

完整三阶段：

```powershell
python run_demo.py --source .\video_example\fight2.mp4 --only all --device cuda:0
```

### 6. 启动 Web 演示

确保已经激活 conda 环境：

```powershell
conda activate bodycam
.\start_web.ps1
```

默认地址：

```text
Backend:  http://127.0.0.1:8001
Frontend: http://127.0.0.1:5174
```

也可以手动启动两个窗口。

窗口 1：

```powershell
conda activate bodycam
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8001
```

窗口 2：

```powershell
cd frontend
$env:VITE_API_BASE_URL="http://127.0.0.1:8001"
npm run dev -- --host 127.0.0.1 --port 5174
```

浏览器打开 `http://127.0.0.1:5174`。

## GitHub 维护方式

本仓库使用 Git LFS 管理大模型和示例视频。首次开发机配置：

```powershell
git lfs install
git lfs track "*.pt" "*.pth" "*.onnx" "*.engine" "*.mp4" "*.avi" "*.mov" "*.mkv"
```

不要提交：

- `frontend/node_modules/`
- `frontend/dist/`
- `workdir/`
- `outputs/`
- `runs/`
- `__pycache__/`

常规更新流程：

```powershell
git pull
git lfs pull

# 修改代码或模型后
git status
git add <changed-files>
git commit -m "描述本次修改"
git push
```

如果频繁更新大模型，Git LFS 会累计存储和下载流量。后期模型迭代很频繁时，建议把训练权重放到 Release、对象存储或内网 NAS，仓库只保留下载脚本和配置。

## 常见问题

### `torch.cuda.is_available()` 是 `False`

检查 NVIDIA 驱动：

```powershell
nvidia-smi
```

再检查 PyTorch 是否为 CUDA 11.8 版本：

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

输出应类似 `2.1.2+cu118 11.8`。

### Git clone 后模型无法加载

大概率是 Git LFS 没有拉取真实权重：

```powershell
git lfs pull
git lfs ls-files
```

### Web 页面上传后任务失败

先查看后端日志：

```powershell
Get-Content .\workdir\backend_8001_stderr.log -Tail 100
```

也可以先用命令行跑同一个视频，确认问题属于环境、模型还是 Web 调用。
