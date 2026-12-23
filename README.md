# PeptidePilot Agent

## 介绍

PeptidePilot Agent 是一个用 ReAct 架构做抗菌肽多目标设计的平台。用户给出中文或英文需求后，Agent 按思考、行动、观察循环调用工具：先把自然语言编译成结构化设计约束，再调用生成后端产生候选，随后完成序列验证、性质评价和 Pareto 筛选。

生成后端包括本仓库训练的 AMP-Diffusion、ESM-2，以及可选接入的 [BB-AMP-Generator](https://github.com/BaiLu1619/BB-AMP-Generator)。仓库提供网页、REST API、命令行和 Docker 微服务部署。

## 功能

- 用离线规则或 OpenAI 工具调用运行 ReAct Agent
- 将自然语言需求翻译为长度、数量、目标菌和性质阈值等结构化约束
- 用 AMP-Diffusion 或 ESM-2 生成候选肽
- 在检测到本地 BB-AMP-Generator 时，可切换到该生成后端
- 验证序列合法性，并给出 AMP 倾向、溶血风险和毒性风险的模型分数
- 用 Pareto 非支配排序联合权衡三项性质
- 在网页中查看约束、ReAct 轨迹和候选排序

性质分数来自预测模型。

## 环境要求

- Python 3.10 及以上
- PyTorch
- fair-esm，用于 ESM-2 生成后端
- FastAPI 和 Uvicorn，用于网页和 REST API

在仓库根目录创建虚拟环境并安装依赖：

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

CUDA GPU 可选。演示可以在 CPU 上运行。

## 快速开始

克隆仓库，安装依赖并运行演示：

```sh
git clone https://github.com/BaiLu1619/PeptidePilot-Agent.git
cd PeptidePilot-Agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
bash scripts/run_demo.sh
```

启动网页：

```sh
bash scripts/serve.sh
```

然后打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)。

页面上可以：

1. 输入自然语言设计需求
2. 选择离线 ReAct 规划器或 OpenAI 工具调用
3. 选择 AMP-Diffusion、ESM-2 或 BB-AMP 生成后端
4. 查看结构化约束、ReAct 轨迹和 Pareto 候选

## 使用方法

### 网页

```sh
bash scripts/serve.sh
```

可用环境变量：

| 变量 | 默认值 | 含义 |
|---|---|---|
| `PYTHON` | `python` | Python 解释器 |
| `HOST` | `127.0.0.1` | 监听地址 |
| `PORT` | `8000` | 监听端口 |
| `OPENAI_API_KEY` | 空 | 配置后可使用 OpenAI 工具调用 |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI 模型名 |
| `BB_AMP_ROOT` | 相邻的 `BB-AMP-Generator` 目录 | 可选生成后端路径 |

### 命令行

```sh
python -m peptidepilot.cli design \
  "生成8条长度为12-20 aa、针对大肠杆菌的低溶血抗菌肽" \
  --provider rules \
  --backend amp-diffusion
```

使用 ESM-2 后端：

```sh
python -m peptidepilot.cli design \
  "用 ESM-2 生成6条长度为14-18 aa的抗菌肽" \
  --provider rules \
  --backend esm2
```

### REST API

```sh
curl -X POST http://127.0.0.1:8000/api/design \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "生成6条长度为12-18 aa的广谱抗菌肽",
    "provider": "rules",
    "generator_backend": "amp-diffusion"
  }'
```

可用端点：

| 方法 | 路径 | 功能 |
|---|---|---|
| `GET` | `/` | 网页界面 |
| `GET` | `/api/health` | 健康检查 |
| `GET` | `/api/tools` | Agent 工具目录 |
| `POST` | `/api/design` | 执行一次设计任务 |

### Docker

```sh
docker compose up --build
```

Compose 会启动三个服务：Agent、AMP-Diffusion 和 ESM-2。浏览器访问 [http://127.0.0.1:8000](http://127.0.0.1:8000)。

本地也可以分别启动两个生成服务，再启动 Agent：

```sh
bash scripts/serve_services.sh
```

## Agent 流程

```text
自然语言需求
    ↓
Thought → compile_constraints
    ↓
Thought → generate_candidates
    ↓
Thought → validate_candidates
    ↓
Thought → evaluate_candidates
    ↓
候选不足时更换后端并再次生成
    ↓
Thought → pareto_select
    ↓
返回候选、分数和完整轨迹
```

没有 OpenAI Key 时，离线规划器仍按同样的 ReAct 循环调用工具。配置 `OPENAI_API_KEY` 后，可由模型自行选择工具。

## 目录结构

```text
.
├── src/peptidepilot/     Agent、工具、生成后端和性质模型
├── services/             AMP-Diffusion 与 ESM-2 微服务
├── static/               网页
├── models/               生成与性质模型权重
├── data/                 训练和评价用序列
├── examples/             示例需求
├── scripts/              启动、演示和训练脚本
├── tests/                基本测试
├── docker-compose.yml
└── README.md
```

## 模型文件

| 用途 | 路径 |
|---|---|
| AMP-Diffusion 生成模型 | `models/amp_diffusion.pt` |
| AMP 倾向分类 | `models/amp_cls.pkl` |
| 溶血风险分类 | `models/hemolysis.pkl` |
| 毒性风险分类 | `models/toxicity.pkl` |

ESM-2 使用 `esm2_t6_8M_UR50D`。首次调用 ESM-2 后端时，fair-esm 会读取或下载对应权重。

如需重新训练本地模型：

```sh
python scripts/prepare_data.py
python scripts/train_models.py
```

`prepare_data.py` 依赖本机上的原始数据表；仓库中已经包含处理好的 FASTA 和训练后的权重。

## 与 BB-AMP-Generator 的关系

BB-AMP-Generator 负责天然肽和修饰肽生成。PeptidePilot 把它作为可选生成后端：当 `BB_AMP_ROOT` 指向该仓库时，Agent 可以调用其中的天然肽生成流程。默认演示使用本仓库的 AMP-Diffusion 和 ESM-2 后端。
