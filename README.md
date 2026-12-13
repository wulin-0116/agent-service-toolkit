# 🧰 AI Agent Service Toolkit

[![build status](https://github.com/JoshuaC215/agent-service-toolkit/actions/workflows/test.yml/badge.svg)](https://github.com/JoshuaC215/agent-service-toolkit/actions/workflows/test.yml) [![codecov](https://codecov.io/github/JoshuaC215/agent-service-toolkit/graph/badge.svg?token=5MTJSYWD05)](https://codecov.io/github/JoshuaC215/agent-service-toolkit) [![Python Version](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FJoshuaC215%2Fagent-service-toolkit%2Frefs%2Fheads%2Fmain%2Fpyproject.toml)](https://github.com/JoshuaC215/agent-service-toolkit/blob/main/pyproject.toml)
[![GitHub License](https://img.shields.io/github/license/JoshuaC215/agent-service-toolkit)](https://github.com/JoshuaC215/agent-service-toolkit/blob/main/LICENSE) [![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_red.svg)](https://agent-service-toolkit.streamlit.app/)

A full toolkit for running an AI agent service built with LangGraph, FastAPI and Streamlit.

It includes a [LangGraph](https://langchain-ai.github.io/langgraph/) agent, a [FastAPI](https://fastapi.tiangolo.com/) service to serve it, a client to interact with the service, and a [Streamlit](https://streamlit.io/) app that uses the client to provide a chat interface. Data structures and settings are built with [Pydantic](https://github.com/pydantic/pydantic).

This project offers a template for you to easily build and run your own agents using the LangGraph framework. It demonstrates a complete setup from agent definition to user interface, making it easier to get started with LangGraph-based projects by providing a full, robust toolkit.

**[🎥 Watch a video walkthrough of the repo and app](https://www.youtube.com/watch?v=pdYVHw_YCNY)**

## 本 fork 新增：NetOps 告警诊断助手

在原模板之上新增的 `netops-assistant`：5G 接入网 + 传输网仿真环境中的告警诊断与受控处置。
工具调用按风险分级，写操作经 [IntentGate](https://github.com/wulin-0116/intentgate) 意图校验，高影响操作经 LangGraph `interrupt()` 人工审批。

| 位置 | 内容 |
|---|---|
| `src/netops/` | 仿真网络、12 个领域工具、风险分级策略、审批图 |
| `src/agents/netops_agent.py` | 接入模型、IntentGate 守卫和审计日志 |
| `src/service/interrupts.py` | 结构化 interrupt 转前端消息（审批卡片） |
| `benchmarks/netops/` | 端到端与守卫级评测，结果见其中的 README |
| `tests/netops/` | 图的控制流测试（无需 API key） |

**IntentGate 是独立仓库** [wulin-0116/intentgate](https://github.com/wulin-0116/intentgate)，以 git 依赖引入（见 `pyproject.toml` 的 `[tool.uv.sources]`），`uv sync` 时自动安装。
修改 IntentGate 的流程：在 intentgate 仓库提交并推送 → 回到本仓库运行 `uv lock --upgrade-package intentgate` → 提交 `uv.lock`。

## 本 fork 新增：多 Agent 自动路由（`auto`，默认 agent）

统一入口：用户不用手动选 agent，`auto` 把每个问题交给 `netops-assistant` / `research-assistant` / `chatbot` 之一，信息不足时反问。

- **级联分类**：网元编号、`@netops` / `@research` / `@chat` 等确定性请求由规则直接分派；其余交给快模型（`ROUTER_MODEL`）+ 能力卡片 + 最近对话；调用失败时沿用上一轮 agent。
- **权限隔离**：读取网页的 research 不持有任何 NetOps 写工具；子 agent 只看到共享对话和自己的工具记录（两层上下文）。
- **审批穿透**：NetOps 子图的 `interrupt()` 穿透路由图，恢复时裁判与工具不重复执行；审批挂起时用户发新问题，先按拒绝结束审批再重新路由。
- **流式去重**：子图嵌套后消息与审批卡片会各推两次，服务层按 agent 声明的 `stream_hidden_nodes` 与 interrupt id 去重，对其他 agent 无影响。

| 位置 | 内容 |
|---|---|
| `src/router/` | 能力卡片、级联分类器、上下文视图、路由图 |
| `src/agents/auto_agent.py` | 组装三个子 agent |
| `benchmarks/router/` | 路由评测集、评测脚本、真实模型验证脚本 |
| `tests/router/` | 分类、上下文、路由图、权限隔离、流式输出测试（无需 API key） |

### 路由评测

只评“交给谁”这一步。自写评测集 66 条（单领域 / 易混淆 / 追问 / 换话题 / 模糊），按类别对半分为开发集与测试集；卡片只依据开发集调整（实际未改动），最终数字取测试集，每条重复 3 次。另有 2 位同学按日常习惯出的 19 条外部题（`route_cases_external.jsonl`）。快模型 `gpt-6.1-sol`，主模型 `gpt-6.2-astra`，经 OpenAI 兼容中转接口串行调用。

测试集（33 条 × 3 次）：

| 方式 | 正确（均值） | 追问保持 | 换话题切换 | 误澄清 | P50 延迟 | 模型作答时正确 |
|---|---|---|---|---|---|---|
| 只用规则 | 15/33 | 9/15 | 9/12 | 0 | 0 | - |
| 快模型 + 一句描述，无上下文 | 29/33 | 3/15 | 12/12 | 12/87 | 4.3s | 87/99 |
| 快模型 + 卡片 + 上下文 | 33/33 | 15/15 | 12/12 | 0 | 4.8s | 99/99 |
| **级联（最终方案）** | **32.3/33** | **15/15** | **12/12** | **0** | **5.3s** | **89/89** |
| 级联，分类用主模型 | 32.3/33 | 15/15 | 12/12 | 0 | 6.0s | 90/90 |

外部题（19 条 × 3 次）：只用规则 17/19，级联 **19/19**（三次均全对）。外部题几乎都是闲聊与生活问题，区分度主要在两点：需要最新信息的“显卡行情”“轰动新闻”被正确交给 research；“打游戏 WiFi 卡”“查我电脑网络状况”三次都没有被误交给 netops。

结论与说明：

- 卡片 + 对话上下文是关键：去掉后追问只对 3/15，错误全部是“缺少上文”而误判为澄清。
- 规则层命中的请求全部正确，每条平均少 0.06 次模型调用；快模型与主模型准确率相同、P50 略快。
- 级联的错误全部来自中转接口超时（测试集 4/99 次调用、外部题 7/57 次）：超时后兜底到上一轮 agent 或 chatbot。模型正常返回时没有分错。“模型作答时正确”一列单独统计，避免兜底碰巧答对抬高分数。
- 中转接口在并发 4 时大量超时，评测默认串行（`--concurrency 1`）；接口异常期间的结果已作废重跑，原始记录保留在 `benchmarks/router/results/`。
- 样本量小，方法间差距小于 3 题不视为有差异。

复现：`uv run python benchmarks/router/eval_route.py --split test --repeat 3`（外部题加 `--cases benchmarks/router/route_cases_external.jsonl --split all`）。

## Overview

### [Try the app!](https://agent-service-toolkit.streamlit.app/)

<a href="https://agent-service-toolkit.streamlit.app/"><img src="media/app_screenshot.png" width="600" alt="App screenshot"></a>

### Quickstart

Run directly in python

```sh
# At least one LLM API key is required
echo 'OPENAI_API_KEY=your_openai_api_key' >> .env

# uv is the recommended way to install agent-service-toolkit, but "pip install ." also works
# For uv installation options, see: https://docs.astral.sh/uv/getting-started/installation/
curl -LsSf https://astral.sh/uv/0.13.5/install.sh | sh

# Install dependencies. "uv sync" creates .venv automatically
uv sync --frozen
source .venv/bin/activate
python src/run_service.py

# In another shell
source .venv/bin/activate
streamlit run src/streamlit_app.py
```

Run with docker

```sh
echo 'OPENAI_API_KEY=your_openai_api_key' >> .env
docker compose watch
```

### Architecture Diagram

<img src="media/agent_architecture.png" width="600" alt="Agent architecture diagram">

### Key Features

1. **LangGraph Agent and latest features**: A customizable agent built using the LangGraph framework. Implements the latest LangGraph v1.0 features including human in the loop with `interrupt()`, flow control with `Command`, long-term memory with `Store`, and `langgraph-supervisor`.
1. **FastAPI Service**: Serves the agent with both streaming and non-streaming endpoints.
1. **Advanced Streaming**: A novel approach to support both token-based and message-based streaming.
1. **AG-UI Protocol Support**: Every agent is also served over the [AG-UI protocol](https://docs.ag-ui.com) for connecting AG-UI compatible frontends like CopilotKit - see [docs](docs/AGUI.md).
1. **Streamlit Interface**: Provides a user-friendly chat interface for interacting with the agent, including voice input and output.
1. **Multiple Agent Support**: Run multiple agents in the service and call by URL path. Available agents and models are described in `/info`
1. **Asynchronous Design**: Utilizes async/await for efficient handling of concurrent requests.
1. **Content Moderation**: Implements Safeguard for content moderation (requires Groq API key).
1. **RAG Agent**: A basic RAG agent implementation using ChromaDB (optional `rag` extra) - see [docs](docs/RAG_Assistant.md).
1. **Chat History**: Lists a user's previous conversations per agent via `/threads`, with a "Previous Chats" sidebar in the Streamlit app.
1. **Feedback Mechanism**: Includes a star-based feedback system integrated with LangSmith.
1. **Docker Support**: Includes Dockerfiles and a docker compose file for easy development and deployment.
1. **Testing**: Includes robust unit and integration tests for the full repo.

### Key Files

The repository is structured as follows:

- `src/agents/`: Defines several agents with different capabilities
- `src/schema/`: Defines the protocol schema
- `src/core/`: Core modules including LLM definition and settings
- `src/service/service.py`: FastAPI service to serve the agents
- `src/client/client.py`: Client to interact with the agent service
- `src/streamlit_app.py`: Streamlit app providing a chat interface
- `tests/`: Unit and integration tests

## Setup and Usage

1. Clone the repository:

   ```sh
   git clone https://github.com/JoshuaC215/agent-service-toolkit.git
   cd agent-service-toolkit
   ```

2. Set up environment variables:
   Create a `.env` file in the root directory. At least one LLM API key or configuration is required. See the [`.env.example` file](./.env.example) for a full list of available environment variables, including a variety of model provider API keys, header-based authentication, LangSmith tracing, testing and development modes, and OpenWeatherMap API key.

3. You can now run the agent service and the Streamlit app locally, either with Docker or just using Python. The Docker setup is recommended for simpler environment setup and immediate reloading of the services when you make changes to your code.

### Additional setup for specific AI providers

- [Setting up Ollama](docs/Ollama.md)
- [Running local models on local hardware (vLLM / SGLang)](docs/Local_GPU_Deployment.md)
- [Setting up VertexAI](docs/VertexAI.md)
- [Setting up RAG with ChromaDB](docs/RAG_Assistant.md)

### Building or customizing your own agent

To customize the agent for your own use case:

1. Add your new agent to the `src/agents` directory. You can copy `research_assistant.py` or `chatbot.py` and modify it to change the agent's behavior and tools.
1. Import and add your new agent to the `agents` dictionary in `src/agents/agents.py`. Your agent can be called by `/<your_agent_name>/invoke` or `/<your_agent_name>/stream`.
1. Adjust the Streamlit interface in `src/streamlit_app.py` to match your agent's capabilities.

### Handling Private Credential files

If your agents or chosen LLM require file-based credential files or certificates, the `privatecredentials/` has been provided for your development convenience. All contents, excluding the `.gitkeep` files, are ignored by git and docker's build process. See [Working with File-based Credentials](docs/File_Based_Credentials.md) for suggested use.

### Docker Setup

This project includes a Docker setup for easy development and deployment. The `compose.yaml` file defines three services: `postgres`, `agent_service` and `streamlit_app`. The `Dockerfile` for each service is in their respective directories.

For local development, we recommend using [docker compose watch](https://docs.docker.com/compose/file-watch/). This feature allows for a smoother development experience by automatically updating your containers when changes are detected in your source code.

1. Make sure you have Docker and Docker Compose (>= [v2.23.0](https://docs.docker.com/compose/release-notes/#2230)) installed on your system.

2. Create a `.env` file from the `.env.example`. At minimum, you need to provide an LLM API key (e.g., OPENAI_API_KEY).

   ```sh
   cp .env.example .env
   # Edit .env to add your API keys
   ```

3. Build and launch the services in watch mode:

   ```sh
   docker compose watch
   ```

   This will automatically:
   - Start a PostgreSQL database service that the agent service connects to
   - Start the agent service with FastAPI
   - Start the Streamlit app for the user interface

4. The services will now automatically update when you make changes to your code:
   - Changes in the relevant python files and directories will trigger updates for the relevant services.
   - NOTE: If you make changes to the `pyproject.toml` or `uv.lock` files, you will need to rebuild the services by running `docker compose up --build`.

5. Access the Streamlit app by navigating to `http://localhost:8501` in your web browser.

6. The agent service API will be available at `http://0.0.0.0:8080`. You can also use the OpenAPI docs at `http://0.0.0.0:8080/redoc`.

7. Use `docker compose down` to stop the services.

This setup allows you to develop and test your changes in real-time without manually restarting the services.

### Building other apps on the AgentClient

The repo includes a generic `src/client/client.AgentClient` that can be used to interact with the agent service. This client is designed to be flexible and can be used to build other apps on top of the agent. It supports both synchronous and asynchronous invocations, and streaming and non-streaming requests.

See the `src/run_client.py` file for full examples of how to use the `AgentClient`. A quick example:

```python
from client import AgentClient
client = AgentClient()

response = client.invoke("Tell me a brief joke?")
response.pretty_print()
# ================================== Ai Message ==================================
#
# A man walked into a library and asked the librarian, "Do you have any books on Pavlov's dogs and Schrödinger's cat?"
# The librarian replied, "It rings a bell, but I'm not sure if it's here or not."

```

### Development with LangGraph Studio

The agent supports [LangGraph Studio](https://langchain-ai.github.io/langgraph/concepts/langgraph_studio/), the IDE for developing agents in LangGraph.

`langgraph-cli[inmem]` is installed with `uv sync`. You can simply add your `.env` file to the root directory as described above, and then launch LangGraph Studio with `langgraph dev`. Customize `langgraph.json` as needed. See the [local quickstart](https://langchain-ai.github.io/langgraph/cloud/how-tos/studio/quick_start/#local-development-server) to learn more.

### Local development without Docker

You can also run the agent service and the Streamlit app locally without Docker, just using a Python virtual environment.

1. Create a virtual environment and install dependencies:

   ```sh
   uv sync --frozen
   source .venv/bin/activate
   ```

2. Run the FastAPI server:

   ```sh
   python src/run_service.py
   ```

3. In a separate terminal, run the Streamlit app:

   ```sh
   streamlit run src/streamlit_app.py
   ```

4. Open your browser and navigate to the URL provided by Streamlit (usually `http://localhost:8501`).

## Projects built with or inspired by agent-service-toolkit

The following are a few of the public projects that drew code or inspiration from this repo.

- **[PolyRAG](https://github.com/QuentinFuxa/PolyRAG)** - Extends agent-service-toolkit with RAG capabilities over both PostgreSQL databases and PDF documents.
- **[alexrisch/agent-web-kit](https://github.com/alexrisch/agent-web-kit)** - A Next.JS frontend for agent-service-toolkit
- **[raushan-in/dapa](https://github.com/raushan-in/dapa)** - Digital Arrest Protection App (DAPA) enables users to report financial scams and frauds efficiently via a user-friendly platform.

**Please create a pull request editing the README or open a discussion with any new ones to be added!** Would love to include more projects.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

**A note on how this repo is maintained:** this is a solo-maintainer project, and issues, PRs, and discussions are triaged on a roughly biweekly cycle with help from an AI maintenance agent. Thanks for your patience if responses take a week or two — I will do my best to respond to truly urgent issues (vulnerability reports, etc.) or in-progress PRs within a few days. The full automation playbooks are versioned in [`docs/maintenance/`](docs/maintenance/) if you're curious how it works.

Currently the tests need to be run using the local development without Docker setup. To run the tests for the agent service:

1. Ensure you're in the project root directory and have activated your virtual environment.

2. Install the development dependencies and pre-commit hooks:

   ```sh
   uv sync --frozen
   pre-commit install
   ```

3. Run the tests using pytest:

   ```sh
   pytest
   ```

### Smoke testing optional dependencies

Some integrations aren't exercised by the unit suite or the default CI run because they
need real infrastructure: the Postgres and MongoDB checkpointers, the AG-UI endpoint, and
LangFuse tracing. `scripts/smoke_test.sh` spins up each dependency in Docker, runs the
service against it, verifies the integration end-to-end (including a check that the
intended backend was actually used, not a silent SQLite fallback), and tears it down.

```sh
./scripts/smoke_test.sh                 # default: postgres, mongo, agui
./scripts/smoke_test.sh mongo           # a single target
./scripts/smoke_test.sh langfuse        # heavy: starts LangFuse's full self-host stack
./scripts/smoke_test.sh all             # everything, including langfuse
```

These are opt-in confidence checks for a maintainer or agent — not part of CI. Run the
target that matches what you changed rather than the whole set. The optional add-on
compose files live in `docker/` (e.g. `docker/compose.mongo.yaml`), layered on top of the
default `compose.yaml` so the default stack stays lightweight.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
