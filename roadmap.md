### **一、大模型原理 & 从零手搓（Architecture & Pretrain）**

这一阶段建议直接看**代码干净、依赖极少**的项目，把 Tokenizer、Attention、RoPE、KV Cache、MoE 和训练循环彻底跑通。

1. **[jingyaogong/minimind](https://github.com/jingyaogong/minimind)**

   （中文首选，极轻量全链路）    

   - **学什么**：用原生 PyTorch 从零走通 **Tokenizer → Pretrain → SFT → LoRA → DPO → MoE** 全流程。
   - **亮点**：参数极小（几十 MB 级别），单张消费级显卡几小时就能把一个可对话的小模型完整训出来，非常适合当“微型实验室”。

2. **[rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)**

   （最规范的逐行手写教材）    

   - **学什么**：从零实现 GPT 架构、加载官方预训练权重、再到指令微调与分类微调。
   - **亮点**：Sebastian Raschka 出品，配套清晰图解和章节代码，工程规范度极高。

3. **[karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero)**

    & 

   **[karpathy/nanochat](https://github.com/karpathy/nanochat)**

   （大神直觉课）    

   - **学什么**：`nn-zero-to-hero` 从手写自动求导一路讲到 GPT；`nanochat` 是 Karpathy 较新的极简全栈项目，覆盖 BPE、预训练、SFT、RL 到 Web 聊天界面。
   - **亮点**：几乎没有多余封装，读源码就能建立对训练细节的底层直觉。

4. **[datawhalechina/happy-llm](https://github.com/datawhalechina/happy-llm)**

   （中文体系化原理教程）    

   - **学什么**：从 NLP 基础、Transformer 数学推导，到手写 LLaMA 架构及完整训练链路，适合配合教材系统补基础。

------

### **二、大模型微调 & 后训练（SFT / LoRA / RL）**

微调不仅要会“一键跑起来”，还要理解 SFT、PEFT、偏好对齐（DPO）以及推理模型常用的强化学习（GRPO/PPO）。

1. **[hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)**

   （实战标配）    

   - **学什么**：支持 100+ 主流开源模型，涵盖 **全参微调、LoRA/QLoRA、DPO、PPO、GRPO** 等主流范式，自带零代码 WebUI。
   - **亮点**：既适合新手快速跑通第一个微调实验，也是目前国内企业落地最常用的微调框架之一。

2. **[unslothai/unsloth](https://github.com/unslothai/unsloth)**

   （低显存神器）    

   - **学什么**：通过手写 Triton/CUDA 算子大幅提速并降低显存占用，提供大量开箱即用的 Colab Notebook（含 LoRA 与 GRPO 训练示例）。
   - **亮点**：没有高端显卡时，用免费 Colab 就能动手微调 7B/8B 模型。

3. **[huggingface/peft](https://github.com/huggingface/peft)**

    & 

   **[huggingface/trl](https://github.com/huggingface/trl)**

   （读源码学原理）    

   - **学什么**：如果想知道 LoRA 注入线性层、SFT 数据拼接、DPO/GRPO 损失函数在代码里到底怎么写，这两个官方库是最标准的参考实现。

4. **[volcengine/verl](https://github.com/volcengine/verl)**

   （进阶：大模型 RL 后训练）    

   - **学什么**：面向生产的大模型强化学习框架（整合了 FSDP/Megatron 与 vLLM/SGLang），适合进阶学习推理模型（Reasoning Model）的 GRPO/PPO 分布式训练架构。

------

### **三、Agent 实现 & 应用开发（RAG / Tool Use / Multi-Agent）**

学 Agent 切忌一开始就陷入重型框架的抽象黑盒，推荐 **先手写循环 → 读极简源码 → 再上生产编排框架**。

1. **[datawhalechina/hello-agents](https://github.com/datawhalechina/hello-agents)**

   （中文从零手写 Agent）    

   - **学什么**：不依赖黑盒框架，从零实现 ReAct、Plan-and-Solve、Reflection、记忆模块、上下文工程以及 MCP/A2A 协议。
   - **亮点**：把“Prompt 如何变成自主循环执行”讲得非常透彻。

2. **[huggingface/smolagents](https://github.com/huggingface/smolagents)**

   （极简源码典范）    

   - **学什么**：核心逻辑仅约千行代码，主打 **CodeAgent**（让模型直接写 Python 代码调工具，而非拼脆弱的 JSON）。
   - **亮点**：非常适合花一个下午逐行读完，彻底搞懂一个现代 Agent 引擎的最小闭环。

3. **[anthropics/anthropic-cookbook](https://github.com/anthropics/anthropic-cookbook)**

   （经典设计模式）    

   - **学什么**：官方实战 Notebook，重点看里面的 **Agent Patterns**（Routing、Orchestrator-Workers、Evaluator-Optimizer）和 Tool Use 最佳实践。

4. **[langchain-ai/langgraph](https://github.com/langchain-ai/langgraph)**

   （生产级编排）    

   - **学什么**：把 Agent 建模为**有状态图/状态机**，学习持久化 Checkpoint、多 Agent 协作、错误恢复与 Human-in-the-loop（人工审批介入）。

5. **[langgenius/dify](https://github.com/langgenius/dify)**

   （端到端应用平台）    

   - **学什么**：开源低代码 LLM 应用/RAG/Agent 平台，适合快速搭建原型，也适合参考其产品化与工程架构设计。

------

### **四、推理优化 & 模型部署（Inference & Serving）**

部署分为 **服务端高并发集群部署** 和 **本地/端侧轻量化部署** 两条主线：

1. **[vllm-project/vllm](https://github.com/vllm-project/vllm)**

   （服务端部署事实标准）    

   - **学什么**：高吞吐 OpenAI 兼容服务部署，以及核心优化思想 **PagedAttention**、Continuous Batching、张量并行（TP）。

2. **[sgl-project/sglang](https://github.com/sgl-project/sglang)**

   （新一代高性能推理引擎）    

   - **学什么**：**RadixAttention**（自动前缀 KV 缓存，对多轮对话和 Agent 场景极友好）、高速结构化输出（Constrained Decoding）以及对 DeepSeek/Qwen 等新架构的深度优化。

3. **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)**

   （本地/端侧推理基石）    

   - **学什么**：纯 C/C++ 实现的模型推理，理解 **GGUF 格式** 与 INT4/INT8 等量化技术，让你在普通笔记本 CPU 或苹果 M 系列芯片上也能跑大模型。

4. **[ollama/ollama](https://github.com/ollama/ollama)**

   （本地开发测试工具）    

   - **学什么**：基于 `llama.cpp` 的极简封装，一行命令拉取并运行本地开源模型，做 Agent/微调测试时的最佳本地后端。

------

### **五、综合学习路线图 & 工具指南**

- **[mlabonne/llm-course](https://github.com/mlabonne/llm-course)**：英文社区最全的 LLM 体系路线图，按“基础 → 大模型科学家（训练/微调）→ 大模型工程师（RAG/Agent/部署）”划分，附大量 Colab 实战。
- **[datawhalechina/self-llm](https://github.com/datawhalechina/self-llm)**：中文开源大模型“食用指南”，针对 Qwen、Llama、DeepSeek、GLM 等主流模型整理了保姆级的部署与 LoRA 微调教程。

------

### **上手顺序（避免贪多嚼不烂）**

1. **先跑通全链路直觉**：用 `minimind` 或 `LLMs-from-scratch` 手搓一遍最小模型。
2. **动手改模型能力**：用 `LLaMA-Factory` 或 `unsloth` 在自己的数据上做一次 LoRA / DPO 微调。
3. **把模型部署成服务**：本地先用 `ollama` / `llama.cpp`，上 GPU 服务器后切换 `vLLM` 或 `SGLang`。
4. **构建上层智能体**：跟着 `hello-agents` 手写一个 ReAct + Tool Call 循环，读完 `smolagents` 源码，需要复杂工程落地时再引入 `LangGraph`。