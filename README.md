<div align="center">

# 🦜🔗 LangChain & LangGraph: From First Prompt to AI Agents

**A hands-on, step-by-step learning journey through building LLM applications in Python:**
**prompts → chains → RAG → tools → agents with memory → Corrective RAG.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agents-FF6F00?style=for-the-badge)](https://langchain-ai.github.io/langgraph/)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-LLMs-6566F1?style=for-the-badge)](https://openrouter.ai/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)

</div>

---

## 📑 Table of Contents

- [About](#-about)
- [Learning Roadmap](#-learning-roadmap)
- [Featured Projects](#-featured-projects)
- [Memory in LangGraph](#-memory-in-langgraph)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
- [Project Structure](#-project-structure)
- [Security](#-security)
- [Acknowledgements](#-acknowledgements)
- [Author](#-author)

---

## 📖 About

This repository is my personal lab for learning **LangChain** and **LangGraph**. Each numbered folder is one
milestone. It starts with a single LLM call and builds up to **multi-node agent graphs** with tools,
persistence, short- and long-term memory, and a full **Corrective RAG (CRAG)** pipeline.

Most examples talk to LLMs through **[OpenRouter](https://openrouter.ai/)** using LangChain's OpenAI-compatible
`ChatOpenAI` client, so you can swap between many models (including free ones) by changing a single string:

```python
model = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    model="openrouter/free",
    temperature=0.7,
)
```

---

## 🗺️ Learning Roadmap

| # | Module | What it covers | Key concepts |
|:-:|--------|----------------|--------------|
| 1 | [`1.LLMs`](1.LLMs) | Your first LLM call | `ChatOpenAI`, `.env` config with `python-dotenv` |
| 2 | [`2.chatmodels`](2.chatmodels) | Chat models via OpenRouter | OpenAI-compatible endpoints, `HumanMessage` |
| 3 | [`3.EMBEDDING_MODEL`](3.EMBEDDING_MODEL) | Embedding models | 🚧 *Work in progress* |
| 4 | [`4.LLM_CHAINS`](4.LLM_CHAINS) | Composing chains | `LLMChain`, `RunnableSequence`, parallel chains, `RunnableBranch` |
| 5 | [`5.RAG`](5.RAG) | Retrieval-Augmented Generation basics | `TextLoader`, Chroma & FAISS, HuggingFace embeddings, similarity search, **MMR** retrievers |
| 6 | [`6.YOUTUBE_CHATBOT`](6.YOUTUBE_CHATBOT) | Chat with any YouTube video | Transcript loading, translation, FAISS + MMR retrieval, Streamlit app deployed on Hugging Face ([live demo](https://huggingface.co/spaces/AREEB-08/youtube_video_analyzer)) |
| 7 | [`7.TOOLS`](7.TOOLS) | Tool calling | `@tool`, tool schemas, `bind_tools`, manual tool-call loop |
| 8 | [`8.LangGraph`](8.LangGraph) | Stateful agent graphs | `StateGraph`, conditional edges, checkpointers, subgraphs, `ToolNode`, memory |
| 9 | [`9.langsmith-masterclass`](9.langsmith-masterclass) | Observability & tracing | LangSmith tracing for chains, PDF RAG (v1–v4), a ReAct agent and LangGraph *(based on the CampusX course)* |
| 10 | [`10.BLOG_WRITING_AGENT`](10.BLOG_WRITING_AGENT) | Orchestrator–worker agent | Structured output planning, `Send` API fan-out, reducers. 🚧 *In progress* |
| 11 | [`11.CRAG`](11.CRAG) | **Corrective RAG** | LLM-graded retrieval, knowledge refinement, web-search fallback |

### 🔀 Inside `8.LangGraph`

| Notebook | Topic |
|----------|-------|
| `1.langgraph` | Environment setup & core imports |
| `8.langgraph_tweet_gen` | 🐦 **Evaluator–optimizer loop**: generate → critique → improve a tweet |
| `9.sample_chatbot` | 💬 Chatbot with `add_messages` reducer and `MemorySaver` threads |
| `10.persistence` | 💾 Checkpointing, state history and **time travel** (replay from a checkpoint) |
| `18.langgraph_tools` | 🛠️ **Tool-using agent**: DuckDuckGo search, calculator, live stock prices |
| `22.subgraph` | 🧩 **Subgraphs**: parent graph answers, child graph translates to Hindi |
| `24.lstm_stm_langraph` | 🧠 **Short-term memory**: Postgres persistence, message trimming, summarization |
| `25.lstm` | 🗄️ **Long-term memory**: `InMemoryStore` namespaces and a personalized assistant |

---

## ⭐ Featured Projects

### 1. Corrective RAG (CRAG): [`11.CRAG`](11.CRAG)

A self-correcting RAG pipeline built with LangGraph. An LLM **grades every retrieved chunk**. If none are
good enough, the graph **falls back to live web search** before answering.

```mermaid
flowchart LR
    Q([❓ Question]) --> R[Retrieve<br/>FAISS top-4]
    R --> E{LLM grades<br/>each chunk}
    E -- "any score > 0.7<br/>CORRECT" --> F[Refine<br/>sentence-level filter]
    E -- "all scores < 0.3<br/>INCORRECT" --> W[🌐 Tavily<br/>web search]
    E -- "otherwise<br/>AMBIGUOUS" --> A([⚠️ Ambiguous])
    W --> F
    F --> G[Generate answer]
    G --> O([✅ Answer])
```

- **Ingestion:** research-paper PDFs → `PyMuPDFLoader` → `RecursiveCharacterTextSplitter` (900 / 150)
- **Embeddings:** `intfloat/multilingual-e5-base` stored in **FAISS**
- **Evaluator:** structured output (`score`, `reason`) with upper/lower thresholds
- **Refinement:** splits context into sentences and keeps only those an LLM judge marks relevant
- **Fallback:** Tavily search results become documents for the same refine → generate path

### 2. YouTube Video Analyzer, live on Hugging Face: [`6.YOUTUBE_CHATBOT`](6.YOUTUBE_CHATBOT)

[![Live Demo](https://img.shields.io/badge/🤗_Live_Demo-Hugging_Face_Spaces-FFD21E?style=for-the-badge)](https://huggingface.co/spaces/AREEB-08/youtube_video_analyzer)

Paste a YouTube link, pick one of the video's subtitle languages, and ask questions about it. Answers come
**only from the video's transcript**, even when the video isn't in English.

```mermaid
flowchart LR
    U([🔗 YouTube URL]) --> T[Fetch transcript<br/>in chosen language]
    T --> C[Chunk<br/>800 / 150]
    C --> TR[Translate chunks<br/>to English]
    TR --> V[(FAISS<br/>multilingual-e5-base)]
    Q([❓ Question]) --> M[MMR retriever]
    V --> M
    M --> L[LLM via OpenRouter]
    L --> A([✅ Answer])
```

- **Notebook** (`1.ipynb`): the step-by-step prototype, from transcript to chunks, FAISS, MMR retrieval, prompt and answer
- **App** (`STREAMLIT_UI/`): Streamlit UI with a subtitle-language picker, streaming transcript view and a reset button, packaged with Docker for Hugging Face Spaces

### 3. Tweet Generator with Self-Critique: [`8.LangGraph/8.langgraph_tweet_gen`](8.LangGraph/8.langgraph_tweet_gen)

An **evaluator–optimizer** agent loop. One LLM writes, a "ruthless critic" LLM grades with structured output,
and an optimizer rewrites the tweet until it's approved or the iteration limit is reached.

```mermaid
flowchart LR
    S([Topic]) --> G[✍️ Generate tweet]
    G --> E{🧐 Evaluate}
    E -- approved / max iterations --> D([✅ Done])
    E -- needs improvement --> O[🔧 Optimize]
    O --> E
```

### 4. Tool-Using Agent: [`8.LangGraph/18.langgraph_tools`](8.LangGraph/18.langgraph_tools)

A ReAct-style chatbot that decides when to call tools, using `ToolNode` and `tools_condition`:

- 🔎 **DuckDuckGo** web search
- 🧮 **Calculator** (add / sub / mul / div with error handling)
- 📈 **Stock price** lookup via the Alpha Vantage API
- 📊 Runs traced in **LangSmith**

### 5. Blog Writing Agent (🚧 in progress): [`10.BLOG_WRITING_AGENT`](10.BLOG_WRITING_AGENT)

An **orchestrator–worker** design. An orchestrator plans 5–7 sections as a Pydantic `Plan`, the `Send` API fans
out one worker per section, and an `operator.add` reducer stitches the sections into the final blog.

---

## 🧠 Memory in LangGraph

| Technique | Where | How it works |
|-----------|-------|--------------|
| **Checkpointing & time travel** | `10.persistence` | `InMemorySaver`, `get_state_history()`, replay from a `checkpoint_id` |
| **Persistent short-term memory** | `24.lstm_stm_langraph/first.ipynb` | `PostgresSaver` on Docker, isolated conversations per `thread_id` |
| **Message trimming** | `24.lstm_stm_langraph/second.ipynb` | `trim_messages` keeps the latest messages within a token budget |
| **Summarization memory** | `24.lstm_stm_langraph/third_memory.ipynb` | Summarizes after 6 messages, deletes old ones with `RemoveMessage` |
| **Long-term memory** | `25.lstm` | `InMemoryStore` namespaces per user, injected into a personalized system prompt |

---

## 🧰 Tech Stack

| Category | Tools |
|----------|-------|
| **Frameworks** | LangChain, LangGraph, LangSmith |
| **LLM access** | OpenRouter, OpenAI |
| **Embeddings** | HuggingFace (`all-mpnet-base-v2`, `multilingual-e5-base`) |
| **Vector stores** | Chroma, FAISS |
| **Tools & search** | Tavily, DuckDuckGo, Alpha Vantage |
| **Persistence** | PostgreSQL (Docker), in-memory checkpointers & stores |
| **UI & deployment** | Streamlit, Docker, Hugging Face Spaces |
| **Data validation** | Pydantic (structured outputs) |
| **Environment** | Python 3.12, Jupyter, python-dotenv |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/AREEB-08/LANGCHAIN_MODELS.git
cd LANGCHAIN_MODELS
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your API keys

Copy the template and fill in your own keys:

```bash
cp .env.example .env
```

| Variable | Needed for |
|----------|-----------|
| `OPENROUTER_API_KEY` | Almost every notebook |
| `OPENAI_API_KEY` | `1.LLMs` |
| `TAVILY_API_KEY` | `11.CRAG` web search |
| `ALPHAVANTAGE_API_KEY` | Stock price tool in `18.langgraph_tools` |
| `WEATHERSTACK_API_KEY` | Weather tool in `9.langsmith-masterclass/4_agent.py` |
| `LANGCHAIN_API_KEY` | *(optional)* LangSmith tracing |

### 5. (Optional) Start PostgreSQL for persistent memory

Needed only for `8.LangGraph/24.lstm_stm_langraph/first.ipynb`:

```bash
cd 8.LangGraph/24.lstm_stm_langraph
docker compose up -d      # Postgres on localhost:5442
```

### 6. Run

```bash
# Python scripts
python 4.LLM_CHAINS/3.llm_parallel_chain.py

# Notebooks
jupyter notebook

# YouTube Video Analyzer app
streamlit run 6.YOUTUBE_CHATBOT/STREAMLIT_UI/app.py
```

---

## 📂 Project Structure

```text
LANGCHAIN_MODELS/
├── 1.LLMs/                    # First LLM call
├── 2.chatmodels/              # Chat models via OpenRouter
├── 3.EMBEDDING_MODEL/         # (WIP) Embedding models
├── 4.LLM_CHAINS/              # Sequential, parallel & branching chains
├── 5.RAG/                     # Loaders, vector DBs, retrievers (+ persisted Chroma store)
├── 6.YOUTUBE_CHATBOT/         # YouTube video Q&A: notebook + Streamlit app (Hugging Face)
├── 7.TOOLS/                   # Custom tools & tool calling
├── 8.LangGraph/
│   ├── 1.langgraph/           # Setup
│   ├── 8.langgraph_tweet_gen/ # Evaluator–optimizer loop
│   ├── 9.sample_chatbot/      # Chatbot with memory
│   ├── 10.persistence/        # Checkpoints & time travel
│   ├── 18.langgraph_tools/    # Tool-using agent
│   ├── 22.subgraph/           # Subgraphs
│   ├── 24.lstm_stm_langraph/  # Short-term memory (+ docker-compose for Postgres)
│   └── 25.lstm/               # Long-term memory
├── 9.langsmith-masterclass/   # LangSmith course reference
├── 10.BLOG_WRITING_AGENT/     # (WIP) Orchestrator–worker blog agent
├── 11.CRAG/                   # Corrective RAG
├── .env.example               # API key template
└── requirements.txt
```

---

## 🔐 Security

- API keys are **never hardcoded**. Every script and notebook reads them from a local `.env` file with `load_dotenv()`.
- `.env` is listed in `.gitignore`. Only `.env.example` (no real values) is committed.
- If you fork this repo, keep your own keys in `.env` and never paste them into notebook cells, because cell outputs get committed too.

---

## 🙏 Acknowledgements

- [LangChain](https://python.langchain.com/) & [LangGraph](https://langchain-ai.github.io/langgraph/) documentation
- [CampusX](https://github.com/campusx-official) for the LangSmith masterclass material in `9.langsmith-masterclass`
- [OpenRouter](https://openrouter.ai/) for easy access to many LLMs

---

## 👤 Author

<div align="center">

**AREEB-08**

[![GitHub](https://img.shields.io/badge/GitHub-AREEB--08-181717?style=for-the-badge&logo=github)](https://github.com/AREEB-08)

⭐ *If this repo helped you learn LangChain or LangGraph, consider giving it a star!*

</div>
