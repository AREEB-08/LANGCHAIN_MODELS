---
title: YouTube Video Analyzer
emoji: 🎬
colorFrom: blue
colorTo: purple
sdk: docker
app_file: app.py
pinned: false
---

<div align="center">

# 🎬 YouTube Video Analyzer

**Paste a YouTube link, then ask questions about the video.**
**Answers come only from the video's own transcript, in any subtitle language.**

[![Live Demo](https://img.shields.io/badge/🤗_Live_Demo-Hugging_Face_Spaces-FFD21E?style=for-the-badge)](https://huggingface.co/spaces/AREEB-08/youtube_video_analyzer)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

</div>

---

## ✨ Features

- 🔗 **Any YouTube link**: paste a normal or short (`youtu.be`) link and the video ID is extracted automatically
- 🌍 **Pick the subtitle language**: the app lists every transcript the video has, such as Hindi, English, Urdu or Arabic
- 🎬 **Live transcript**: the transcript streams word by word in the left panel
- 🔤 **Auto-translation**: transcript chunks are translated to English, so you can ask in English about non-English videos
- 🧠 **Semantic search**: multilingual embeddings in FAISS with **MMR** retrieval for relevant, non-repetitive context
- 💬 **Grounded answers**: the LLM answers only from the transcript and says *"I could not find the answer in the video transcript."* otherwise
- 🧹 **One-click reset** to start over with a new video

---

## ⚙️ How It Works

```mermaid
flowchart LR
    U([🔗 YouTube URL]) --> T[Fetch transcript<br/>in chosen language]
    T --> C[Split into chunks<br/>800 chars / 150 overlap]
    C --> TR[Translate chunks<br/>to English]
    TR --> V[(FAISS index<br/>multilingual-e5-base)]
    Q([❓ Your question]) --> M[MMR retriever<br/>k=4, fetch_k=20]
    V --> M
    M --> P[Prompt: answer only<br/>from the context]
    P --> L[LLM via OpenRouter]
    L --> A([✅ Answer])
```

The question-answering step is a single LangChain (LCEL) chain:

```python
chain = (
    RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    })
    | prompt
    | model
    | StrOutputParser()
)
```

---

## 🧰 Tech Stack

| Part | Tool |
|------|------|
| **UI** | Streamlit |
| **Transcripts** | `youtube-transcript-api` |
| **Translation** | `deep-translator` (Google Translate) |
| **Embeddings** | HuggingFace `intfloat/multilingual-e5-base` |
| **Vector store** | FAISS |
| **LLM** | OpenRouter (`openrouter/free`) through LangChain's `ChatOpenAI` |
| **Deployment** | Docker on Hugging Face Spaces |

---

## 🚀 Run Locally

### 1. Get the code

```bash
git clone https://github.com/AREEB-08/LANGCHAIN_MODELS.git
cd LANGCHAIN_MODELS/6.YOUTUBE_CHATBOT/STREAMLIT_UI
```

### 2. Install dependencies

```bash
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Add your API key

Create a `.env` file next to `app.py`. You can get a free key at [openrouter.ai](https://openrouter.ai/keys).

```env
OPENROUTER_API_KEY=your_key_here
```

### 4. Start the app

```bash
streamlit run app.py
```

> The first transcript takes a little longer, because the embedding model is downloaded once.

### 🐳 Or run with Docker

```bash
docker build -t youtube-video-analyzer .
docker run -p 7860:7860 -e OPENROUTER_API_KEY=your_key_here youtube-video-analyzer
```

Then open http://localhost:7860.

> Pass the key with `-e` as shown. Don't keep a `.env` file in this folder when building, because `COPY . /app` would copy it into the image.

---

## ☁️ Deploy on Hugging Face Spaces

1. Create a new Space with the **Docker** SDK.
2. In the Space, open **Settings → Variables and secrets** and add a secret named `OPENROUTER_API_KEY`.
3. Push the contents of this folder to the Space repository. The settings block at the top of this README configures the Space.

---

## 📂 Files

```text
STREAMLIT_UI/
├── app.py                  # Streamlit app: transcript → translate → FAISS → Q&A
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container for Hugging Face Spaces (port 7860)
├── .streamlit/config.toml  # Streamlit server settings
└── README.md
```

The step-by-step prototype of this pipeline is the notebook [`../1.ipynb`](../1.ipynb).

---

## ⚠️ Limitations

- Works only for videos that have subtitles (manual or auto-generated).
- Uses free OpenRouter models, so answer speed and quality can vary.
- Answers are limited to what is said in the video, by design.

---

<div align="center">

Part of my **[LangChain & LangGraph learning repo](https://github.com/AREEB-08/LANGCHAIN_MODELS)**

Built by **AREEB-08**

[![GitHub](https://img.shields.io/badge/GitHub-AREEB--08-181717?style=for-the-badge&logo=github)](https://github.com/AREEB-08)
[![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-AREEB--08-FFD21E?style=for-the-badge)](https://huggingface.co/AREEB-08)

</div>
