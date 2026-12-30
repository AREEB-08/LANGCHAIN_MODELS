import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
import time
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
import os
from deep_translator import GoogleTranslator
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser


st.title("🎬 YouTube Video Analyzer")
#  Session state initialization
# -----------------------------
if "transcript" not in st.session_state:
    st.session_state.transcript = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None


# API setup
from dotenv import load_dotenv
load_dotenv()  # reads OPENROUTER_API_KEY from your .env file

model = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    model="openrouter/free",
    temperature=0.7,
)

# -----------------------------
#  Utility Functions (Pipeline Order)
# -----------------------------

#  1. Extract YouTube video ID from URL
def extract_video_id(url):
    """
    Extracts the unique video ID from a YouTube URL.
    Example:
    https://www.youtube.com/watch?v=abcd1234xyz → abcd1234xyz
    """
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11})"
    match = re.search(pattern, url)
    return match.group(1) if match else None


#  2. Stream transcript text (for UI display)
def stream_text(transcript):
    """
    Streams transcript text word-by-word for better UI experience.
    Used in Streamlit to simulate live output.
    """
    for snippet in transcript:
        yield snippet.text + " "
        time.sleep(0.02)


#  3. Convert transcript → chunked documents
def split_text(transcript):
    """
    Combines transcript and splits into smaller chunks.
    These chunks are later used for embeddings.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    # Combine all subtitle lines into one text
    text = " ".join(snippet.text for snippet in transcript)

    # Convert into LangChain Document objects
    return splitter.create_documents([text])


#  4. Translate text → English
def translate_to_english(text):
    """
    Translates any language text into English.
    Important because user queries are in English.
    """
    try:
        return GoogleTranslator(source='auto', target='en').translate(text)
    except Exception:
        return text  # fallback if translation fails


# 5. Create embedding model
def make_embeddings():
    """
    Loads embedding model.
    Converts text → numerical vectors for similarity search.
    """
    return HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-base"
    )


#  6. Create FAISS vector database
def create_vector_store(chunks, embedding):
    """
    Stores embedded chunks inside FAISS index.
    Enables fast similarity search.
    """
    return FAISS.from_documents(chunks, embedding)


#  7. Create retriever from vector DB
def make_retriever(vector_store):
    """
    Converts vector store into retriever.
    Uses MMR (Max Marginal Relevance) for better diversity.
    """
    return vector_store.as_retriever(
        search_type='mmr',
        search_kwargs={
            "k": 4,
            "fetch_k": 20,
            "lambda_mult": 0.7
        }
    )


#  8. Format retrieved documents → context string
def format_docs(retrieved_docs):
    """
    Combines retrieved documents into a single context string.
    This is passed to the LLM.
    """
    return "\n\n".join(doc.page_content for doc in retrieved_docs)
# -----------------------------
# Layout
# -----------------------------

col1, col2 = st.columns(2)

# -----------------------------
# LEFT SIDE (Transcript)
# -----------------------------
with col1:

    youtube_url = st.text_input("Enter YouTube link")
    video_id = extract_video_id(youtube_url) if youtube_url else None

    ytt_api = YouTubeTranscriptApi()

    if video_id:
        try:
            transcript_list = ytt_api.list(video_id)

            languages = {
                t.language.upper(): t.language_code
                for t in transcript_list
            }

            youtube_lan = st.selectbox("Select language", list(languages.keys()))

        except Exception as e:
            st.error(f"Error fetching languages: {e}")
            youtube_lan = None
    else:
        youtube_lan = None

    #  Button
    if st.button("Get Transcript"):

        if not video_id:
            st.error("Invalid YouTube URL ❌")

        elif not youtube_lan:
            st.error("Please select a language ❌")

        else:
            try:
                # Fetch transcript
                transcript = ytt_api.fetch(
                    video_id,
                    languages=[languages[youtube_lan]]
                )

                #  Store in session
                st.session_state.transcript = transcript

                #  Chunking
                chunks = split_text(transcript)

                # Translation
                translated_docs = []
                for chunk in chunks:
                    translated_text = translate_to_english(chunk.page_content)
                    chunk.page_content = translated_text
                    translated_docs.append(chunk)

                #  Embedding + Vector DB
                embedding = make_embeddings()
                vector_store = create_vector_store(translated_docs, embedding)

                st.session_state.vector_store = vector_store

            except Exception as e:
                st.error(f"Error: {e}")

    # ALWAYS SHOW TRANSCRIPT (IMPORTANT FIX)
    if st.session_state.transcript is not None:

        transcript = st.session_state.transcript

        container = st.container(border=True)
        with container:
            st.success("Streaming transcript... 🎬")
        st.write_stream(stream_text(transcript))

        
# -----------------------------
# -----------------------------
# RIGHT SIDE (Q&A)
# -----------------------------
with col2:
    st.subheader("💬 Ask Question")

    # ❓ Input (disabled until transcript loaded)
    input_query = st.text_input(
        "Enter your question",
        disabled=("vector_store" not in st.session_state)
    )

    if input_query:

        #  Step 1: Load vector store
        vector_store = st.session_state.vector_store

        #  Step 2: Create retriever
        retriever = make_retriever(vector_store)

        #  Step 3: Prompt template
        prompt = PromptTemplate(
            template="""
                        You are an AI assistant that answers questions about a YouTube video.

                        Instructions:
                        - Use ONLY the transcript context provided.
                        - Do NOT use outside knowledge.
                        - If answer not found, say:
                        "I could not find the answer in the video transcript."

                        Context:
                        {context}

                        Question:
                        {question}

                        Answer:
                        """,
            input_variables=["context", "question"]
        )

        # Step 4: Build LCEL chain
        chain = (
            RunnableParallel({
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough()
            })
            | prompt
            | model
            | StrOutputParser()
        )

        #  Step 5: Run chain
        answer = chain.invoke(input_query)

        #  Step 6: Output
        st.write(answer)

    
    #  Clear Button
    if st.button("🧹 Clear All"):
        st.session_state.clear()
        st.rerun()

