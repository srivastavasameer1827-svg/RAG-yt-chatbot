
import os
import re
from urllib.parse import urlparse, parse_qs

import streamlit as st
from dotenv import load_dotenv

from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound
)

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser



load_dotenv()


st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🎬",
    layout="wide"
)



MODEL_NAME = "gemini-3.8-flash"



PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a YouTube video assistant.

        Answer questions using ONLY the transcript excerpts
        provided below.

        If the answer is not available in the transcript,
        clearly say that you don't know.

        Do not make up information.
        Keep your answers clear and easy to understand.

        Transcript:
        {context}
        """
    ),
    ("human", "{question}")
])


def extract_video_id(url):

    url = url.strip()

    id_pattern = r"[0-9A-Za-z_-]{11}"

    # Handle a video ID pasted directly
    if re.fullmatch(id_pattern, url):
        return url

    parsed_url = urlparse(url)

    host = (parsed_url.hostname or "").lower()
    host = host.removeprefix("www.").removeprefix("m.")

    video_id = ""

    if host == "youtu.be":
        video_id = parsed_url.path.lstrip("/")[:11]

    elif host in ("youtube.com", "music.youtube.com"):

        if parsed_url.path == "/watch":
            video_id = parse_qs(parsed_url.query).get("v", [""])[0]

        else:
            match = re.match(
                rf"/(?:embed|shorts|live|v)/({id_pattern})",
                parsed_url.path
            )

            video_id = match.group(1) if match else ""

    return video_id if re.fullmatch(id_pattern, video_id) else None


@st.cache_data(show_spinner=False)
def fetch_transcript(video_id):

    youtube = YouTubeTranscriptApi()

    try:
        transcript = youtube.fetch(
            video_id,
            languages=["en", "en-US", "en-GB"]
        )

    except NoTranscriptFound:
       
        transcript_list = youtube.list(video_id)
        transcript = next(iter(transcript_list)).fetch()

    return " ".join(
        segment.text for segment in transcript.snippets
    )


@st.cache_resource(show_spinner=False)
def get_embeddings():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return embeddings


@st.cache_resource(show_spinner=False)
def build_vector_store(video_id, transcript):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.create_documents([transcript])

    vector_store = FAISS.from_documents(
        chunks,
        get_embeddings()
    )

    return vector_store

def get_api_key():
    return (
        st.secrets.get("GOOGLE_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )


@st.cache_resource(show_spinner=False)
def get_chat_model():

    api_key = get_api_key()

    if not api_key:
        raise ValueError("Gemini API key not found.")

    model = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        temperature=0.3,
        max_output_tokens=512
    )

    return model


def answer_question(question, vector_store, k):

    relevant_docs = vector_store.similarity_search(
        question,
        k=k
    )
    
    context = "\n\n".join(
        doc.page_content for doc in relevant_docs
    )

    
    chain = (
        PROMPT
        | get_chat_model()
        | StrOutputParser()
    )

    response = chain.invoke({
        "context": context,
        "question": question
    })

    return response, relevant_docs



st.session_state.setdefault("vector_store", None)
st.session_state.setdefault("video_id", None)
st.session_state.setdefault("messages", [])



with st.sidebar:

    st.subheader("Settings")

    top_k = st.slider(
        "Transcript chunks to retrieve",
        min_value=2,
        max_value=8,
        value=4
    )

    st.subheader("Load a YouTube video")

    url = st.text_input("Paste YouTube URL")

    if st.button(
        "Process Video",
        type="primary",
        use_container_width=True
    ):

        video_id = extract_video_id(url) if url else None

        if not url:
            st.warning("Please paste a YouTube URL.")

        elif not video_id:
            st.error("Invalid YouTube URL.")

        else:

            with st.spinner("Processing video..."):

                try:
                    transcript = fetch_transcript(video_id)

                    st.session_state.vector_store = build_vector_store(
                        video_id,
                        transcript
                    )

                    st.session_state.video_id = video_id
                    st.session_state.messages = []

                    st.success("Video processed successfully!")

                except TranscriptsDisabled:
                    st.error("Captions are disabled for this video.")

                except NoTranscriptFound:
                    st.error("No transcript found for this video.")

                except Exception as e:
                    st.error(f"Error processing video: {e}")

    
    if st.session_state.video_id:

        st.video(
            f"https://www.youtube.com/watch?v={st.session_state.video_id}"
        )


# Main application
st.title("🎬 YouTube RAG Chatbot")

st.caption(
    "Upload a YouTube video through its URL and ask questions "
    "about its content."
)


if not os.getenv("GOOGLE_API_KEY"):

    st.error(
        "Gemini API key not found. "
        "Please add GOOGLE_API_KEY to your .env file."
    )

    st.stop()



if st.session_state.vector_store is None:

    st.info("Paste a YouTube URL in the sidebar to get started.")

    st.stop()



for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("View transcript excerpts"):

                for index, excerpt in enumerate(
                    message["sources"], 1
                ):

                    st.markdown(
                        f"**Excerpt {index}**\n\n{excerpt}"
                    )



question = st.chat_input(
    "Ask something about the video..."
)


if question:

 
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)


    
    with st.chat_message("assistant"):

        with st.spinner("Gemini is thinking..."):

            try:

                reply, docs = answer_question(
                    question,
                    st.session_state.vector_store,
                    top_k
                )

                sources = [
                    doc.page_content for doc in docs
                ]

            except Exception as e:

                reply = f"Error generating answer: {e}"
                sources = []

        st.markdown(reply)

       
        if sources:

            with st.expander("View transcript excerpts"):

                for index, excerpt in enumerate(sources, 1):

                    st.markdown(
                        f"**Excerpt {index}**\n\n{excerpt}"
                    )


    
    st.session_state.messages.append({
        "role": "assistant",
        "content": reply,
        "sources": sources
    })

