# 🎬 YouTube RAG Chatbot

An AI-powered YouTube chatbot that allows users to ask questions about YouTube videos and receive context-aware answers using Retrieval-Augmented Generation (RAG).

Instead of watching an entire video, users can simply provide a YouTube video and interact with its content through natural language questions.

## 🚀 Features

- Extracts transcripts from YouTube videos.
- Splits transcripts into smaller chunks using text splitting.
- Generates text embeddings using Hugging Face.
- Stores and retrieves embeddings using FAISS vector database.
- Uses semantic similarity search to find relevant information.
- Generates context-aware responses using Google Gemini API.
- Interactive chatbot interface built with Streamlit.
- Answers questions based on the video transcript.

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Frontend:** Streamlit
- **LLM:** Google Gemini
- **Framework:** LangChain
- **Embeddings:** Hugging Face
- **Vector Database:** FAISS
- **Data Source:** YouTube Transcripts

## ⚙️ How It Works

1. User provides a YouTube video URL.
2. The application extracts the video's transcript.
3. The transcript is divided into smaller chunks.
4. Hugging Face generates embeddings for each chunk.
5. FAISS stores the embeddings for efficient similarity search.
6. When a user asks a question, relevant transcript chunks are retrieved.
7. Google Gemini generates an answer using the retrieved context.

## 📂 Project Structure

```text
RAG-yt-chatbot/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/srivastavasameer1827-svg/RAG-yt-chatbot.git
```

### 2. Navigate to the project directory

```bash
cd RAG-yt-chatbot
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Key

Create a `.env` file in the root directory:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
```

Never upload your `.env` file to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

## 🎯 Objective

The objective of this project is to demonstrate the practical implementation of Retrieval-Augmented Generation (RAG), vector databases, semantic search, embeddings, and Large Language Models in a real-world application.

## 👨‍💻 Author

**Sameer Srivastava**

B.Tech – Computer Science and Engineering (Data Science)

GitHub: https://github.com/srivastavasameer1827-svg
