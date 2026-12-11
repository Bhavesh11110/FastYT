# ▶️ Fast YT

> **A RAG-powered YouTube video question-answering system.**

Fast YT extracts YouTube transcripts, builds a FAISS vector index, and uses semantic retrieval with LLMs to answer user queries based on video content.

## ⚡ Features

- YouTube transcript extraction
- Recursive text chunking
- Gemini-based text embeddings
- FAISS vector indexing
- Multi-Query Retrieval
- Maximal Marginal Relevance (MMR)
- Context-aware response generation
- Interactive Streamlit interface

## 🏗️ Architecture

```text
YouTube URL
    ↓
Transcript Extraction
    ↓
Text Splitting
    ↓
Gemini Embeddings
    ↓
FAISS Vector Store
    ↓
Multi-Query Retrieval
    ↓
MMR Search
    ↓
Context + Query
    ↓
Groq LLM
    ↓
Generated Response
```

## 🛠️ Tech Stack

`Python` `LangChain` `Streamlit` `FAISS` `Gemini API` `Groq API` `YouTube Transcript API`

## 🚀 Installation

**1. Clone the repository**

```bash
git clone https://github.com/Bhavesh11110/FastYT.git
cd FastYT
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

Linux/macOS:
```bash
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure environment variables**

Create a `.env` file:

```env
GOOGLE_API_KEY=your_google_api_key
GROQ_API_KEY=your_groq_api_key
```

**5. Run the application**

```bash
streamlit run app.py
```

## 🔒 Security

- Store credentials in environment variables.
- Never commit `.env` or API keys.
- Add generated vector indexes and virtual environments to `.gitignore` where appropriate.

---

**Built with Python | LangChain | FAISS **
