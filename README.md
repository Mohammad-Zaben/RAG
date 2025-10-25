# 🚀 RAG System - TechFlow Solutions

A complete Retrieval-Augmented Generation (RAG) system for intelligent question answering using a local knowledge base.

## 📋 Overview

This project is an intelligent Q&A system using:
- **ChromaDB** for vector storage and retrieval
- **Google Gemini** for embeddings and response generation
- **LangChain** for text processing
- **FastAPI** for REST API interface

## 🏗️ Project Structure

```
rag_project/
├── api/                      # API interface
│   ├── main.py              # FastAPI application
│   └── schemas.py           # Pydantic models
├── config/                   # Configuration
│   └── settings.py          # Centralized settings
├── data/                     # Data storage
│   ├── raw/                 # Raw documents
│   │   ├── en/             # English documents
│   │   └── ar/             # Arabic documents
│   └── chroma_db/          # ChromaDB database
├── src/                      # Source code
│   ├── step1_loader.py      # Document loading
│   ├── step2_processor.py   # Text processing & chunking
│   ├── step3_embedder.py    # Embedding generation
│   ├── step4_storage.py     # Vector storage
│   ├── step5_retriever.py   # Document retrieval
│   ├── step6_generator.py   # Response generation
│   ├── indexing_pipeline.py # Full indexing pipeline
│   └── query_pipeline.py    # Interactive query interface
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
└── run.py                   # Application runner
```

## 🔧 Setup & Installation

### 1. Clone Repository
```bash
git clone <your-repo-url>
cd rag_project
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the project root:
```env
# API Keys
GOOGLE_API_KEY=your_google_api_key_here
OPENAI_API_KEY=your_openai_key_here  # Optional
ANTHROPIC_API_KEY=your_anthropic_key_here  # Optional

# LLM Provider (gemini, openai, or anthropic)
LLM_PROVIDER=gemini
```

### 5. Prepare Documents
Place your `.txt` documents in:
- `data/raw/en/` for English documents
- `data/raw/ar/` for Arabic documents

## 🚀 Usage

### Step 1: Index Documents
Run the indexing pipeline to process and store documents:
```bash
python src/indexing_pipeline.py
```

This will:
1. Load all documents from `data/raw/`
2. Split them into chunks
3. Generate embeddings using Gemini
4. Store in ChromaDB

### Step 2: Query System
Start the interactive chat interface:
```bash
python src/query_pipeline.py
```
