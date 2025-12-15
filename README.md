# Hakim - Document RAG System

A Retrieval-Augmented Generation (RAG) system that enables users to query documents using AWS Bedrock LLMs.

## Features

- Load and process DOC/DOCX/PDF/TXT files
- Vector-based document retrieval using FAISS or ChromaDB
- Query documents using AWS Bedrock (Claude, Titan)
- Command-line interface for document ingestion and querying

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure AWS credentials:**
   ```bash
   cp .env.example .env
   # Edit .env with your AWS credentials
   ```

3. **Prepare documents:**
   ```bash
   mkdir -p documents
   # Place your .doc or .docx files in the documents/ directory
   ```

## Usage

### Ingest Documents
```bash
python -m hakim.cli ingest documents/your_document.docx
```

### Query Documents
```bash
python -m hakim.cli query "What is the main topic of the document?"
```

### Interactive Mode
```bash
python -m hakim.cli interactive
```

## Architecture

- **Document Loader**: Processes DOC/DOCX files and splits them into chunks
- **Vector Store**: Stores document embeddings using FAISS or ChromaDB
- **Bedrock Integration**: Uses AWS Bedrock for embeddings and text generation
- **RAG Pipeline**: Retrieves relevant chunks and generates contextual answers

## Configuration

See `.env.example` for all available configuration options.
