"""Document loading and processing utilities."""

import os
import zipfile
from pathlib import Path
from typing import List

import docx2txt
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from hakim.config import config


class DocumentLoader:
    """Load and process documents from various formats."""

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def load_document(self, file_path: str) -> List[dict]:
        """
        Load a document and split it into chunks.

        Args:
            file_path: Path to the document file

        Returns:
            List of document chunks with metadata
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        # Load based on file extension and actual format
        if file_path.suffix.lower() in [".docx", ".doc"]:
            docs = self._load_doc_or_docx(str(file_path))
        elif file_path.suffix.lower() == ".pdf":
            docs = self._load_pdf(str(file_path))
        elif file_path.suffix.lower() == ".txt":
            docs = self._load_txt(str(file_path))
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

        # Split into chunks
        chunks = self.text_splitter.split_documents(docs)

        # Add chunk metadata
        processed_chunks = []
        for i, chunk in enumerate(chunks):
            processed_chunks.append(
                {
                    "content": chunk.page_content,
                    "metadata": {
                        "source": str(file_path.name),
                        "chunk_id": i,
                        "total_chunks": len(chunks),
                        **chunk.metadata,
                    },
                }
            )

        return processed_chunks

    def _load_doc_or_docx(self, file_path: str):
        """
        Load DOC or DOCX file, detecting the format automatically.
        
        DOCX files are ZIP archives, while DOC files are binary.
        We detect by trying to open as ZIP first.
        """
        # Try to detect if it's actually a DOCX (ZIP-based) or old DOC format
        is_docx = False
        try:
            with zipfile.ZipFile(file_path, 'r') as zip_ref:
                # If we can open it as a ZIP and it has the right structure, it's DOCX
                if 'word/document.xml' in zip_ref.namelist():
                    is_docx = True
        except zipfile.BadZipFile:
            # Not a ZIP file, so it's likely an old .doc file
            is_docx = False
        
        # Extract text using docx2txt which handles both formats
        try:
            text = docx2txt.process(file_path)
            if not text or not text.strip():
                raise ValueError(f"No text content extracted from {file_path}")
            
            # Return as LangChain Document
            return [Document(page_content=text, metadata={"source": file_path})]
        except Exception as e:
            # More informative error message
            file_type = "DOCX" if is_docx else "DOC"
            raise ValueError(
                f"Failed to load {file_type} file: {file_path}. "
                f"Error: {str(e)}. "
                f"Make sure the file is a valid Word document."
            ) from e

    def _load_pdf(self, file_path: str):
        """Load PDF file using PyPDFLoader."""
        loader = PyPDFLoader(file_path)
        return loader.load()

    def _load_txt(self, file_path: str):
        """Load plain text file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            if not text or not text.strip():
                raise ValueError(f"No text content found in {file_path}")
            
            # Return as LangChain Document
            return [Document(page_content=text, metadata={"source": file_path})]
        except UnicodeDecodeError:
            # Try with different encoding if UTF-8 fails
            try:
                with open(file_path, 'r', encoding='latin-1') as f:
                    text = f.read()
                return [Document(page_content=text, metadata={"source": file_path})]
            except Exception as e:
                raise ValueError(f"Failed to load TXT file: {file_path}. Error: {str(e)}") from e
        except Exception as e:
            raise ValueError(f"Failed to load TXT file: {file_path}. Error: {str(e)}") from e

    def load_documents_from_directory(self, directory: str) -> List[dict]:
        """
        Load all supported documents from a directory.

        Args:
            directory: Path to directory containing documents

        Returns:
            List of all document chunks
        """
        directory = Path(directory)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        all_chunks = []
        supported_extensions = [".docx", ".doc", ".pdf", ".txt"]

        for file_path in directory.rglob("*"):
            if file_path.suffix.lower() in supported_extensions:
                try:
                    chunks = self.load_document(str(file_path))
                    all_chunks.extend(chunks)
                    print(f"✓ Loaded {len(chunks)} chunks from {file_path.name}")
                except Exception as e:
                    print(f"✗ Error loading {file_path.name}: {e}")

        return all_chunks
