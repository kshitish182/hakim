"""RAG pipeline for document ingestion and querying."""

from typing import List, Optional

from hakim.bedrock_client import BedrockClient
from hakim.config import config
from hakim.document_loader import DocumentLoader
from hakim.vector_store import VectorStore


class RAGPipeline:
    """End-to-end RAG pipeline for document question answering."""

    def __init__(self, vector_store_path: Optional[str] = None):
        """
        Initialize RAG pipeline.

        Args:
            vector_store_path: Optional custom path for vector store
        """
        self.document_loader = DocumentLoader()
        self.vector_store = VectorStore(vector_store_path)
        self.bedrock_client = BedrockClient()

    def ingest_document(self, file_path: str) -> dict:
        """
        Ingest a document into the RAG system.

        Args:
            file_path: Path to the document file

        Returns:
            Statistics about the ingestion
        """
        print(f"Loading document: {file_path}")

        # Load and chunk document
        chunks = self.document_loader.load_document(file_path)
        print(f"Split into {len(chunks)} chunks")

        # Generate embeddings
        print("Generating embeddings...")
        texts = [chunk["content"] for chunk in chunks]
        embeddings = self.bedrock_client.generate_embeddings(texts)

        # Add to vector store
        self.vector_store.add_documents(chunks, embeddings)

        # Save vector store
        self.vector_store.save()

        return {
            "file": file_path,
            "num_chunks": len(chunks),
            "status": "success",
        }

    def ingest_directory(self, directory: str) -> dict:
        """
        Ingest all documents from a directory.

        Args:
            directory: Path to directory containing documents

        Returns:
            Statistics about the ingestion
        """
        print(f"Loading documents from: {directory}")

        # Load all documents
        all_chunks = self.document_loader.load_documents_from_directory(directory)

        if not all_chunks:
            return {
                "directory": directory,
                "num_files": 0,
                "num_chunks": 0,
                "status": "no_documents_found",
            }

        print(f"Total chunks: {len(all_chunks)}")

        # Generate embeddings in batches
        print("Generating embeddings...")
        batch_size = 20
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i : i + batch_size]
            texts = [chunk["content"] for chunk in batch]
            embeddings = self.bedrock_client.generate_embeddings(texts)
            self.vector_store.add_documents(batch, embeddings)
            print(f"Processed {min(i + batch_size, len(all_chunks))}/{len(all_chunks)} chunks")

        # Save vector store
        self.vector_store.save()

        # Count unique files
        unique_files = set(chunk["metadata"]["source"] for chunk in all_chunks)

        return {
            "directory": directory,
            "num_files": len(unique_files),
            "num_chunks": len(all_chunks),
            "status": "success",
        }

    def query(
        self, question: str, top_k: Optional[int] = None, verbose: bool = False
    ) -> dict:
        """
        Query the RAG system.

        Args:
            question: User's question
            top_k: Number of chunks to retrieve (default from config)
            verbose: Whether to include detailed retrieval info

        Returns:
            Dictionary with answer, sources, and metadata
        """
        top_k = top_k or config.retrieval_top_k

        # Check if vector store is empty
        stats = self.vector_store.get_stats()
        if stats["num_documents"] == 0:
            return {
                "answer": "No documents have been ingested yet. Please ingest documents first.",
                "sources": [],
                "error": "no_documents",
            }

        # Generate query embedding
        if verbose:
            print(f"Generating embedding for query...")
        query_embedding = self.bedrock_client.generate_embeddings([question])[0]

        # Retrieve relevant chunks
        if verbose:
            print(f"Retrieving top {top_k} relevant chunks...")
        retrieved_chunks = self.vector_store.search(query_embedding, top_k=top_k)

        if not retrieved_chunks:
            return {
                "answer": "No relevant information found in the documents.",
                "sources": [],
                "retrieved_chunks": 0,
            }

        if verbose:
            print(f"Retrieved {len(retrieved_chunks)} chunks")
            for i, chunk in enumerate(retrieved_chunks):
                print(
                    f"  {i+1}. {chunk['document']['metadata']['source']} "
                    f"(similarity: {chunk['similarity']:.3f})"
                )
            print("Generating response...")

        # Generate response
        result = self.bedrock_client.generate_rag_response(question, retrieved_chunks)

        print("Response generated.", result)

        # Add retrieval metadata if verbose
        if verbose:
            result["retrieved_chunks"] = [
                {
                    "source": chunk["document"]["metadata"]["source"],
                    "chunk_id": chunk["document"]["metadata"]["chunk_id"],
                    "similarity": chunk["similarity"],
                    "content_preview": chunk["document"]["content"][:200] + "...",
                }
                for chunk in retrieved_chunks
            ]
        else:
            result["retrieved_chunks"] = len(retrieved_chunks)

        return result

    def get_stats(self) -> dict:
        """Get statistics about the RAG system."""
        return self.vector_store.get_stats()

    def clear(self) -> None:
        """Clear all ingested documents."""
        self.vector_store.clear()
        print("RAG system cleared")
