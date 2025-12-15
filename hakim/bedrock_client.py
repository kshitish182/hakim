"""AWS Bedrock integration for embeddings and text generation."""

import json
from typing import List, Optional

import boto3
import numpy as np

from hakim.config import config


class BedrockClient:
    """Client for AWS Bedrock LLM services."""

    def __init__(self):
        """Initialize Bedrock client."""
        # Build client kwargs, only include session token if it exists
        client_kwargs = {
            "service_name": "bedrock-runtime",
            "region_name": config.aws_region,
            "aws_access_key_id": config.aws_access_key_id,
            "aws_secret_access_key": config.aws_secret_access_key,
        }
        
        # Only add session token if it's not None
        if config.aws_session_token:
            client_kwargs["aws_session_token"] = config.aws_session_token
        
        self.client = boto3.client(**client_kwargs)
        self.model_id = config.bedrock_model_id
        self.embedding_model_id = config.bedrock_embedding_model_id

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed

        Returns:
            Numpy array of embeddings
        """
        embeddings = []

        for text in texts:
            # Prepare request body for Titan embeddings
            body = {"inputText": text}

            # Invoke Bedrock
            try:
                response = self.client.invoke_model(
                    modelId=self.embedding_model_id,
                    body=json.dumps(body),
                )
            except Exception as e:
                print(f"Error generating embeddings: {e}")
                print(f"Request body: {json.dumps(body, indent=2)}")
                raise

            # Parse response
            response_body = json.loads(response["body"].read())
            embedding = response_body.get("embedding")

            if embedding:
                embeddings.append(embedding)

        return np.array(embeddings)

    def generate_response(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """
        Generate a response using Bedrock LLM.

        Args:
            prompt: User prompt/question
            system_prompt: Optional system instructions
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Generated text response
        """
        max_tokens = max_tokens or config.max_tokens
        temperature = temperature or config.temperature

        # Prepare request body for Claude
        messages = [{"role": "user", "content": [{"text" : prompt}]}]

        body = {
            # "anthropic_version": "bedrock-2023-05-31",
            "messages": messages,
        }
        
        # # Only add temperature if it's valid (0-1 range)
        # if temperature is not None and 0 <= temperature <= 1:
        #     body["temperature"] = temperature

        if system_prompt:
            body["system"] = [{ "text" : system_prompt }]

        # Invoke Bedrock
        try:
            response = self.client.invoke_model(
                modelId=self.model_id,
                body=json.dumps(body),
            )
        except Exception as e:
            print(f"Error invoking model: {e}")
            print(f"Request body: {json.dumps(body, indent=2)}")
            raise

        # Parse response
        response_body = json.loads(response["body"].read())

        print("Bedrock response body:", response_body)

        # Extract text from llm response
        content = response_body["output"]["message"].get("content", [])
        if content and len(content) > 0:
            return content[0].get("text", "")

        return ""

    def generate_rag_response(
        self, query: str, context_chunks: List[dict], max_tokens: Optional[int] = None
    ) -> dict:
        """
        Generate a response using RAG (Retrieval-Augmented Generation).

        Args:
            query: User query
            context_chunks: Retrieved document chunks
            max_tokens: Maximum tokens to generate

        Returns:
            Dictionary with answer and source information
        """
        # Build context from retrieved chunks
        context_text = "\n\n".join(
            [
                f"[Source: {chunk['document']['metadata']['source']}, "
                f"Chunk {chunk['document']['metadata']['chunk_id']}]\n"
                f"{chunk['document']['content']}"
                for chunk in context_chunks
            ]
        )

        # Create RAG prompt
        system_prompt = (
            "You are a helpful assistant that answers questions based on the provided context. "
            "Always cite the source documents in your answer. "
            "If the context doesn't contain enough information to answer the question, say so."
        )

        user_prompt = f"""Context from documents:
{context_text}

Question: {query}

Please provide a detailed answer based on the context above. Include references to the source documents."""

        # Generate response
        answer = self.generate_response(
            prompt=user_prompt, system_prompt=system_prompt, max_tokens=max_tokens
        )

        # Extract sources
        sources = list(
            {
                chunk["document"]["metadata"]["source"]
                for chunk in context_chunks
            }
        )

        return {
            "answer": answer,
            "sources": sources,
            "num_chunks_used": len(context_chunks),
        }
