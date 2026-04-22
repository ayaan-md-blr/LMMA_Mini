"""
Retriever Module
Handles retrieving relevant context chunks for claims.
"""

from app.rag.vector_store import VectorStore


class Retriever:
    """
    Retrieves relevant document chunks for validating claims.
    Uses VectorStore to perform semantic search.
    """

    def __init__(self, vector_store: VectorStore):
        """
        Initialize retriever with a vector store.

        Args:
            vector_store: VectorStore instance for searching
        """
        self.vector_store = vector_store

    def retrieve_context_for_claim(self, claim: str, top_k: int = 3) -> list:
        """
        Retrieve relevant context chunks for a claim.

        Args:
            claim: The claim to find context for
            top_k: Number of top chunks to retrieve

        Returns:
            List of relevant document chunks with metadata
        """
        try:
            results = self.vector_store.search(query=claim, top_k=top_k)
            return results
        except Exception as e:
            print(f"Error retrieving context: {e}")
            return []

    def format_context_for_validation(self, context_chunks: list) -> str:
        """
        Format retrieved chunks into a readable context string.

        Args:
            context_chunks: List of context chunks

        Returns:
            Formatted string for passing to LLM
        """
        if not context_chunks:
            return "No relevant context found."

        formatted = "RELEVANT CONTEXT FROM REVIEWS:\n"
        formatted += "=" * 50 + "\n\n"

        for i, chunk in enumerate(context_chunks, 1):
            game = chunk.get("game", "Unknown")
            doc = chunk.get("document", "")
            similarity = chunk.get("similarity", 0)

            formatted += f"Source {i} ({game}) - Relevance: {similarity:.2f}\n"
            formatted += f'"{doc}"\n'
            formatted += "-" * 50 + "\n"

        return formatted

    def retrieve_and_format(self, claim: str, top_k: int = 3) -> dict:
        """
        Retrieve context and format for validation in one step.

        Args:
            claim: The claim to validate
            top_k: Number of chunks to retrieve

        Returns:
            Dictionary with raw chunks and formatted context
        """
        try:
            chunks = self.retrieve_context_for_claim(claim, top_k)
            formatted_context = self.format_context_for_validation(chunks)

            return {
                "chunks": chunks,
                "formatted_context": formatted_context,
                "chunk_count": len(chunks)
            }
        except Exception as e:
            print(f"Error in retrieve_and_format: {e}")
            return {
                "chunks": [],
                "formatted_context": "Error retrieving context.",
                "chunk_count": 0
            }
