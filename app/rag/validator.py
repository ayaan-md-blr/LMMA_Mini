"""
Validator Module
Validates all claims in a single Ollama call using RAG context.
"""

import json
from app.rag.vector_store import VectorStore
from app.rag.retriever import Retriever
from app.llm.loader import generate_response


class ClaimValidator:
    """
    Validates all claims in a single batch call to LLM with RAG context.
    """

    def __init__(self, vector_store: VectorStore):
        """
        Initialize validator with vector store and retriever.

        Args:
            vector_store: VectorStore instance
        """
        self.vector_store = vector_store
        self.retriever = Retriever(vector_store)

    def retrieve_all_contexts(self, claims: list, top_k: int = 3) -> dict:
        """
        Retrieve context for all claims at once.

        Args:
            claims: List of claims to get context for
            top_k: Number of context chunks per claim

        Returns:
            Dictionary mapping claim to its retrieved context
        """
        contexts = {}
        all_sources = set()

        for claim in claims:
            retrieval_result = self.retriever.retrieve_and_format(claim, top_k)
            contexts[claim] = retrieval_result["formatted_context"]

            # Collect all unique sources
            for chunk in retrieval_result.get("chunks", []):
                all_sources.add(chunk.get("game"))

        return {
            "contexts": contexts,
            "sources_used": list(all_sources)
        }

    def build_batch_validation_prompt(self, claims: list, contexts: dict) -> str:
        """
        Build a single prompt to validate all claims with their contexts.

        Args:
            claims: List of claims to validate
            contexts: Dictionary mapping claim to its context

        Returns:
            Formatted prompt for batch validation
        """
        # Build numbered claims with contexts
        claims_section = ""
        for i, claim in enumerate(claims, 1):
            context = contexts.get(claim, "No context retrieved.")
            claims_section += f"\n{'='*60}\nCLAIM {i}:\n\"{claim}\"\n\n{context}\n"

        prompt = f"""You are an expert video game analyst validating claims against game review data.

{claims_section}

{'='*60}

TASK:
Validate and refine each claim based on the provided context from game reviews.

Rules for validation:
- If a claim is supported by context, confirm and strengthen it.
- If a claim contradicts context, correct it.
- If context is neutral, provide your best interpretation.
- Keep each validated point to 1-2 sentences.
- Be specific and reference games/topics from context.
- Sound confident and analytical.

ALSO: Create a 2-3 sentence summary paragraph synthesizing all validated claims.

IMPORTANT: Return ONLY valid JSON (no markdown, no backticks, no extra text):
{{
  "validated_points": [
    "Validated point 1",
    "Validated point 2",
    "Validated point 3",
    "Validated point 4",
    "Validated point 5"
  ],
  "validated_summary": "Concise paragraph summary of all points..."
}}
"""
        return prompt

    def validate_claims_with_summary(self, claims: list, top_k: int = 3) -> dict:
        """
        Validate all claims and generate summary in a single LLM call.

        Args:
            claims: List of claims from Stage 1
            top_k: Number of context chunks per claim

        Returns:
            Dictionary with validated_summary and validated_points
        """
        try:
            # Retrieve context for all claims
            print(f"Retrieving context for {len(claims)} claims...")
            retrieval_data = self.retrieve_all_contexts(claims, top_k)
            contexts = retrieval_data["contexts"]
            sources_used = retrieval_data["sources_used"]

            # Build single batch prompt
            prompt = self.build_batch_validation_prompt(claims, contexts)

            # Single call to Ollama
            print("Calling Ollama for batch validation...")
            response_text = generate_response(prompt)

            # Clean markdown code blocks if present
            clean_response = response_text.strip()
            if clean_response.startswith("```json"):
                clean_response = clean_response[7:]  # Remove ```json
            if clean_response.startswith("```"):
                clean_response = clean_response[3:]  # Remove ```
            if clean_response.endswith("```"):
                clean_response = clean_response[:-3]  # Remove trailing ```
            clean_response = clean_response.strip()

            # Parse JSON response
            print("Parsing validation response...")
            parsed = json.loads(clean_response)

            validated_points = parsed.get("validated_points", claims)
            validated_summary = parsed.get("validated_summary", "")

            # Ensure we have exactly 5 points
            if len(validated_points) < len(claims):
                validated_points.extend(claims[len(validated_points):])
            else:
                validated_points = validated_points[:len(claims)]

            return {
                "validated_summary": validated_summary,
                "validated_points": validated_points,
                "sources_used": sources_used,
                "total_claims_processed": len(claims),
                "ollama_calls": 1
            }

        except json.JSONDecodeError as e:
            print(f"JSON parse error: {e}")
            print(f"Response was: {response_text[:200]}")
            return {
                "error": f"Failed to parse LLM response as JSON: {str(e)}",
                "validated_summary": "",
                "validated_points": claims,
                "sources_used": [],
                "total_claims_processed": 0,
                "ollama_calls": 1
            }

        except Exception as e:
            print(f"Error in validation pipeline: {e}")
            return {
                "error": f"Validation failed: {str(e)}",
                "validated_summary": "",
                "validated_points": claims,
                "sources_used": [],
                "total_claims_processed": 0,
                "ollama_calls": 1
            }
