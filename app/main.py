from fastapi import FastAPI
from app.models.request import GameQuery, Stage2Request, Stage2Response
from app.llm.query import handle_query
from app.rag.vector_store import VectorStore
from app.rag.validator import ClaimValidator
import os
import json

app = FastAPI()

# Initialize RAG components (on startup)
vector_store = None
claim_validator = None

def initialize_rag():
    """Initialize RAG system on application startup."""
    global vector_store, claim_validator
    
    try:
        # Initialize vector store
        vector_store = VectorStore(persist_dir="chroma_data")
        vector_store.initialize_collection()
        
        # Load reviews data
        reviews_path = "data/reviews.json"
        
        # Check if collection is empty
        if vector_store.get_collection_stats().get("document_count", 0) == 0:
            if os.path.exists(reviews_path):
                vector_store.load_reviews_from_json(reviews_path)
                print("✓ RAG system initialized with reviews")
            else:
                print("⚠ Reviews file not found - RAG will use empty database")
        else:
            print("✓ RAG system loaded existing database")
        
        # Initialize validator
        claim_validator = ClaimValidator(vector_store)
        print("✓ Claim validator initialized")
        
    except Exception as e:
        print(f"⚠ Error initializing RAG: {e}")


@app.on_event("startup")
async def startup_event():
    """Initialize RAG system when app starts."""
    initialize_rag()


@app.get("/")
def root():
    return {"message": "LLM Game Review API Running"}


@app.post("/stage1")
def stage1(data: GameQuery):
    """Stage 1: Generate claims from user query."""
    try:
        return handle_query(data.query)
    except Exception as e:
        return {"error": str(e)}


@app.post("/stage2", response_model=Stage2Response)
def stage2(data: Stage2Request):
    """
    Stage 2: Validate claims using RAG.
    
    Input: List of 5 claims from Stage 1
    Output: Validated summary and validated points
    """
    try:
        if not claim_validator or not vector_store:
            return {
                "error": "RAG system not initialized",
                "validated_summary": "",
                "validated_points": []
            }
        
        if not data.claims:
            return {
                "error": "No claims provided",
                "validated_summary": "",
                "validated_points": []
            }
        
        # Validate claims
        result = claim_validator.validate_claims_with_summary(
            claims=data.claims,
            top_k=3
        )
        
        if "error" in result:
            return {
                "error": result["error"],
                "validated_summary": result.get("validated_summary", ""),
                "validated_points": result.get("validated_points", [])
            }
        
        return {
            "validated_summary": result["validated_summary"],
            "validated_points": result["validated_points"]
        }
        
    except Exception as e:
        print(f"Error in /stage2 endpoint: {e}")
        return {
            "error": str(e),
            "validated_summary": "",
            "validated_points": []
        }