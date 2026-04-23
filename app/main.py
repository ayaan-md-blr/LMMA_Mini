from fastapi import FastAPI
from app.models.request import (
    GameQuery,
    Stage2Request,
    Stage2Response,
    Stage3Request,
    Stage3Response,
    PipelineResponse,
)
from app.llm.query import handle_query
from app.rag.vector_store import VectorStore
from app.rag.validator import ClaimValidator
from app.moderation.moderator import MultiHop
from app.moderation.converter import PointConverter
import os
import json

app = FastAPI()

# Initialize RAG components (on startup)
vector_store = None
claim_validator = None
point_converter = None
multihop = None

def initialize_rag():
    """Initialize RAG system on application startup."""
    global vector_store, claim_validator, point_converter, multihop
    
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
        
        # Initialize validator, converter, and multihop
        claim_validator = ClaimValidator(vector_store)
        point_converter = PointConverter()
        multihop = MultiHop()
        print("✓ Claim validator initialized")
        print("✓ Point converter initialized")
        print("✓ MultiHop reasoning engine initialized")
        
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


@app.post("/stage3", response_model=Stage3Response)
def stage3(data: Stage3Request):
    """
    Stage 3: Convert RAG points to 5 key points, then apply multi-hop reasoning.

    Input: validated_points from Stage 2
    Process: Convert to 5 points (Stage 2.5) -> Apply MultiHop reasoning
    Output: moderated_points (max 5, max 2 sentences each, from multi-hop reasoning)
    """
    try:
        if not point_converter or not multihop:
            return {"error": "Stage 3 components not initialized", "moderated_points": []}

        if not data.validated_points:
            return {"error": "No validated_points provided", "moderated_points": []}

        # Convert to 5 key points (Stage 2.5)
        print(f"\n📝 Stage 3 - Converting {len(data.validated_points)} points to 5 key points...")
        conversion_result = point_converter.convert_to_five_points(data.validated_points)
        
        if "error" in conversion_result:
            error_msg = conversion_result["error"]
            print(f"❌ Conversion failed: {error_msg}")
            return {"error": error_msg, "moderated_points": []}
        
        key_points = conversion_result.get("key_points", [])
        
        if not key_points:
            return {"error": "No key points generated", "moderated_points": []}
        
        print(f"✓ Got {len(key_points)} key points for MultiHop")

        # Apply MultiHop reasoning to the 5 key points
        result = multihop.multihop_reasoning(key_points)

        if "error" in result:
            error_msg = result["error"]
            print(f"❌ Stage 3 error: {error_msg}")
            return {"error": error_msg, "moderated_points": result.get("multihop_insights", [])}

        return {"moderated_points": result["multihop_insights"]}

    except Exception as e:
        error_msg = str(e)
        print(f"❌ Error in /stage3 endpoint: {error_msg}")
        import traceback
        traceback.print_exc()
        return {"error": error_msg, "moderated_points": []}


@app.post("/pipeline", response_model=PipelineResponse)
def run_pipeline(data: GameQuery):
    """
    Integrated Stage 1 + Stage 2 + Stage 3 pipeline endpoint.
    """
    try:
        if not claim_validator or not vector_store or not point_converter or not multihop:
            return {
                "error": "Pipeline components not initialized",
                "claims": [],
                "validated_summary": "",
                "validated_points": [],
                "moderated_points": [],
            }

        # Stage 1
        stage1_result = handle_query(data.query)
        claims = stage1_result.get("claims", [])
        if not claims:
            return {
                "error": "Stage 1 failed to generate claims",
                "claims": [],
                "validated_summary": "",
                "validated_points": [],
                "moderated_points": [],
            }

        # Stage 2
        stage2_result = claim_validator.validate_claims_with_summary(claims=claims, top_k=3)
        validated_points = stage2_result.get("validated_points", [])
        validated_summary = stage2_result.get("validated_summary", "")

        if "error" in stage2_result:
            return {
                "error": stage2_result["error"],
                "claims": claims,
                "validated_summary": validated_summary,
                "validated_points": validated_points,
                "moderated_points": [],
            }

        # Stage 2.5: Convert to 5 key points
        conversion_result = point_converter.convert_to_five_points(validated_points)
        key_points = conversion_result.get("key_points", validated_points)
        
        # Stage 3: Apply MultiHop reasoning to key points
        stage3_result = multihop.multihop_reasoning(key_points)
        moderated_points = stage3_result.get("multihop_insights", [])

        if "error" in stage3_result:
            return {
                "error": stage3_result["error"],
                "claims": claims,
                "validated_summary": validated_summary,
                "validated_points": validated_points,
                "moderated_points": moderated_points,
            }

        return {
            "claims": claims,
            "validated_summary": validated_summary,
            "validated_points": validated_points,
            "moderated_points": moderated_points,
        }

    except Exception as e:
        print(f"Error in /pipeline endpoint: {e}")
        return {
            "error": str(e),
            "claims": [],
            "validated_summary": "",
            "validated_points": [],
            "moderated_points": [],
        }