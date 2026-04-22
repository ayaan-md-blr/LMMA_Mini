import json
from app.llm.loader import generate_response
from app.llm.prompt import build_prompt

def handle_query(user_query: str):
    prompt = build_prompt(user_query)
    print("\n--- PROMPT ---\n", prompt)

    raw_response = generate_response(prompt)
    print("\n--- RAW RESPONSE ---\n", raw_response)

    import json
    try:
        parsed = json.loads(raw_response)
        return parsed
    except Exception as e:
        print("\nJSON ERROR:", e)
        return {
            "error": "Invalid JSON from model",
            "raw_output": raw_response
        }

def extract_claims_fallback(text: str):
    lines = text.split("\n")
    claims = [line.strip("- ").strip() for line in lines if line.strip()]
    return claims[:5]