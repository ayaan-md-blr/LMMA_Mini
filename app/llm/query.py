import json
import re
from app.llm.loader import generate_response
from app.llm.prompt import build_prompt

def _clean_markdown_json(response_text: str) -> str:
    """Remove markdown code blocks from JSON response."""
    clean = response_text.strip()
    if clean.startswith("```json"):
        clean = clean[7:]
    if clean.startswith("```"):
        clean = clean[3:]
    if clean.endswith("```"):
        clean = clean[:-3]
    return clean.strip()

def handle_query(user_query: str):
    prompt = build_prompt(user_query)
    raw_response = generate_response(prompt)

    try:
        clean_response = _clean_markdown_json(raw_response)
        return json.loads(clean_response)
    except:
        claims = extract_claims_fallback(raw_response)
        return {"claims": claims[:5]}

def extract_claims_fallback(text: str):
    matches = re.findall(r'Claim\s*\d+\s*:\s*(.*)', text)

    if matches:
        return [m.strip() for m in matches]

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    clean = [line.lstrip("1234567890.- ").strip() for line in lines]

    return clean