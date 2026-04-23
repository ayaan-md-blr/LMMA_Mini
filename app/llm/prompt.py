def build_prompt(user_query: str) -> str:
    return f"""
You are an expert video game analyst.

Task:
Break down the following query into 5 concise claims based on general gaming knowledge and common player opinions.

User Query:
"{user_query}"

Rules:
- give the game name as part of the first claim given
- Give EXACTLY 5 claims
- Each claim must be 1-2 sentences
- Do NOT say you lack information
- Do NOT include disclaimers
- Sound confident and analytical
- Focus on gameplay aspects if relevant

Output format (STRICT JSON):
{{
  "claims": [
    "Claim 1",
    "Claim 2",
    "Claim 3",
    "Claim 4",
    "Claim 5"
  ]
}}
"""