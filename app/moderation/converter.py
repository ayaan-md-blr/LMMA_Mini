"""
Converter Module (Model 2.5)
Converts validated points from RAG into exactly 5 key points for MultiHop reasoning.
"""

import json
from typing import List, Dict

from app.llm.loader import generate_response


class PointConverter:
    """Converts RAG validated_points into exactly 5 key points for MultiHop."""

    def build_conversion_prompt(self, validated_points: List[str]) -> str:
        """Build prompt to select/synthesize top 5 points from validated_points."""
        points_block = "\n".join([f"{i+1}. {point}" for i, point in enumerate(validated_points)])
        
        return f"""You are a Point Converter in a multi-agent video game opinion system.

INPUT VALIDATED POINTS FROM RAG:
{points_block}

TASK:
Select or synthesize the {min(5, len(validated_points))} MOST important and diverse points.
If there are more than 5 points, select the 5 best ones that cover different aspects.
If there are fewer than 5 points, keep all of them as-is.

RULES:
1) Return exactly 5 points if input has 5+, otherwise return all provided points
2) Each point should be 1-2 sentences max
3) Points should be diverse (cover different game aspects)
4) Keep them factual and concise
5) Maintain the original wording as much as possible

OUTPUT FORMAT (STRICT JSON ONLY):
{{
  "key_points": [
    "Point 1",
    "Point 2",
    "Point 3",
    "Point 4",
    "Point 5"
  ]
}}
"""

    def convert_to_five_points(self, validated_points: List[str]) -> Dict:
        """
        Convert validated points from RAG into exactly 5 key points.
        
        Args:
            validated_points: List of validated points from Model 2 (RAG)
            
        Returns:
            Dictionary with exactly 5 key_points
        """
        if not validated_points:
            return {"key_points": []}

        # If already 5 or fewer, return as-is
        if len(validated_points) <= 5:
            print(f"✓ Already have {len(validated_points)} points, using as-is")
            return {"key_points": validated_points}

        try:
            print(f"🔄 Converting {len(validated_points)} points to top 5...")
            # Use LLM to select top 5 from more points
            prompt = self.build_conversion_prompt(validated_points)
            response_text = generate_response(prompt)
            
            print(f"Converter raw response: {response_text[:150]}...")
            
            # Clean markdown code blocks if present
            clean_response = response_text.strip()
            if clean_response.startswith("```json"):
                clean_response = clean_response[7:]
            if clean_response.startswith("```"):
                clean_response = clean_response[3:]
            if clean_response.endswith("```"):
                clean_response = clean_response[:-3]
            clean_response = clean_response.strip()
            
            parsed = json.loads(clean_response)
            key_points = parsed.get("key_points", validated_points[:5])
            
            # Ensure exactly 5 points
            if len(key_points) < 5:
                key_points.extend(validated_points[len(key_points):5])
            else:
                key_points = key_points[:5]
            
            print(f"✓ Selected {len(key_points)} key points")
            return {"key_points": key_points}

        except json.JSONDecodeError as e:
            print(f"❌ JSON parse error in converter: {str(e)}")
            # Fallback: just take first 5 points
            return {"key_points": validated_points[:5]}
        
        except Exception as e:
            print(f"❌ Converter error: {str(e)}")
            return {"error": f"Conversion failed: {str(e)}", "key_points": validated_points[:5]}
