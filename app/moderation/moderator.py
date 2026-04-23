"""
MultiHop Module (Model 3)
Performs multi-hop reasoning to refine and expand validated points into deeper insights.
"""

import json
import re
from typing import List, Dict

from app.llm.loader import generate_response


class MultiHop:
    """Applies multi-hop reasoning to deepen and expand validated points."""

    DEFAULT_THEMES = [
        "Gameplay",
        "Story",
        "Graphics",
        "Combat",
        "Replayability",
    ]

    def _clean_markdown_json(self, response_text: str) -> str:
        """Remove markdown code blocks from JSON response."""
        clean = response_text.strip()
        if clean.startswith("```json"):
            clean = clean[7:]
        if clean.startswith("```"):
            clean = clean[3:]
        if clean.endswith("```"):
            clean = clean[:-3]
        return clean.strip()

    def build_first_hop_prompt(self, validated_points: List[str]) -> str:
        """First hop: Extract underlying themes and implications from points."""
        points_block = "\n".join([f"- {point}" for point in validated_points])
        
        return f"""You are MultiHop Model 3 in a multi-agent video game opinion system.

INPUT VALIDATED POINTS:
{points_block}

TASK (FIRST HOP):
Extract the underlying themes, implications, and reasoning behind these points.
For each point, identify what broader aspect of the game it relates to.

OUTPUT FORMAT (STRICT JSON ONLY):
{{
  "first_hop_insights": [
    {{
      "original_point": "...",
      "underlying_theme": "...",
      "reasoning": "..."
    }}
  ]
}}
"""

    def build_second_hop_prompt(self, first_hop_insights: List[Dict]) -> str:
        """Second hop: Connect insights and identify patterns."""
        insights_block = "\n".join([
            f"- Theme: {insight.get('underlying_theme', '')}, Reasoning: {insight.get('reasoning', '')}"
            for insight in first_hop_insights
        ])
        
        return f"""You are MultiHop Model 3 in a multi-agent video game opinion system.

INPUT FIRST-HOP INSIGHTS:
{insights_block}

TASK (SECOND HOP):
Identify patterns, connections, and deeper patterns across these insights.
Find what themes appear repeatedly and what they collectively tell us.

OUTPUT FORMAT (STRICT JSON ONLY):
{{
  "patterns": [
    {{
      "pattern": "...",
      "supporting_insights": ["...", "..."],
      "significance": "..."
    }}
  ]
}}
"""

    def build_final_hop_prompt(self, patterns: List[Dict]) -> str:
        """Final hop: Synthesize into comprehensive insights."""
        patterns_block = "\n".join([
            f"- Pattern: {p.get('pattern', '')}, Significance: {p.get('significance', '')}"
            for p in patterns
        ])
        
        return f"""You are MultiHop Model 3 in a multi-agent video game opinion system.

INPUT PATTERN INSIGHTS:
{patterns_block}

TASK (FINAL HOP):
Synthesize all patterns into max 5 comprehensive, actionable insights about the game.
Each insight should reflect accumulated reasoning across multiple hops.

STRICT RULES:
1) Return at most 5 insights.
2) Each insight must be max 2 sentences.
3) Each insight should reference the underlying patterns and evidence.
4) Format as "Theme: <insight>"
5) Keep factual, concise, and user-facing.

OUTPUT FORMAT (STRICT JSON ONLY):
{{
  "multihop_insights": [
    "Gameplay: ...",
    "Story: ...",
    "Graphics: ...",
    "Combat: ...",
    "Replayability: ..."
  ]
}}
"""

    def _sanitize_final_insights(self, insights: List[str]) -> List[str]:
        """Clean and deduplicate final insights."""
        seen = set()
        cleaned = []

        for raw in insights:
            insight = (raw or "").strip()
            if not insight:
                continue

            # enforce max 2 sentences
            sentences = re.split(r"(?<=[.!?])\s+", insight)
            insight = " ".join(sentences[:2]).strip()

            # normalize for dedup
            normalized = insight.lower()
            normalized = re.sub(r"[^a-z0-9\s]", "", normalized)
            normalized = re.sub(r"\s+", " ", normalized).strip()
            
            if normalized in seen:
                continue

            seen.add(normalized)
            cleaned.append(insight)

            if len(cleaned) >= 5:
                break

        return cleaned

    def multihop_reasoning(self, validated_points: List[str]) -> Dict:
        """Execute multi-hop reasoning chain on validated points."""
        if not validated_points:
            return {"multihop_insights": [], "error": "No validated points provided"}

        try:
            print(f"\n📊 MultiHop Start - Input: {len(validated_points)} points")
            
            # First Hop: Extract underlying themes
            print("🔍 Hop 1: Extracting underlying themes...")
            first_prompt = self.build_first_hop_prompt(validated_points)
            first_response = generate_response(first_prompt)
            print(f"Hop 1 Raw Response: {first_response[:200]}...")
            
            first_cleaned = self._clean_markdown_json(first_response)
            first_parsed = json.loads(first_cleaned)
            first_hop_insights = first_parsed.get("first_hop_insights", [])
            
            print(f"Hop 1 Parsed: {len(first_hop_insights)} insights")
            if not first_hop_insights:
                print("❌ Hop 1 Failed - No insights extracted")
                return {"error": "First hop failed - no insights", "multihop_insights": []}

            # Second Hop: Identify patterns
            print("🔗 Hop 2: Identifying patterns...")
            second_prompt = self.build_second_hop_prompt(first_hop_insights)
            second_response = generate_response(second_prompt)
            print(f"Hop 2 Raw Response: {second_response[:200]}...")
            
            second_cleaned = self._clean_markdown_json(second_response)
            second_parsed = json.loads(second_cleaned)
            patterns = second_parsed.get("patterns", [])
            
            print(f"Hop 2 Parsed: {len(patterns)} patterns")
            if not patterns:
                print("❌ Hop 2 Failed - No patterns identified")
                return {"error": "Second hop failed - no patterns", "multihop_insights": []}

            # Final Hop: Synthesize insights
            print("✨ Hop 3: Synthesizing final insights...")
            final_prompt = self.build_final_hop_prompt(patterns)
            final_response = generate_response(final_prompt)
            print(f"Hop 3 Raw Response: {final_response[:200]}...")
            
            final_cleaned = self._clean_markdown_json(final_response)
            final_parsed = json.loads(final_cleaned)
            multihop_insights = final_parsed.get("multihop_insights", [])
            
            print(f"Hop 3 Parsed: {len(multihop_insights)} final insights")
            if not multihop_insights:
                print("❌ Hop 3 Failed - No final insights")
                return {"error": "Final hop failed - no insights", "multihop_insights": []}
            
            sanitized = self._sanitize_final_insights(multihop_insights)
            print(f"✅ MultiHop Complete: {len(sanitized)} final insights")
            return {"multihop_insights": sanitized}

        except json.JSONDecodeError as e:
            print(f"❌ JSON Parse Error in MultiHop: {str(e)}")
            return {"error": f"JSON parsing failed: {str(e)}", "multihop_insights": []}

        except Exception as e:
            print(f"❌ MultiHop Error: {str(e)}")
            return {"error": f"MultiHop reasoning failed: {str(e)}", "multihop_insights": []}
