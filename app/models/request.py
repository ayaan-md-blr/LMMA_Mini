from pydantic import BaseModel
from typing import List


class GameQuery(BaseModel):
    query: str


class Stage1Response(BaseModel):
    claims: List[str]


class Stage2Request(BaseModel):
    claims: List[str]


class Stage2Response(BaseModel):
    validated_summary: str
    validated_points: List[str]