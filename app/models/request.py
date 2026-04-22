from pydantic import BaseModel

class GameQuery(BaseModel):
    query: str