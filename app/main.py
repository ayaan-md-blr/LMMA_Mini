from fastapi import FastAPI
from app.models.request import GameQuery
from app.llm.query import handle_query

app = FastAPI()

@app.get("/")
def root():
    return {"message": "LLM Game Review API Running"}
'''
@app.post("/query")
def query_game(data: GameQuery):
    result = handle_query(data.game_name)
    return {
        "game": data.game_name,
        "response": result
    }
'''
@app.post("/stage1")
def stage1(data: GameQuery):
    try:
        return handle_query(data.query)
    except Exception as e:
        return {"error": str(e)}