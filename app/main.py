import os
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

MODEL_URL = os.getenv("MODEL_URL", "http://127.0.0.1:5001/invocations")
INDEX = Path(__file__).parent / "static" / "index.html"

app = FastAPI()

Pixel = Annotated[float, Field(ge=0, le=16)]

class DigitInput(BaseModel):
    pixels: list[Pixel] = Field(min_length=64, max_length=64)

async def call_model(pixels: list[float]) -> int:
    async with httpx.AsyncClient(timeout=10, trust_env=False) as client:
        response = await client.post(MODEL_URL, json={"inputs":[pixels]})
        response.raise_for_status()
    return int(response.json()["predictions"][0])

@app.get("/")
def index():
    return FileResponse(INDEX)

@app.post("/predict")
async def predict(data: DigitInput):
    try:
        digit = await call_model(data.pixels)
    except httpx.HTTPError:
        raise HTTPException(status_code=503, detail="모델 서버에 연결할 수 없습니다.")
    return {"digit": digit}
        
