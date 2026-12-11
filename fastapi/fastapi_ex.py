from fastapi import FastAPI
from pydantic import BaseModel
import logging


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title= "Drone Backend API", version="0.1.0")

class TestRequest(BaseModel):
    name: str
    value: int
    
@app.get("/")
def root():
    logger.info("Root endpoint called")
    return {"status": "OK"}

@app.post("/test")
def test(data: TestRequest):
    logger.info("Test endpoint called")
    return data