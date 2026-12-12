from fastapi import FastAPI
from pydantic import BaseModel, Field
import logging

from routers import items_router, test_router


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Drone Backend API",
    version="0.1.0",
    description="드론 부품 재고 API입니다. **items**에서 부품을 등록하고 재고를 변경해 보세요.",
    openapi_tags=[{"name": "Test"}, {"name": "items", "description": "부품 등록, 이름 검색, 재고 수정 및 삭제"}],
)

app.include_router(test_router)
app.include_router(items_router)




@app.get("/")
def root():
    logger.info("Root endpoint called")
    return {"status": "OK"}

