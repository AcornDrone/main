from fastapi import APIRouter
from schemas.request import TestRequest
import logging


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/test",
    tags=["Test"]
)


@router.post("/")
def test(data: TestRequest):
    logger.info("Test endpoint called")
    return data