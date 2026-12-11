from itertools import count
from typing import Annotated, Literal

from fastapi import APIRouter, Body, HTTPException, Path, Query, Response
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter(prefix="/items", tags=["items"])
ItemId = Annotated[int, Path(ge=1, description="등록 응답에서 받은 부품 ID", examples=[1])]
Stock = Annotated[int, Field(ge=0, description="현재 재고 수량(개)", examples=[8])]


class ItemWrite(BaseModel):
    """등록과 전체 교체에 필요한 부품 정보."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80, description="부품 표시명", examples=["비행 배터리"])
    category: Literal["battery", "sensor"] = Field(description="부품 분류")
    stock: Stock


class StockPatch(BaseModel):
    """재고만 지정한 수량으로 변경합니다."""

    model_config = ConfigDict(extra="forbid")
    stock: Stock


class ItemRead(ItemWrite):
    id: int = Field(ge=1, description="서버가 발급한 부품 ID", examples=[1])


class ItemPage(BaseModel):
    total: int = Field(description="페이지를 나누기 전 검색 결과 수")
    items: list[ItemRead] = Field(description="현재 페이지의 부품 목록")


class ErrorMessage(BaseModel):
    detail: str = Field(description="요청 실패 사유")


SAMPLES = {
    "battery": {"summary": "비행 배터리", "value": {"name": "비행 배터리", "category": "battery", "stock": 8}},
    "sensor": {"summary": "거리 센서", "value": {"name": "거리 센서", "category": "sensor", "stock": 3}},
}
ItemBody = Annotated[ItemWrite, Body(openapi_examples=SAMPLES)]
NOT_FOUND = {
    404: {
        "model": ErrorMessage,
        "description": "해당 ID의 부품이 없습니다.",
        "content": {"application/json": {"example": {"detail": "부품 99을(를) 찾을 수 없습니다."}}},
    }
}

# Swagger 실습용 단일 프로세스 저장소. 서버를 재시작하면 비워집니다.
inventory: dict[int, ItemRead] = {}
next_id = count(1)


def find_item(item_id: int) -> ItemRead:
    if item_id not in inventory:
        raise HTTPException(404, detail=f"부품 {item_id}을(를) 찾을 수 없습니다.")
    return inventory[item_id]


@router.post("", summary="부품 등록", status_code=201, response_model=ItemRead,
             response_description="ID가 발급된 부품")
async def create_item(data: ItemBody):
    """요청 예시에서 배터리 또는 센서를 선택하세요. 등록 후 받은 **id**로 상세 조회할 수 있습니다."""
    item = ItemRead(id=next(next_id), **data.model_dump())
    inventory[item.id] = item
    return item


@router.get("", summary="부품 목록 검색", response_model=ItemPage)
async def list_items(
    q: Annotated[str | None, Query(min_length=1, max_length=80, description="부품 이름의 일부", examples=["배터리"])] = None,
    offset: Annotated[int, Query(ge=0, description="검색 결과에서 건너뛸 개수")] = 0,
    limit: Annotated[int, Query(ge=1, le=100, description="한 번에 받을 최대 개수")] = 20,
):
    """등록 순서로 반환합니다. 검색 결과가 없으면 빈 목록과 total 0을 반환합니다."""
    matches = [item for item in inventory.values() if q is None or q.casefold() in item.name.casefold()]
    return ItemPage(total=len(matches), items=matches[offset:offset + limit])


@router.get("/{item_id}", summary="부품 상세 조회", response_model=ItemRead, responses=NOT_FOUND)
async def read_item(item_id: ItemId):
    """지정한 부품의 이름, 분류, 현재 재고를 조회합니다."""
    return find_item(item_id)


@router.put("/{item_id}", summary="부품 전체 교체", response_model=ItemRead, responses=NOT_FOUND)
async def replace_item(item_id: ItemId, data: ItemBody):
    """ID를 유지하고 이름, 분류, 재고를 모두 교체합니다. 세 필드가 모두 필요합니다."""
    find_item(item_id)
    item = ItemRead(id=item_id, **data.model_dump())
    inventory[item_id] = item
    return item


@router.patch("/{item_id}", summary="재고 수량만 수정", response_model=ItemRead, responses=NOT_FOUND)
async def update_stock(item_id: ItemId, data: StockPatch):
    """stock은 증감량이 아닌 최종 수량입니다. 0을 보내면 품절 상태가 됩니다."""
    item = find_item(item_id).model_copy(update={"stock": data.stock})
    inventory[item_id] = item
    return item


@router.delete("/{item_id}", summary="부품 삭제", status_code=204, response_class=Response,
               responses=NOT_FOUND, response_description="삭제 완료. 응답 본문이 없습니다.")
async def delete_item(item_id: ItemId):
    """부품을 삭제합니다. 같은 ID를 다시 조회하면 404를 반환합니다."""
    find_item(item_id)
    del inventory[item_id]
    return Response(status_code=204)
