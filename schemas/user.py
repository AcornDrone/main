from pydantic import BaseModel

class UserCreate(BaseModel):
    username: str
    password: str
    grade: int | None = None