from pydantic import BaseModel
from typing import Optional


class DocumentSchema(BaseModel):
    id: Optional[int]
    title: str
    snippet: Optional[str]

    class Config:
        orm_mode = True

