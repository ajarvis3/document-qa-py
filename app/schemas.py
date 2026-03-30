from pydantic import BaseModel, ConfigDict
from typing import Optional


class DocumentSchema(BaseModel):
    id: Optional[int]
    title: str
    snippet: Optional[str]

    # pydantic v2: use model_config to set from_attributes (similar to orm_mode)
    model_config = ConfigDict(from_attributes=True)

