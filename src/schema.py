from pydantic import BaseModel
from typing import Dict, Literal


class function_schema(BaseModel):
    name: str
    description: str
    parameters: Dict[
        str, Dict[str, Literal["number", "string", "boolean", "integer"]]
    ]


class promet_schema(BaseModel):
    prompt: str
