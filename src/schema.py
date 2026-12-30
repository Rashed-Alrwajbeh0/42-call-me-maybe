import sys
try:
    from pydantic import BaseModel
    from typing import Dict, Literal
except ModuleNotFoundError as e:
    print(e)
    sys.exit(0)


class function_schema(BaseModel):
    name: str
    description: str
    parameters: Dict[
        str, Dict[str, Literal["number", "string", "boolean", "integer"]]
    ]


class promet_schema(BaseModel):
    prompt: str
