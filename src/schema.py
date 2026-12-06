from pydantic import BaseModel
from typing import Dict, Literal

class function_schema(BaseModel):
	name: str
	description: str
	parameters: Dict[str, Dict["str", Literal["number", "string", "boolean"]]]


class promet_schema(BaseModel):
	prompt: str