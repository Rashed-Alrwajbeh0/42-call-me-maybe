from pydantic import BaseModel
import json
from schema

class valodation(BaseModel):
	function_defention_file_path: str = "data/input/functions_definition.json"
	promet_file_path: str = "data/input/function_calling_tests.json"

	def check_function_defention_file(self):
		try:
			with open()