from pydantic import BaseModel, ValidationError
import json
import schema

class valodation(BaseModel):
	function_defention_file_path: str = "data/input/functions_definition.json"
	promet_file_path: str = "data/input/function_calling_tests.json"
	functions_list: list = []

	def _check_function_structure(self, functions):
		for function in functions:
			try:
				func = schema.function_schema.model_validate(function)
				func_dict = dict(func)
				for i in func_dict["parameters"]:
					if list(func_dict["parameters"][i].keys()) != ["type"]:
						raise ValueError(f"There is error in the parameters, the {i} parameter dict"
						                 f" in the {func_dict["name"]} function not contain \"type\" !!")
				# print("---------------------------------------------------------")
				# print((func_dict["parameters"]))
				# print(list(dict(func).keys()))
				# print("---------------------------------------------------------")
				# print()
				self.functions_list.append(function)
			except ValidationError as e:
				print(f"Error in :\n\t{e.errors()[0]["loc"][0]}")
				print(e.errors()[0]["msg"])
				return False
			except ValueError as e:
				print(e)
				return False
			except Exception as e:
				print(e)
				print("\n\n\nThe error in the _check_function_structure function in the valodation class !!")
				return False
		return True

	def _check_function_defention_file(self):
		try:
			with open(self.function_defention_file_path, 'r') as f:
				functions = json.load(f)
				if not self._check_function_structure(functions):
					return False
				return True
		except json.decoder.JSONDecodeError:
			print(f"There is error in the syntax of the file {self.function_defention_file_path} !!\n"
			      "Hint: Comment not allowed in json file, so if you use them remove them !!")
			return False
		except FileNotFoundError:
			print(f"Error: The file {self.function_defention_file_path} not found !!")
			return False
		except Exception as e:
			print(e)
			return False


	def check_all(self):
		print(self._check_function_defention_file())


v = valodation()
v.check_all()
print(v.functions_list)