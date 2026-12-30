import sys
try:
    from pydantic import BaseModel, ValidationError
    from typing import Any
    import json
    import src.schema as __schema__
except ModuleNotFoundError as e:
    print(e)
    sys.exit(0)


class Validation(BaseModel):
    function_defention_file_path: str = "data/input/functions_definition.json"
    promet_file_path: str = "data/input/function_calling_tests.json"
    functions_list: list[dict[str, Any]] = []
    promets_list: list[str | None] = []

    def _check_function_structure(self, functions: list[Any]) -> bool:
        for function in functions:
            try:
                func = __schema__.function_schema.model_validate(function)
                func_dict = dict(func)
                if func_dict["name"] == "":
                    raise ValueError("\n\nError : There is not "
                                     "any sting in the name !!\n")
                if func_dict["description"] == "":
                    raise ValueError("\n\nError There is not any "
                                     "string in the description !!\n")
                for i in func_dict["parameters"]:
                    if list(func_dict["parameters"][i].keys()) != ["type"]:
                        raise ValueError(
                            f"There is error in the parameters, the {i}"
                            " parameter dict"
                            f' in the {func_dict["name"]} function not'
                            ' contain "type" !!'
                        )
                self.functions_list.append(function)
            except ValidationError as e:
                print(f"Error in :\n\t{e.errors()[0]["loc"][0]}")
                print(e.errors()[0]["msg"])
                sys.exit(0)
            except ValueError as e:
                print(e)
                sys.exit(0)
            except Exception as e:
                print(e)
                print(
                    "\n\n\nThe error in the _check_function_structure"
                    " function in the valodation class !!"
                )
                sys.exit(0)
        return True

    def _check_function_defention_file(self) -> bool:
        try:
            with open(self.function_defention_file_path, 'r') as f:
                functions = json.load(f)
                if type(functions) is not list:
                    raise ValueError(
                        "The fucntions must be in a list (list of dicts) !!")
                if not self._check_function_structure(functions):
                    return False
                return True
        except json.decoder.JSONDecodeError:
            print(
                "There is error in the syntax of the file"
                f" {self.function_defention_file_path} !!\n"
                "Hint: Comment not allowed in json file, so if you use"
                " them remove them !!"
            )
            sys.exit(0)
        except FileNotFoundError:
            print(
                f"Error: The file {self.function_defention_file_path}"
                " not found !!"
            )
            sys.exit(0)
        except Exception as e:
            print(e)
            print(
                "\n\n\nThe error in the _check_function_defention_file"
                " function in the valodation class !!")
            sys.exit(0)

    def _check_promt_structure(self, promts: list[Any]) -> bool:
        for promet in promts:
            try:
                __schema__.promet_schema.model_validate(promet)
                if promet["prompt"] == "":
                    raise ValueError("\n\nError: There is not any "
                                     "string in the prompt !!\n")
                self.promets_list.append(promet["prompt"])
            except ValidationError as e:
                print(f"Error in :\n\t{e.errors()[0]["loc"][0]}")
                print(e.errors()[0]["msg"])
                sys.exit(0)
            except Exception as e:
                print(e)
                print(
                    "\n\n\nThe error in the _check_promt_structure"
                    " function in the valodation class !!"
                )
                sys.exit(0)
        self.promets_list.append(None)
        return True

    def _check_promt_file(self) -> bool:
        try:
            with open(self.promet_file_path, 'r') as f:
                promets = json.load(f)
                if type(promets) is not list:
                    raise ValueError(
                        "The promets must be in a list (list of dicts) !!")
                if not self._check_promt_structure(promets):
                    return False
                return True
        except json.decoder.JSONDecodeError:
            print(
                "There is error in the syntax of the file"
                f" {self.promet_file_path} !!\n"
                "Hint: Comment not allowed in json file, so if you use"
                " them remove them !!"
            )
            sys.exit(0)
        except FileNotFoundError:
            print(f"Error: The file {self.promet_file_path} not found !!")
            sys.exit(0)
        except Exception as e:
            print(e)
            print(
                "\n\n\nThe error in the _check_promt_file"
                " function in the valodation class !!")
            sys.exit(0)

    def check_all(self) -> bool:
        return (self._check_function_defention_file()
                and self._check_promt_file())
