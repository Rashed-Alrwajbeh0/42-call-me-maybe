import sys
import os
try:
    from src.validation import Validation
    from typing import Any
    import json
    from src.decoder import Decoder
except ModuleNotFoundError as e:
    print(e)
    sys.exit(0)


def load_json_file(path: str) -> Any:
    with open(path, "r") as f:
        data = json.load(f)
    return data


def check_paths(
    functions_definition_file: str, input_file: str, output_file: str
) -> int:
    if not (os.path.exists(functions_definition_file)
            and os.path.exists(input_file)):
        return 0
    try:
        parents_path = os.path.dirname(output_file)
        if parents_path:
            os.makedirs(name=parents_path, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump({}, f)
        return 1
    except Exception:
        print("Error: unexpected error in Creating the output file !!")
        sys.exit(0)
        return 0


def main() -> None:
    argv = sys.argv
    argv = argv[1:]
    if "--functions_definition" in argv:
        functions_definition_file = argv[argv.index(
            "--functions_definition") + 1]
    else:
        functions_definition_file = "data/input/functions_definition.json"
    if "--input" in argv:
        input_file = argv[argv.index("--input") + 1]
    else:
        input_file = "data/input/function_calling_tests.json"
    if "--output" in argv:
        output_file = argv[argv.index("--output") + 1]
    else:
        output_file = "data/output/function_calls.json"
    if (not check_paths(functions_definition_file, input_file, output_file)):
        print("Error: Please enter a availabe path !!")
        return
    validator = Validation(
        function_defention_file_path=functions_definition_file,
        promet_file_path=input_file
    )
    if not validator.check_all():
        return
    functions_list = validator.functions_list
    promets_list = validator.promets_list
    MyDecoder = Decoder()
    MyDecoder.start(
        promets=promets_list,
        functions=functions_list,
        output_file=output_file)


if __name__ == "__main__":
    try:
        # import time

        # start = time.perf_counter()
        main()
        # elapsed = time.perf_counter() - start
        # print(f"took {elapsed:.2f} seconds")
    except KeyboardInterrupt:
        print("\n\nNOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOO!!!"
              "\nWhy !!!!!!!!!\nTell me Why !!!\n"
              "Why Ctrl + c :( !!!")
        sys.exit(0)
    except Exception as e:
        print(e)
        sys.exit(0)
