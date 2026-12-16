from validation import Validation, BaseModel
from pydantic import Field
import numpy as np
import llm_sdk
import json
import sys
import os
from decoder import Decoder
from llm_sdk import Small_LLM_Model


def load_json_file(path: str):
	with open(path, "r") as f:
		data = json.load(f)
	return data

def send_promet(
		promet: str,
        model: llm_sdk.Small_LLM_Model,
        vocap) -> str:
    TokenIDS = model.encode(promet).tolist()[0]
    STOP_TOKEN = 151645  #151645
    answer = []
    i = 0
    while i < 100:
        print(i)
        logits = model.get_logits_from_input_ids(TokenIDS)
        max_priority = int(np.argmax(logits))
        answer.append(max_priority)
        TokenIDS.append(max_priority)
        if STOP_TOKEN == max_priority:
            break
        i+=1
    return model.decode(answer)

def check_paths(functions_definition_file, input_file, output_file):
    if not(os.path.exists(functions_definition_file) and os.path.exists(input_file)):
        return 0
    try:
        parents_path = os.path.dirname(output_file)
        if parents_path:
            os.makedirs(name=parents_path, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump({}, f)
        return 1
    except Exception as e:
        print("Error: unexpected error in Creating the output file !!")
        return 0




def main():
    argv = sys.argv
    argv = argv[1:]
    if "--functions_definition" in argv:
        functions_definition_file = argv[argv.index("--functions_definition") + 1]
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
        print("Error: Please enter a vailabe path !!")
        return
    validator = Validation(
        function_defention_file_path = functions_definition_file,
        promet_file_path = input_file
    )
    if not validator.check_all():
        return
    functions_list = validator.functions_list
    promets_list = validator.promets_list
    #try:
    #    with open(functions_definition_file) as f:
    #        functions = json.load(f)
    #except Exception as e:
    #    print(e)
    #    return
    #model = llm_sdk.Small_LLM_Model()
    #answer = []
    #vocap = load_json_file(model.get_path_to_vocab_file())
    ##with open(input_file, "r") as f:
    ##    data = json.load(f)
    ##    for i in data:
    ##        answer.append(determain_the_function(model, functions, i["prompt"], vocap))
    ##with open(output_file, "w") as f:
    ##    json.dump(answer, f)
    #print(answer)
    MyDecoder = Decoder()
    MyDecoder.start(promets=promets_list, functions=functions_list)

if __name__ == "__main__":
    import time
    
    start = time.perf_counter()
    try:
        main()
    except RuntimeError as e:
        print(e)
    elapsed = time.perf_counter() - start
    print(f"took {elapsed:.2f} seconds")

