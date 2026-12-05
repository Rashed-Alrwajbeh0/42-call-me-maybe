import llm_sdk
import numpy as np
import sys
import os
import json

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

def casting_with_ai(model, data, type_to):
    if type_to == "boolean":
        return bool(data)
    if type_to == "number":
        return int(data)
    else:
        return data

def determain_type(functions, func_name, parameter_name):
    for i in functions:
        if i["name"] == func_name:
            return i["parameters"][parameter_name]["type"]

def determain_function(functions, func_name):
    for i in functions:
        print(i["name"], func_name)
        if i["name"] == func_name:
            return i

def convert_to_map(string: str, promet, functions, model):
    split_str = string.split(",")
    split_str = [item.strip().strip("\n").replace("\"", "").replace("\'", "") for item in split_str]
    answer = {}
    answer.update({"prompt": promet})
    answer.update({"name": split_str[0]})
    tmep = {}
    j = 0
    print(split_str[0])
    print(split_str)
    print("---------------")
    current_function = determain_function(functions, split_str[0])
    print(current_function)
    current_function_paramters_keys = list(current_function["parameters"].keys())
    current_function_paramters = current_function["parameters"]
    for i in range(1, len(split_str)):
        #print(current_function_paramters)
        current_parameter = current_function_paramters_keys[j]
        #print(current_parameter)
        tmep.update({f"{current_parameter}": casting_with_ai(model=model, data=split_str[i], type_to=current_function_paramters[current_parameter]["type"])})
        j+=1
    answer.update({"parameters": tmep})
    return(answer)

def determain_the_function(model, functions, promet, vocap):
    model_resault = send_promet(
        promet = "<|im_start|>system\n"
        f'''
            You are very good at choosing a function, so I want your help to know which function I must use.
            I will give you some functions, and for each function I will give you a description of how it works,
            the parameters of each function, and its return type.
            Your job is to tell me which function to use by giving me the name of the function and the value of each parameter.
            The output format must be:
            The_Function_name,The_Value_of_The_First_Parameter,The_Value_of_The_Second_Parameter,The_Value_of_The_Third_Parameter

            Here are some examples. If the functions are:
            {{
                "name": "fn_substraction_numbers",
                "description": "subtract two numbers together and return their sum.",
                "parameters": {{
                    "a": {{ "type": "number" }},
                    "b": {{ "type": "number" }}
                }},
                "returns": {{ "type": "number" }}
            }},
            {{
                "name": "count_numbers",
                "description": "count the number of digits in str.",
                "parameters": {{
                    "str": {{ "type": "string" }}
                }},
                "returns": {{ "type": "number" }}
            }},
            {{
                "name": "fj_find_word",
                "description": "Find a word in the str.",
                "parameters": {{
                    "word": {{ "type": "string" }},
                    "str": {{ "type": "string" }}
                }},
                "returns": {{ "type": "bool" }}
            }}

            If the input is: What is the substraction of 6 and 2
            The output: fn_substraction_numbers,6,2

            If the input is: How many digits in "Hi555"
            The output: count_numbers,Hi555

            If the input is: if the string "Rashed" in the string "Hi my name is Rashed"
            The output: fj_find_word,Rashed,Hi my name is Rashed

            The functions are: {functions}
            The input is: {promet}
        '''
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "The output is:\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n",
        model=model,
        vocap=vocap)
    return(convert_to_map(model_resault, promet, functions, model))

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
    #print(os.path.exists(output_file))
    if (not check_paths(functions_definition_file, input_file, output_file)):
        print("Error: Please enter a vailabe path !!")
        return
    try:
        with open(functions_definition_file) as f:
            functions = json.load(f)
    except Exception as e:
        print(e)
        return
    model = llm_sdk.Small_LLM_Model()
    answer = []
    vocap = load_json_file(model.get_path_to_vocab_file())
    with open(input_file, "r") as f:
        data = json.load(f)
        for i in data:
            answer.append(determain_the_function(model, functions, i["prompt"], vocap))
    with open(output_file, "w") as f:
        json.dump(answer, f)
    print(answer)

if __name__ == "__main__":
    import time
    
    start = time.perf_counter()
    main()
    elapsed = time.perf_counter() - start
    print(f"took {elapsed:.2f} seconds")