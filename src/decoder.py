import sys
try:
    from pydantic import BaseModel, PrivateAttr, ConfigDict, Field
    from typing import Any
    import numpy as np
    import json
except ModuleNotFoundError as e:
    print(e)
    sys.exit(0)
try:
    from llm_sdk import Small_LLM_Model
except KeyboardInterrupt:
    print("\n\n Error before loading the model and the error is: Ctrl+c")
    sys.exit(0)
except Exception as e:
    print(f"\n\nError berfore loading the model and the error is: {e}")
    sys.exit(0)


class Decoder(BaseModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    answer: str = ""
    all_answers: list[dict[str, Any]] = []
    all_functions: list[dict[str, Any]] = []
    my_functions: list[list[int]] = []
    generated: list[int] = []
    promets: list[str | None] = []
    STOP_TOKEN: int = 151645
    len_of_logits: int = 0
    model: Small_LLM_Model = Field(default=Small_LLM_Model())

    __current_state: int = PrivateAttr(default=0)

    def tokenize_funcitons(self, functions: list[dict[str, Any]]) -> None:
        self.my_functions = []
        for function in functions:
            self.my_functions.append(
                self.model.encode(function["name"]).tolist()[0]
            )

    def __softmax(
        self, x: list[float] | np.ndarray[Any, np.dtype[Any]]
    ) -> list[float]:
        return list(np.exp(x) / np.sum(np.exp(x), axis=0))

    def __determain_the_allowed_tokesIDS(
        self, Next_state: int
    ) -> list[int] | None:
        allowed = []
        if self.__current_state == 1:
            if len(self.my_functions) == 1:
                self.answer += (
                    f'"{self.model.decode(self.my_functions[0])}",'
                )
                self.__current_state = Next_state
                return None
            n = len(self.generated)
            temp = []
            for function in self.my_functions:
                if len(function) == n:
                    temp.append(function)
                elif len(function) > n:
                    if self.generated == function[:n]:
                        temp.append(function)
                        allowed.append(function[n])
            self.my_functions = temp.copy()
            return allowed
        return None

    def __name_mask(
        self, logits: list[float] | np.ndarray[Any, np.dtype[Any]],
        next_state: int
    ) -> list[float]:
        if not self.len_of_logits:
            self.len_of_logits = len(logits)
        n = self.len_of_logits
        new_logits = [float("-inf")] * n
        allowed = self.__determain_the_allowed_tokesIDS(next_state)
        if allowed is None:
            return []
        for i in allowed:
            new_logits[i] = logits[i]
        return self.__softmax(new_logits)

    def __state_0(self, promet: str) -> list[int]:
        self.answer += f"{{\"prompt\":{json.dumps(promet)},\"name\":"
        self.__current_state = 1
        result: list[int] = self.model.encode(
            f"{{\"prompt\":\"{promet}\",\n\"name\":").tolist()[0]
        return result

    def __state_1(self, templete: list[int]) -> None:
        system_promet = (
            "\n"
            "\t\t\t\t<|im_start|>system\n\n"
            "\t\t\t\tYou are an ai agent and your task to choose the "
            "function neme.\n"
            "\t\t\t\ti will give you all the function and the descreption of "
            "each one and what each one take \n"
            "\t\t\t\tand determain the function to use according to the "
            "prompt.\n"
            f"\t\t\t\tthe functins are {self.all_functions}.\n"
            "\t\t\t\t<|im_end|>\n\n"
            "\t\t\t\t<|im_start|>user\n\n"
            "\t\t\t"
        )
        finish_promet = (
            "\n"
            "\t\t\t<|im_end|>\n\n"
            "\t\t\t<|im_start|>assistant\n\n"
            "\t\t\t<think>\n\n</think>\n\n\n"
            "\t\t\t"
        )
        TokenIDS = self.model.encode(system_promet).tolist()[0]
        TokenIDS += (
            templete + self.model.encode(finish_promet).tolist()[0]
            + self.generated
        )
        logits = self.model.get_logits_from_input_ids(TokenIDS)
        masked_logits = self.__name_mask(logits, 2)
        if masked_logits != []:
            maxlogit = max(
                range(self.len_of_logits), key=lambda c: masked_logits[c]
            )
            if maxlogit == self.STOP_TOKEN:
                masked_logits = self.__name_mask(logits, 2)
            else:
                self.generated.append(maxlogit)

    def __state_2(self) -> list[int]:
        self.answer += "\"parameters\" : {"
        self.__current_state = 3
        result: list[int] = self.model.encode(
            "\"parameters\" : {").tolist()[0]
        return result

    def __number_mask(self) -> list[int]:
        answer: list[int] = []
        for i in range(10):
            answer.append(self.model.encode(f"{i}").tolist()[0][0])
        answer.append(self.model.encode("-").tolist()[0][0])
        answer.append(self.model.encode(",").tolist()[0][0])
        answer.append(self.model.encode(".").tolist()[0][0])
        return answer

    def __string_mask(self) -> list[int]:
        return []

    def __bool_mask(self) -> list[int]:
        answer = []
        answer.append(self.model.encode("true").tolist()[0])
        answer.append(self.model.encode("false").tolist()[0])
        answer.append(self.model.encode(",").tolist()[0])
        return answer

    def apply_mask(
        self, logits: list[float] | np.ndarray[Any, np.dtype[Any]],
        allowed: list[int], is_string: bool = False
    ) -> list[float]:
        if not is_string:
            n = self.len_of_logits
            new_logits = [float("-inf")] * n
            for i in allowed:
                new_logits[i] = logits[i]
            return self.__softmax(new_logits)
        else:
            return self.__softmax(logits)

    def __state_4(self, allowed: list[int], num: int, promet: str) -> int:
        system_promet = (
            "\n"
            "\t\t\t\t<|im_start|>system\n\n"
            "\t\t\t\tYou are an ai agent and your task to choose the "
            "function parameters.\n\n"
            "\t\t\t\ti will give you all the function and the descreption of "
            "each one and what each one take as a parameters \n"
            "\t\t\t\tand determain the function paraneters to use according "
            "to the prompt.\n\"\n"
            f"\t\t\t\tthe functins are {self.all_functions}.\n"
            "\t\t\t\tyou must choose a number and you can choose , when you "
            "finish the current parameter.\n"
            "\t\t\t\t<|im_end|>\n\n"
            "\t\t\t\t<|im_start|>user\n\n"
            "\t\t\t"
        )
        finish_promet = (
            "\n"
            "\t\t\t<|im_end|>\n\n"
            "\t\t\t<|im_start|>assistant\n\n"
            "\t\t\t<think>\n\n</think>\n\n\n"
            "\t\t\t"
        )
        TokenIDS = self.model.encode(system_promet).tolist()[0]
        TokenIDS += self.model.encode(promet).tolist()[0]
        TokenIDS += self.model.encode(finish_promet).tolist()[0]
        TokenIDS += self.model.encode(self.answer).tolist()[0]
        TokenIDS += self.generated
        logits = self.model.get_logits_from_input_ids(TokenIDS)
        masked_logits = self.apply_mask(logits, allowed, False)
        max_logit = max(
            range(self.len_of_logits), key=lambda x: masked_logits[x]
        )
        if max_logit == self.model.encode(",").tolist()[0][0]:
            if num:
                self.answer += f"{int(self.model.decode(self.generated))},"
            else:
                self.answer += f"{float(self.model.decode(self.generated))},"
            return 0
        else:
            self.generated.append(max_logit)
            return 1

    def __state_5(self, not_allowed: list[int], promet: str) -> int:
        system_promet = (
            "\n"
            "\t\t\t\t<|im_start|>system\n\n"
            "\t\t\t\tYou are an ai agent and your task to choose the "
            "function parameters.\n\n"
            "\t\t\t\ti will give you all the function and the descreption of "
            "each one and what each one take as a parameters \n"
            "\t\t\t\tand determain the function paraneters to use according "
            "to the prompt.\n\"\n"
            f"\t\t\t\tthe functins are {self.all_functions}.\n"
            "                Extract the required string from the user's "
            "prompt.\n"
            "                Preserve the original capitalization "
            "exactly.\n"
            "                Do not change uppercase or lowercase "
            "letters.\n"
            "                Do not capitalize names.\n"
            "                Do not add or remove any characters.\n"
            "                End the JSON string with exactly one "
            "unescaped double quote.\n"
            "                Do not add an extra escaped quote at the "
            "end.\n"
            "\t\t\t\t<|im_end|>\n\n"
            "\t\t\t\t<|im_start|>user\n\n"
            "\t\t\t"
        )
        finish_promet = (
            "\n"
            "\t\t\t<|im_end|>\n\n"
            "\t\t\t<|im_start|>assistant\n\n"
            "\t\t\t<think>\n\n</think>\n\n\n"
            "\t\t\t"
        )
        TokenIDS = self.model.encode(system_promet).tolist()[0]
        TokenIDS += self.model.encode(promet).tolist()[0]
        TokenIDS += self.model.encode(finish_promet).tolist()[0]
        TokenIDS += self.model.encode(self.answer).tolist()[0]
        TokenIDS += self.generated
        logits = self.model.get_logits_from_input_ids(TokenIDS)
        masked_logits = self.apply_mask(logits, not_allowed, True)
        max_logit = max(
            range(self.len_of_logits), key=lambda x: masked_logits[x]
        )
        candidate = self.generated + [max_logit]
        text = self.model.decode(candidate)

        try:
            _, end = json.JSONDecoder().raw_decode('"' + text)
        except json.JSONDecodeError:
            self.generated.append(max_logit)
            return 1

        self.answer += text[:end - 1] + ","
        return 0

    def __state_6(self, allowed: list[int], promet: str) -> int:
        system_promet = (
            "\n"
            "\t\t\t\t<|im_start|>system\n\n"
            "\t\t\t\tYou are an ai agent and your task to choose the "
            "function parameters.\n\n"
            "\t\t\t\ti will give you all the function and the descreption of "
            "each one and what each one take as a parameters \n"
            "\t\t\t\tand determain the function paraneters to use according "
            "to the prompt.\n\"\n"
            f"\t\t\t\tthe functins are {self.all_functions}.\n"
            "\t\t\t\tyou must choose just (true or false) and you can choose "
            ", when you finish the current parameter.\n"
            "\t\t\t\t<|im_end|>\n\n"
            "\t\t\t\t<|im_start|>user\n\n"
            "\t\t\t"
        )
        finish_promet = (
            "\n"
            "\t\t\t<|im_end|>\n\n"
            "\t\t\t<|im_start|>assistant\n\n"
            "\t\t\t<think>\n\n</think>\n\n\n"
            "\t\t\t"
        )
        TokenIDS = self.model.encode(system_promet).tolist()[0]
        TokenIDS += self.model.encode(promet).tolist()[0]
        TokenIDS += self.model.encode(finish_promet).tolist()[0]
        TokenIDS += self.model.encode(self.answer).tolist()[0]
        TokenIDS += self.generated
        logits = self.model.get_logits_from_input_ids(TokenIDS)
        masked_logits = self.apply_mask(logits, allowed, False)
        max_logit = max(
            range(self.len_of_logits), key=lambda x: masked_logits[x]
        )
        if max_logit == self.model.encode(",").tolist()[0][0]:
            self.answer += f"{self.model.decode(self.generated)},"
            return 0
        else:
            self.generated.append(max_logit)
            return 1

    def __state_3(self, promet: str) -> None:
        __cureent_fucntion = self.model.decode(self.my_functions[0])
        __current_function_paramters: dict[str, dict[str, str]] = {}
        for function in self.all_functions:
            if function["name"] == __cureent_fucntion:
                __current_function_paramters = function["parameters"]
        for parameter in __current_function_paramters:
            self.answer += f"\"{parameter}\":"
            if (
                __current_function_paramters[parameter]["type"] == "number"
                or __current_function_paramters[parameter][
                    "type"
                ] == "integer"
            ):
                allowed = self.__number_mask()
                num = 0
                if (
                    __current_function_paramters[parameter][
                        "type"
                    ] == "integer"
                ):
                    num = 1
                self.generated = []
                while self.__state_4(allowed, num, promet):
                    pass
            elif __current_function_paramters[parameter]["type"] == "string":
                not_allowed = self.__string_mask()
                self.generated = []
                self.answer += "\""
                while self.__state_5(not_allowed, promet):
                    pass
            else:
                allowed = self.__bool_mask()
                self.generated = []
                while self.__state_6(allowed, promet):
                    pass
        self.answer = self.answer[:-1]
        self.answer += "}"

    def __init_promets_and_functions(
        self, promets: list[str | None], functions: list[dict[str, Any]]
    ) -> None:
        for promet in promets:
            self.promets.append(promet)
        self.promets.append(None)
        self.all_functions = functions

    def start(
        self, promets: list[str | None], functions: list[dict[str, Any]],
        output_file: str
    ) -> None:
        if self.promets == []:
            self.__init_promets_and_functions(promets, functions)
        for promet in self.promets:
            if promet is None:
                break
            self.tokenize_funcitons(self.all_functions)
            self.generated = []
            temp = self.__state_0(promet)
            while self.__current_state == 1:
                self.__state_1(temp)
            temp = self.__state_2()
            self.__state_3(promet)
            self.answer += '}'
            self.all_answers.append(json.loads(self.answer))
            self.answer = ""
        with open(output_file, "w") as f:
            json.dump(self.all_answers, f)
