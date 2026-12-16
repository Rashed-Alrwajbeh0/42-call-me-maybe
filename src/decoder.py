from validation import BaseModel, PrivateAttr, ConfigDict, Field
from llm_sdk import Small_LLM_Model
from typing import Callable, Any
import numpy as np


class Decoder(BaseModel):

	model_config = ConfigDict(arbitrary_types_allowed=True)

	answer: str = ""
	all_functions: list = []
	my_functions: list = []
	generated: list = []
	model: Small_LLM_Model = Field(default=Small_LLM_Model())
	promets: list[str | None] = []
	STOP_TOKEN: int = 151645
	len_of_logits: int = 0

	__current_state: int = PrivateAttr(default=0)

	def tokenize_funcitons(self, functions):
		self.my_functions = []
		for function in functions:
			self.my_functions.append(self.model.encode(function["name"]).tolist()[0])

	def __softmax(self, x):
		return list(np.exp(x) / np.sum(np.exp(x), axis=0))

	def __determain_the_allowed_tokesIDS(self, Next_state):
		allowed = []
		if self.__current_state == 1:
			if len(self.my_functions) == 1:
				self.answer += f"\"{self.model.decode(self.my_functions[0])}\","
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

	def __name_mask(self, logits, next_state):
		if not self.len_of_logits:
			self.len_of_logits = len(logits)
		n = self.len_of_logits
		new_logits = [float("-inf")] * n
		allowed = self.__determain_the_allowed_tokesIDS(next_state)
		if allowed == None:
			return []
		for i in allowed:
			new_logits[i] = logits[i]
		return self.__softmax(new_logits)
		
	def __state_0(self, promet):
		self.answer += f"{{\"prompt\":\"{promet}\",\n\"name\":"
		self.__current_state = 1
		return self.model.encode(f"{{\"prompt\":\"{promet}\",\n\"name\":").tolist()[0]

	def __state_1(self, templete):
		system_promet = f'''
				<|im_start|>system\n
				You are an ai agent and your task to choose the function neme.\n
				i will give you all the functiond and the descreption of each one and what each one take 
				and determain the function to use according to the prompt.\n"
				the functins are {self.all_functions}.
				<|im_end|>\n
				<|im_start|>user\n
			'''
		finish_promet = '''
			<|im_end|>\n
			<|im_start|>assistant\n
			<think>\n\n</think>\n\n
			'''

		TokenIDS = self.model.encode(system_promet).tolist()[0]
		TokenIDS += templete + self.model.encode(finish_promet).tolist()[0] + self.generated 
		logits = self.model.get_logits_from_input_ids(TokenIDS)
		masked_logits = self.__name_mask(logits, 2)
		if masked_logits != []:
			maxlogit = max(range(self.len_of_logits), key = lambda c: masked_logits[c])
			if maxlogit == self.STOP_TOKEN:
				masked_logits = self.__name_mask(logits, 2)
			else:
				self.generated.append(maxlogit)

	def __state_2(self):
		self.answer += "\n”parameters” : {"
		self.__current_state = 3
		return self.model.encode("\n”parameters” : {").tolist()[0]

	def __number_mask(self):
		pass

	def __string_mask(self):
		pass

	def __bool_mask(self):
		pass

	def __state_4(self):
		print("number")

	def __state_5(self):
		print("string")

	def __state_6(self):
		print("bool")

	def __state_3(self):
		__cureent_fucntion = self.model.decode(self.my_functions[0])
		__current_function_paramters = {}
		for function in self.all_functions:
			if function["name"] == __cureent_fucntion:
				__current_function_paramters = function["parameters"]
		print(__current_function_paramters)
		for parameter in __current_function_paramters:
			self.answer += f"\"{parameter}\":"
			if __current_function_paramters[parameter]["type"] == "number":
				self.__state_4()
			elif __current_function_paramters[parameter]["type"] == "string":
				self.__state_5()
			else:
				self.__state_6()

	def __init_promets_and_functions(self, promets, functions):
		for promet in promets:
			self.promets.append(promet)
		self.promets.append(None)
		self.all_functions = functions


	def start(self, promets, functions):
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
			self.__state_2()
			self.__state_3()
			self.answer += '\n\n'
		print(self.answer)

	