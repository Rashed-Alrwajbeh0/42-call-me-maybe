from validation import BaseModel
from llm_sdk import Small_LLM_Model
from typing import Callable, Any
import numpy as np


class FSM(BaseModel):

	def model_post_init(self, context: Any):
		self.answer: str = ""
		self.all_functions = []
		self.my_functions: list = []
		self.__current_state: int = 0
		self.generated: list = []
		self.model: Small_LLM_Model
		self.promets: list[str | None] = []
		self.STOP_TOKEN = 151645
		self.len_of_logits: int = 0

	def tokenize_funcitons(self, functions):
		self.my_functions = []
		for function in functions:
			self.my_functions.append(self.model.encode(function["name"]).tolist()[0])

	def __softmax(self, x):
		return np.exp(x) / np.sum(np.exp(x), axis=0)

	def __determain_the_allowed_tokesIDS(self, Next_state, finish):
		allowed = []
		if self.__current_state == 1:
			if len(self.my_functions) == 1:
				self.answer += f"\"{self.model.decode(self.my_functions[0])}\","
				self.__current_state = Next_state
				return None
			n = len(self.generated)
			temp = []
			for function in self.my_functions:
				if len(function) == n and finish:
					self.answer += f"\"{self.model.decode(function)}\","
					self.__current_state = Next_state
					return None
				elif len(function) == n:
					temp.append(function)
				elif len(function) > n:
					if self.generated == function[:n]:
						temp.append(function)
						allowed.append(function[n])
			self.my_functions = temp.copy()
			allowed.append(self.STOP_TOKEN)
			return allowed

	def __mask(self, logits, next_state, finish):
		if not self.len_of_logits:
			self.len_of_logits = len(logits)
		n = self.len_of_logits
		new_logits = [float("-inf")] * n
		allowed = self.__determain_the_allowed_tokesIDS(next_state, finish)
		if allowed == None:
			return []
		for i in allowed:
			new_logits[i] = logits[i]
		return self.__softmax(new_logits)
		
	def __state_0(self, promet):
		self.answer += f"\"prompt\":\"{promet}\",\n\"name\":"
		self.__current_state = 1
		return self.model.encode(f"{{\"prompt\":\"{promet}\",\n\"name\":").tolist()[0]

	def __state_1(self, templete):
		promt = f'''You are an ai agent and your task to choose the function neme.\n
				i will give you all the functiond and the descreption of each one and what each one take 
				and determain the function to use according to the prompt.\n"
				the functins are {self.all_functions}.
			'''
		TokenIDS = self.model.encode(promt).tolist()[0]
		TokenIDS += templete
		logits = self.model.get_logits_from_input_ids(TokenIDS)
		masked_logits = self.__mask(logits, 2, 0)
		if masked_logits != []:
			maxlogit = max(range(self.len_of_logits), key = lambda c: masked_logits[c])
			if maxlogit == self.STOP_TOKEN:
				masked_logits = self.__mask(logits, 2, 1)
			else:
				self.generated.append(maxlogit)

	def __init_promets_and_functions(self, promets, functions):
		for promet in promets:
			self.promets.append(promet)
		self.promets.append(None)
		self.all_functions = functions


	def start(self, promets, functions):
		if self.promets == []:
			self.__init_promets_and_functions(promets, functions)
		for promet in self.promets:
			self.tokenize_funcitons(self.all_functions)
			self.generated = []
			temp = self.__state_0(promet)
			while self.__current_state == 1:
				self.__state_1(temp)

	