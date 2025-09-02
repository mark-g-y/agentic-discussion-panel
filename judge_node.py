from abc import ABC, abstractmethod

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage


class JudgeNode(ABC):
    def __init__(self, llm: BaseChatModel, topic: str):
        self.llm = llm
        self.topic = topic

    def __call__(self, inputs: dict):
        messages = inputs.get("messages", [])
        result = self.llm.invoke(
            messages + [HumanMessage(role="system", content=self.get_prompt(), name="judge")])

        return {"judges_decision": result.content}

    @abstractmethod
    def get_prompt(self) -> str:
        pass


class ConsensusJudgeNode(JudgeNode):
    def get_prompt(self) -> str:
        return """
			You are a judge on the debated topic {topic}.
			
			The advocators are trying to reach consensus. Your goal should be to interpret what their consensus is, or to output that no consensus was reached.

        	Output your reasoning for why you believe this to be the case.
			""".format(topic=self.topic)


class PersuadeJudgeNode(JudgeNode):
    def get_prompt(self) -> str:
        return """
			You are a judge on the debated topic {topic}.
			
			Your job is to decide which opinion is the correct one after reading the debate and the different arguments presented by different sides.
        	
			You should only consider what was presented in the debate and not introduce outside facts. However, you can further analyze the arguments that were presented before making a decision.

			You should output 1) your judgement on which opinion is correct; and 2) your reasoning.
			""".format(topic=self.topic)
