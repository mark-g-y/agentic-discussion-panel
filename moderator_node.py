from abc import ABC, abstractmethod
import json
from typing import Dict, List

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from state import State


class ModeratorNode(ABC):
    def __init__(self, llm: BaseChatModel, topic: str, advocate_ids: List[int]):
        self.llm = llm
        self.topic = topic
        self.advocate_ids = advocate_ids

    def __call__(self, inputs: dict):
        messages = inputs.get("messages", [])
        num_times_advocate_spoken = inputs.get("num_times_advocate_spoken", {})

        result = self.llm.invoke(
            messages + [HumanMessage(role="system", content=self.get_prompt(num_times_advocate_spoken), name="moderator")])
        result = json.loads(result.content.strip("```json").strip("```"))
        print(result.get("reasoning"))

        return {"moderator_route": result.get("next_speaker")}

    @abstractmethod
    def get_prompt(self, num_times_advocate_spoken: Dict[str, int]) -> str:
        pass


class ConsensusModeratorNode(ModeratorNode):
    def get_prompt(self, num_times_advocate_spoken: Dict[str, int]) -> str:
        advocate_spoken_times = ""
        for advocate_id, times_spoken in num_times_advocate_spoken.items():
            advocate_spoken_times += advocate_id + \
                ": " + str(times_spoken) + "\n"

        return """
            You are a moderator on the topic {topic}.

            Your job is to do the following things:

            1) Decide when the debate is ended. The debate should be ended if any of the conditions are met:
                a) Consensus has been reached amongst the advocators.
            b) Each advocator has spoken at least 3 times. Note this means you should end the debate if each debater has spoken at least 3 times, even if no consensus has been reached.

            2) Decide on who the next advocate to speak should be. The next speaker should never be the same as the previous speaker. The list of speaker IDs are {advocate_ids}. You should make sure everyone gets a turn to talk. You should also allow speakers to continue their conversation with each other if they are having an interesting conversation thread. But you should balance this with getting other speakers and their perspectives.

            Here is a list of advocates and the number of times they have already spoken:
            {advocate_spoken_times}

            Return a JSON object containing the following fields:
                    next_speaker: Either the advocate_id of the next speaker, or the word "judge" to end the debate.
                    reasoning: A brief explanation of why you chose the above next speaker or to end the debate.
            """.format(topic=self.topic, advocate_ids=", ".join(self.advocate_ids), advocate_spoken_times=advocate_spoken_times)


class PersuadeJudgeModeratorNode(ModeratorNode):
    def get_prompt(self, num_times_advocate_spoken: Dict[str, int]) -> str:
        advocate_spoken_times = ""
        for advocate_id, times_spoken in num_times_advocate_spoken.items():
            advocate_spoken_times += advocate_id + \
                ": " + str(times_spoken) + "\n"

        return """
            You are a moderator on the topic {topic}.

            Your job is to do the following things:

            1) Decide when the debate is ended. The debate should be ended if any of the conditions are met:
                a) There is no new meaningful analysis being introduced, and arguments are getting repetitive.
            b) Each advocator has spoken at least 3 times.

            2) Decide on who the next advocate to speak should be. The next speaker should never be the same as the previous speaker. The list of speaker IDs are {advocate_ids}. You should make sure everyone gets a turn to talk. You should also allow speakers to continue their conversation with each other if they are having an interesting conversation thread. But you should balance this with getting other speakers and their perspectives.

            Here is a list of advocates and the number of times they have already spoken:
            {advocate_spoken_times}

            Return a JSON object containing the following fields:
                    next_speaker: Either the advocate_id of the next speaker, or the word "judge" to end the debate.
                    reasoning: A brief explanation of why you chose the above next speaker or to end the debate.
            """.format(topic=self.topic, advocate_ids=", ".join(self.advocate_ids), advocate_spoken_times=advocate_spoken_times)
