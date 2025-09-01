import json
from typing import List

from langchain_core.messages import HumanMessage

from state import State


class ModeratorNode:
    def __init__(self, llm, topic: str, advocate_ids: List[int]):
        self.llm = llm
        self.topic = topic
        self.advocate_ids = advocate_ids

    def __call__(self, inputs: dict):
        messages = inputs.get("messages", [])
        num_times_advocate_spoken = inputs.get("num_times_advocate_spoken", {})

        advocate_spoken_times = ""
        for advocate_id, times_spoken in num_times_advocate_spoken.items():
            advocate_spoken_times += advocate_id + \
                ": " + str(times_spoken) + "\n"

        moderator_prompt = """
		You are a moderator on the topic {topic}.

		Your job is to do the following things:

		1) Decide when the debate is ended. The debate should be ended if any of the conditions are met:
			a) There are no longer any new meaningful analysis being advanced, i.e. the debate should still continue if the different advocators are still presenting new analysis or facts, but the debate should end if the analysis becomes either a repeat of existing points or if it's no longer meaningfully advancing the conversation.
			b) Each advocator has spoken at least 3 times. Note this means you should end the debate if each debater has spoken at least 3 times, even if new meaningful analysis is being introduced.

		2) Decide on who the next advocate to speak should be. The next speaker should never be the same as the previous speaker. The list of speaker IDs are {advocate_ids}. You should make sure everyone gets a turn to talk. You should also allow speakers to continue their conversation with each other if they are having an interesting conversation thread. But you should balance this with getting other speakers and their perspectives.

		Here is a list of advocates and the number of times they have already spoken:
		{advocate_spoken_times}

		Return a JSON object containing the following fields:
			next_speaker: Either the advocate_id of the next speaker, or the word "judge" to end the debate.
			reasoning: A brief explanation of why you chose the above next speaker or to end the debate.
		""".format(topic=self.topic, advocate_ids=", ".join(self.advocate_ids), advocate_spoken_times=advocate_spoken_times)

        result = self.llm.invoke(
            messages + [HumanMessage(role="system", content=moderator_prompt, name="moderator")])
        result = json.loads(result.content.strip("```json").strip("```"))
        print(result.get("reasoning"))

        return {"moderator_route": result.get("next_speaker")}


def moderator_route_tool(state: State):
    moderator_route = state.get("moderator_route")
    if not moderator_route:
        raise ValueError("Oh no")
    print("Routing to:", moderator_route)
    if moderator_route.lower() == 'judge':
        return "judge"
    else:
        return moderator_route
