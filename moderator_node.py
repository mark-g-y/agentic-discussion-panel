import json
from typing import List

from langchain_core.messages import HumanMessage

from state import State


class ModeratorNode:
    def __init__(self, llm, topic: str, advocate_ids: List[int], discussion_goal: str):
        self.llm = llm
        self.topic = topic
        self.advocate_ids = advocate_ids
        self.discussion_goal = discussion_goal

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
                        {debate_end_condition}

                2) Decide on who the next advocate to speak should be. The next speaker should never be the same as the previous speaker. The list of speaker IDs are {advocate_ids}. You should make sure everyone gets a turn to talk. You should also allow speakers to continue their conversation with each other if they are having an interesting conversation thread. But you should balance this with getting other speakers and their perspectives.

                Here is a list of advocates and the number of times they have already spoken:
                {advocate_spoken_times}

                Return a JSON object containing the following fields:
                        next_speaker: Either the advocate_id of the next speaker, or the word "judge" to end the debate.
                        reasoning: A brief explanation of why you chose the above next speaker or to end the debate.
                """.format(topic=self.topic, advocate_ids=", ".join(self.advocate_ids), advocate_spoken_times=advocate_spoken_times, debate_end_condition=self.get_debate_end_condition())

        result = self.llm.invoke(
            messages + [HumanMessage(role="system", content=moderator_prompt, name="moderator")])
        result = json.loads(result.content.strip("```json").strip("```"))
        print(result.get("reasoning"))

        return {"moderator_route": result.get("next_speaker")}

    def get_debate_end_condition(self):
        if self.discussion_goal == "consensus":
            evaluation_prompt = """
            			a) Consensus has been reached amongst the advocators.
                        b) Each advocator has spoken at least 1 times. Note this means you should end the debate if each debater has spoken at least 1 times, even if no consensus has been reached.
                """
        elif self.discussion_goal == "persuade_judge":
            evaluation_prompt = """
            a) There is no new meaningful analysis being introduced, and arguments are getting repetitive.
            b) Each advocator has spoken at least 3 times.
            """
        else:
            raise ValueError(
                "desired_outcome must be one of consensus or persuade_judge")


def moderator_route_tool(state: State):
    moderator_route = state.get("moderator_route")
    if not moderator_route:
        raise ValueError("Oh no")
    print("Routing to:", moderator_route)
    if moderator_route.lower() == 'judge':
        return "judge"
    else:
        return moderator_route
