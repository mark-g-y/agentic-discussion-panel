import json
import os
from typing import Annotated, Dict, List

from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", temperature=0.0, api_key=os.getenv("GEMINI_API_KEY"))


class State(TypedDict):
    messages: Annotated[list, add_messages]
    num_times_advocate_spoken: Dict[str, int]
    moderator_route: str
    judges_decision: str


class FormulateArgumentNode:
    def __init__(self, advocate_id: str, topic: str, stance: str) -> None:
        self.advocate_id = advocate_id
        self.formulate_argument_prompt = """
		You are discussing the topic "{topic}" and you are arguing with the following stance: "{stance}".

		You will argue your position using 3 ways: 1) proposing points for why your stance is correct; 2) refuting opponent arguments; and 3) reconstructing your own arguments in situations where your opponent as refused them.

		If your opponent hasn't made any arguments or if they haven't refused your arguments (e.g. if this is the start of the debate), you do not need to refute or reconstruct.

		You may achieve refutation and reconstruction by either 1) disproving what your opponent said; 2) arguing why what your opponent said is inconsequential given other arguments; or 3) proposing workarounds to what your opponent said.

		Use logic, facts, or examples in all your arguments. 
		""".format(topic=topic, stance=stance)

    def __call__(self, inputs: dict):
        messages = inputs.get("messages", [])
        result = llm.invoke(messages + [HumanMessage(
            role="system", content=self.formulate_argument_prompt, name=self.advocate_id)])
        result.name = self.advocate_id
        result.content = "Advocate: {advocate_id} \n".format(
            advocate_id=self.advocate_id) + result.content

        num_times_advocate_spoken = inputs.get("num_times_advocate_spoken")
        num_times_advocate_spoken[self.advocate_id] += 1

        return {"messages": [result], "num_times_advocate_spoken": num_times_advocate_spoken}


def create_advocate_agent(advocate_id: str, topic: str, stance: str):
    graph_builder = StateGraph(State)

    graph_builder.add_node("formulate_argument",
                           FormulateArgumentNode(advocate_id, topic, stance))
    graph_builder.add_edge(START, "formulate_argument")
    graph_builder.add_edge("formulate_argument", END)

    return graph_builder.compile()


class ModeratorNode:
    def __init__(self, topic: str, advocate_ids: List[int]):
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

        result = llm.invoke(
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


class JudgeNode:
    def __init__(self, topic: str):
        self.judge_prompt = """
		You are a judge on the debated topic {topic}.
		Your job is to decide which opinion is the correct one after reading the debate and the different arguments presented by different sides.
		You should only consider what was presented in the debate and not introduce outside facts. However, you can further analyze the arguments that were presented before making a decision.
		You should output 1) your judgement on which opinion is correct; and 2) your reasoning.
		""".format(topic=topic)

    def __call__(self, inputs: dict):
        messages = inputs.get("messages", [])
        result = llm.invoke(
            messages + [HumanMessage(role="system", content=self.judge_prompt, name="judge")])

        return {"judges_decision": result.content}


def main():
    graph_builder = StateGraph(State)

    topic = "What should I get for dinner?"

    advocates = {
        "advocate1": create_advocate_agent("advocate1", topic, "Get takeout"),
        "advocate2": create_advocate_agent("advocate2", topic, "Cook something"),
        "advocate3": create_advocate_agent("advocate3", topic, "Go out to a fancy restaurant")
    }

    for advocate_id, advocate in advocates.items():
        graph_builder.add_node(advocate_id, advocate)
    graph_builder.add_node("moderator", ModeratorNode(
        topic, sorted(advocates.keys())))
    graph_builder.add_node("judge", JudgeNode(topic))

    graph_builder.add_edge(START, "moderator")
    graph_builder.add_conditional_edges("moderator", moderator_route_tool, {
                                        advocate_id: advocate_id for advocate_id in advocates.keys()} | {"judge": "judge"})
    for advocate_id in advocates.keys():
        graph_builder.add_edge(advocate_id, "moderator")
    graph_builder.add_edge("judge", END)

    graph = graph_builder.compile()

    num_times_advocate_spoken = {
        advocate_id: 0 for advocate_id in advocates.keys()}

    for chunk in graph.stream(input={"messages": [], "num_times_advocate_spoken": num_times_advocate_spoken}, config={"recursion_limit": 100}):
        for node, state in chunk.items():
            if node == "moderator":
                print(node, state)
            elif node == "judge":
                print("\n--------\n")
                print("Judge's Decision:")
                print(state["judges_decision"])
            else:
                print(state["messages"][-1].name,
                      state["messages"][-1].content)


if __name__ == "__main__":
    main()
