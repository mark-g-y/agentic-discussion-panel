from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage

from state import State


class FormulateArgumentNode:
    def __init__(self, llm, advocator_id: str, topic: str, stance: str) -> None:
        self.llm = llm
        self.advocator_id = advocator_id
        self.formulate_argument_prompt = """
		You are discussing the topic "{topic}" and you are arguing with the following stance: "{stance}".

		You will argue your position using 4 ways: 1) Proposing a solution to the topic based on your stance; 2) proposing points for why your solution is correct; 3) refuting opponent arguments; and 4) reconstructing your own arguments in situations where your opponent as refused them.

		If your opponent hasn't made any arguments or if they haven't refused your arguments (e.g. if this is the start of the debate), you do not need to refute or reconstruct.

		You may achieve refutation and reconstruction by either 1) disproving what your opponent said; 2) arguing why what your opponent said is inconsequential given other arguments; or 3) proposing workarounds to what your opponent said.

		Use logic, facts, or examples in all your arguments.

		Most importantly - you are trying to reach consensus with the other groups members. You may compromise as needed.
		""".format(topic=topic, stance=stance)

    def __call__(self, inputs: dict):
        messages = inputs.get("messages", [])
        result = self.llm.invoke(messages + [HumanMessage(
            role="system", content=self.formulate_argument_prompt, name=self.advocator_id)])
        result.name = self.advocator_id
        result.content = "Advocate: {advocator_id} \n".format(
            advocator_id=self.advocator_id) + result.content

        num_times_advocate_spoken = inputs.get("num_times_advocate_spoken")
        num_times_advocate_spoken[self.advocator_id] += 1

        return {"messages": [result], "num_times_advocate_spoken": num_times_advocate_spoken}


def create_advocator_agent(llm, advocator_id: str, topic: str, stance: str):
    graph_builder = StateGraph(State)

    graph_builder.add_node("formulate_argument",
                           FormulateArgumentNode(llm, advocator_id, topic, stance))
    graph_builder.add_edge(START, "formulate_argument")
    graph_builder.add_edge("formulate_argument", END)

    return graph_builder.compile()
