from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import HumanMessage

from state import State


class FormulateArgumentNode:
    def __init__(self, llm, advocator_id: str, topic: str, stance: str, discussion_goal: str) -> None:
        self.llm = llm
        self.advocator_id = advocator_id

        if discussion_goal == "consensus":
            goal_prompt = """Reach consensus with the other members of your group. Propose solutions or perspectives that allow you to compromise while achieving your desired stance."""
        elif discussion_goal == "persuade_judge":
            goal_prompt = """Convince a neutral 3rd party. You do not need to compromise with other solutions or perspectives unless you believe it will help you convince a neutral 3rd party."""
        else:
            raise ValueError(
                "desired_outcome must be one of consensus or persuade_judge")

        self.formulate_argument_prompt = """
        You are discussing the topic "{topic}" and you are arguing with the following stance: "{stance}".

		You will argue your position using 3 ways: 1) proposing points for why your solution is correct; 2) refuting opponent arguments; and 3) reconstructing your own arguments in situations where your opponent has refuted them.

        If your opponent hasn't made any arguments or if they haven't refused your arguments (e.g. if this is the start of the debate), you do not need to refute or reconstruct.

        You may achieve refutation and reconstruction by either 1) disproving what your opponent said; 2) arguing why what your opponent said is inconsequential given other arguments; or 3) proposing workarounds to what your opponent said.

		Use logic, facts, or examples in all your arguments. You have an option of using some tools to help you formulate your argument.

		The goal of your arguments are to: {goal_prompt}
		""".format(topic=topic, stance=stance, goal_prompt=goal_prompt)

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


def create_advocator_agent(llm, search_tool, advocator_id: str, topic: str, stance: str, discussion_goal: str):
    graph_builder = StateGraph(State)

    llm_with_tools = llm.bind_tools([search_tool])

    graph_builder.add_node("formulate_argument",
                           FormulateArgumentNode(llm_with_tools, advocator_id, topic, stance, discussion_goal))
    graph_builder.add_node("tools", ToolNode(tools=[search_tool]))

    graph_builder.add_edge(START, "formulate_argument")
    graph_builder.add_conditional_edges(
        "formulate_argument",
        tools_condition,
        {"tools": "tools", END: END},
    )
    graph_builder.add_edge("tools", "formulate_argument")

    return graph_builder.compile()
