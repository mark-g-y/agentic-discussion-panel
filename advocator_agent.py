from abc import ABC, abstractmethod

from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool

from state import State


class FormulateArgumentNode(ABC):
    def __init__(self, llm: BaseChatModel, advocator_id: str, topic: str, stance: str) -> None:
        self.llm = llm
        self.advocator_id = advocator_id
        self.topic = topic
        self.stance = stance

    def __call__(self, inputs: dict):
        messages = inputs.get("messages", [])
        result = self.llm.invoke(messages + [HumanMessage(
            role="system", content=self.get_prompt(), name=self.advocator_id)])
        result.name = self.advocator_id
        result.content = "Advocate: {advocator_id} \n".format(
            advocator_id=self.advocator_id) + result.content

        num_times_advocate_spoken = inputs.get("num_times_advocate_spoken")
        num_times_advocate_spoken[self.advocator_id] += 1

        return {"messages": [result], "num_times_advocate_spoken": num_times_advocate_spoken}

    @abstractmethod
    def get_prompt(self) -> str:
        pass


class FormulateConsensusArgumentNode(FormulateArgumentNode):
    def get_prompt(self) -> str:
        return """
            You are discussing the topic "{topic}" and you are arguing with the following stance: "{stance}".

            You will argue your position using 4 ways: 1) proposing solutions that support your stance; 2) proposing points for why your solution is correct; 3) refuting opponent arguments; and 4) reconstructing your own arguments in situations where your opponent has refuted them.

            If your opponent hasn't made any arguments or if they haven't refused your arguments (e.g. if this is the start of the debate), you do not need to refute or reconstruct.

            You may achieve refutation and reconstruction by either 1) disproving what your opponent said; 2) arguing why what your opponent said is inconsequential given other arguments; or 3) proposing workarounds to what your opponent said.

            Use logic, facts, or examples in all your arguments. You have an option of using some tools to help you formulate your argument.

            Most importantly - the goal of your arguments are to reach consensus with the other members of your group. Engage with the discussions proposed by the other advocators. You can compromise in the discussion a long as you maintain your stance.
            """.format(topic=self.topic, stance=self.stance)


class FormulatePersuadeJudgeArgumentNode(FormulateArgumentNode):
    def get_prompt(self) -> str:
        return """
            You are discussing the topic "{topic}" and you are arguing with the following stance: "{stance}".

            You will argue your position using 3 ways: 1) proposing points for why your solution is correct; 2) refuting opponent arguments; and 3) reconstructing your own arguments in situations where your opponent has refuted them.

            If your opponent hasn't made any arguments or if they haven't refused your arguments (e.g. if this is the start of the debate), you do not need to refute or reconstruct.

            You may achieve refutation and reconstruction by either 1) disproving what your opponent said; 2) arguing why what your opponent said is inconsequential given other arguments; or 3) proposing workarounds to what your opponent said.

            Use logic, facts, or examples in all your arguments. You have an option of using some tools to help you formulate your argument.

            Most importantly - your goal is to persuade a neutral 3rd party.
            """.format(topic=self.topic, stance=self.stance)


def _create_advocator_agent(llm: BaseChatModel, search_tool: BaseTool, formulate_argument_node: FormulateArgumentNode) -> CompiledStateGraph:
    graph_builder = StateGraph(State)

    graph_builder.add_node("formulate_argument", formulate_argument_node)
    graph_builder.add_node("tools", ToolNode(tools=[search_tool]))

    graph_builder.add_edge(START, "formulate_argument")
    graph_builder.add_conditional_edges(
        "formulate_argument",
        tools_condition,
        {"tools": "tools", END: END},
    )
    graph_builder.add_edge("tools", "formulate_argument")

    return graph_builder.compile()


def create_consensus_advocator_agent(llm: BaseChatModel, search_tool: BaseTool, advocator_id: str, topic: str, stance: str) -> CompiledStateGraph:
    llm_with_tools = llm.bind_tools([search_tool])
    return _create_advocator_agent(llm, search_tool, FormulateConsensusArgumentNode(llm_with_tools, advocator_id, topic, stance))


def create_persuade_judge_advocator_agent(llm: BaseChatModel, search_tool: BaseTool, advocator_id: str, topic: str, stance: str) -> CompiledStateGraph:
    llm_with_tools = llm.bind_tools([search_tool])
    return _create_advocator_agent(llm, search_tool, FormulatePersuadeJudgeArgumentNode(llm_with_tools, advocator_id, topic, stance))
