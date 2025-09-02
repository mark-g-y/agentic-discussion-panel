from abc import ABC, abstractmethod
from typing import List

from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool

from advocator_agent import create_consensus_advocator_agent, create_persuade_judge_advocator_agent
from judge_node import ConsensusJudgeNode, JudgeNode, PersuadeJudgeNode
from moderator_node import ConsensusModeratorNode, ModeratorNode, PersuadeJudgeModeratorNode
from state import State


def _moderator_route_tool(state: State) -> str:
    moderator_route = state.get("moderator_route")
    if not moderator_route:
        raise ValueError("Oh no")
    print("Routing to:", moderator_route)
    if moderator_route.lower() == 'judge':
        return "judge"
    else:
        return moderator_route


class Advocate:
    advocate_id: str
    stance: str

    def __init__(self, advocate_id: str, stance: str):
        self.advocate_id = advocate_id
        self.stance = stance


class DiscussionGraph(ABC):
    def __init__(self, llm: BaseChatModel, search_tool: BaseTool, topic: str, advocates: List[Advocate]):
        self.llm = llm
        self.search_tool = search_tool
        self.topic = topic
        self.advocates = advocates

    def build(self) -> CompiledStateGraph:
        graph_builder = StateGraph(State)

        advocates_map = {}
        for advocate in self.advocates:
            advocates_map[advocate.advocate_id] = self.create_advocator_agent(
                advocate.advocate_id, advocate.stance)

        for advocate_id, advocate in advocates_map.items():
            graph_builder.add_node(advocate_id, advocate)
        graph_builder.add_node("moderator", self.get_moderator_node())
        graph_builder.add_node(
            "judge", self.get_judge_node())

        graph_builder.add_edge(START, "moderator")
        graph_builder.add_conditional_edges("moderator", _moderator_route_tool, {
            advocate.advocate_id: advocate.advocate_id for advocate in self.advocates} | {"judge": "judge"})
        for advocate in self.advocates:
            graph_builder.add_edge(advocate.advocate_id, "moderator")
        graph_builder.add_edge("judge", END)

        return graph_builder.compile()

    @abstractmethod
    def get_moderator_node(self, llm: BaseChatModel, topic: str, advocate_ids: List[str]) -> ModeratorNode:
        pass

    @abstractmethod
    def get_judge_node(self) -> JudgeNode:
        pass

    @abstractmethod
    def create_advocator_agent(self) -> CompiledStateGraph:
        pass


class ConsensusDiscussionGraph(DiscussionGraph):
    def get_moderator_node(self) -> ModeratorNode:
        return ConsensusModeratorNode(self.llm, self.topic, sorted(advocate.advocate_id for advocate in self.advocates))

    def get_judge_node(self) -> JudgeNode:
        return ConsensusJudgeNode(self.llm, self.topic)

    def create_advocator_agent(self, advocator_id, stance) -> CompiledStateGraph:
        return create_consensus_advocator_agent(self.llm, self.search_tool, advocator_id, self.topic, stance)


class PersuadeJudgeDiscussionGraph(DiscussionGraph):
    def get_moderator_node(self) -> ModeratorNode:
        return PersuadeJudgeModeratorNode(self.llm, self.topic, sorted(advocate.advocate_id for advocate in self.advocates))

    def get_judge_node(self) -> JudgeNode:
        return PersuadeJudgeNode(self.llm, self.topic)

    def create_advocator_agent(self, advocator_id: str, stance: str) -> CompiledStateGraph:
        return create_persuade_judge_advocator_agent(self.llm, self.search_tool, advocator_id, self.topic, stance)
