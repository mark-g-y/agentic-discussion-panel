import os

from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

from advocator_agent import create_advocator_agent
from judge_node import JudgeNode
from moderator_node import ModeratorNode, moderator_route_tool
from state import State


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", temperature=0.0, api_key=os.getenv("GEMINI_API_KEY"))


def main():
    graph_builder = StateGraph(State)

    topic = "What should I get for dinner?"
    discussion_goal = "consensus"  # Can also be "persuade_judge"

    search_tool = TavilySearch(
        max_results=5, topic="general", api_key=os.getenv("TAVILY_API_KEY"))
    advocates = {
        "advocate1": create_advocator_agent(llm, search_tool, "advocate1", topic, "Get something fast and easy", discussion_goal),
        "advocate2": create_advocator_agent(llm, search_tool, "advocate2", topic, "Get something healthy", discussion_goal),
        "advocate3": create_advocator_agent(llm, search_tool, "advocate3", topic, "Get something fancy", discussion_goal)
    }

    for advocate_id, advocate in advocates.items():
        graph_builder.add_node(advocate_id, advocate)
    graph_builder.add_node("moderator", ModeratorNode(
        llm, topic, sorted(advocates.keys()), discussion_goal))
    graph_builder.add_node("judge", JudgeNode(llm, topic, discussion_goal))

    graph_builder.add_edge(START, "moderator")
    graph_builder.add_conditional_edges("moderator", moderator_route_tool, {
        advocate_id: advocate_id for advocate_id in advocates.keys()} | {"judge": "judge"})
    for advocate_id in advocates.keys():
        graph_builder.add_edge(advocate_id, "moderator")
    graph_builder.add_edge("judge", END)

    graph = graph_builder.compile()

    num_times_advocate_spoken = {
        advocate_id: 0 for advocate_id in advocates.keys()}

    for chunk in graph.stream(input={"messages": [{"role": "user", "content": "Help me resolve this topic: {topic}.".format(topic=topic)}], "num_times_advocate_spoken": num_times_advocate_spoken}, config={"recursion_limit": 100}):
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
