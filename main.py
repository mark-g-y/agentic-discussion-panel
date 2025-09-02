import os

from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

from discussion_graph import Advocate, ConsensusDiscussionGraph, PersuadeJudgeDiscussionGraph
from state import State


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", temperature=0.0, api_key=os.getenv("GEMINI_API_KEY"))


def main():

    topic = "What should I get for dinner?"

    search_tool = TavilySearch(
        max_results=5, topic="general", api_key=os.getenv("TAVILY_API_KEY"))
    advocates = [
        Advocate("advocate1", "Get something fast and easy"),
        Advocate("advocate2", "Get something healthy"),
        Advocate("advocate3", "Get something fancy")
    ]

    # Can choose one of these discussion graphs.
    # graph = ConsensusDiscussionGraph(
    #     llm, search_tool, topic, advocates).build()
    graph = PersuadeJudgeDiscussionGraph(
        llm, search_tool, topic, advocates).build()

    num_times_advocate_spoken = {
        advocate.advocate_id: 0 for advocate in advocates}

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
