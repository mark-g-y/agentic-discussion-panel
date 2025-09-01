from typing import Annotated, Dict

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class State(TypedDict):
    messages: Annotated[list, add_messages]
    num_times_advocate_spoken: Dict[str, int]
    moderator_route: str
    judges_decision: str
