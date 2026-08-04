from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    messages : Annotated[list[BaseMessage],add_messages]
    current_stp: str
    result: str

def step_one(state: AgentState) -> dict: 
    return {"current_step":"step_one","result":"Processed step one"}

def step_two(state: AgentState) -> dict: 
    return {"current_step":"step_two","result":"Processed step two"}

graph = StateGraph(AgentState)
graph.add_node("step_one",step_one)
graph.add_node("step_two",step_two)

graph.add_edge(START,"step_one")
graph.add_edge("step_one","step_two")
graph.add_edge("step_two",END)


app = graph.compile()
result = app.invoke({
    "messages":[],
    "current_step":"",
    "result":""
})

print(result["result"])