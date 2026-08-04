from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage,SystemMessage,HumanMessage,AIMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode

from typing import TypedDict, Annotated,Literal
from dotenv import load_dotenv
from tavily import TavilyClient
import os

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

class ReportState(TypedDict):
    messages : Annotated[list[BaseMessage],add_messages]
    topic : str
    search_results : str
    draft_report: str
    accepted  : bool
    final_report: str

@tool 
def web_search(query: str) -> str: 
    """
        Search the web for information on a topic

        Args: 
            query: the search query
    """
    print("Search through the web")
    try:
        client = TavilyClient(api_key=os.getenv("TAVILY_API_key"))
        print("Entered in Tavily")
        response = client.search(query, max_results=5)
        results = []
        for item in response.get("results",[]):
            results.append(
                f"Title:{item['title']}"
                f"URL: {item['url']}\n"
                f"Content:{item["content"][:500]}"
            )
        print(f"{results=}")
        return "\n---\n".join(results)

    except Exception as e:
        print(f"{str(e)=}")
        return f"Search error: {str(e)}"
llm_with_tools = llm.bind_tools([web_search])

def agent_node(state: ReportState) ->dict: 
    print(f"{state['messages']=}")
    response = llm_with_tools.invoke(state['messages'])
    print(f"{response=}")
    return {
        "messages":[response]
    }

def search_results_node(state: ReportState) -> dict: 
    print("search_results_node")
    last_message = state["messages"][-1].content
    return {
        "search_results":last_message
    }

def summary_node(state: ReportState) -> dict: 
    print("sumarry_node")
    response = llm.invoke([
        SystemMessage(content=(
            "Summarize all the essentials of the results into one paragraph of five sentences maximum"
            "Make it like a report"
        )),
        *state["messages"],
        HumanMessage(content=state["search_results"])
    ])
    return {
        "draft_report":response.content[0].get("text","")
    } 

def review_report_node(state: ReportState) -> dict: 
    print("review_report_node")
    print(f"Draft report:\n {state["draft_report"]}")
    user_input = input("Does it summarize the topic you wanted for to write in your report?(yes|no):")
    accepted = user_input.strip().lower() == "yes"
    final_report = state["draft_report"] if accepted else ""
    return {
        "accepted":accepted,
        "final_report":final_report
    }

def route_review_node(state: ReportState) -> Literal["rejected","approved"]:
    if state["accepted"] : return "approved"
    return ["rejected"]

def rejected_node(state:ReportState) ->dict:
    print("Draft rejected")
    return {
        'messages':[AIMessage(content="Draft report rejected")]
    }

def write_report_node(state: ReportState) -> dict:
    print("Generating report file ...")
    with open("report.txt","w") as f:
        f.write(state["final_report"])
    return {
        "messages":[AIMessage(content="Report saved successfully!!!")]
    }


workflow = StateGraph(ReportState)
workflow.add_node("query",agent_node)
workflow.add_node("web_search",ToolNode([web_search]))
workflow.add_node("search_result",search_results_node)
workflow.add_node("summary",summary_node)
workflow.add_node("review",review_report_node)
workflow.add_node("write_report",write_report_node)
workflow.add_node("reject_report",rejected_node)

workflow.add_edge(START,"query")
workflow.add_edge("query","web_search")
workflow.add_edge("web_search","search_result")
workflow.add_edge("search_result","summary")
workflow.add_edge("summary","review")
workflow.add_conditional_edges(
    "review",
    route_review_node,
    {
        "rejected": "reject_report",
        "approved": "write_report"
    }
)
workflow.add_edge("reject_report",END)
workflow.add_edge("write_report",END)

checkpointer = MemorySaver()
researcher_agent = workflow.compile(checkpointer=checkpointer,interrupt_before=["write_report"])

if __name__=="__main__":
    config = {"configurable":{"thread_id":"test_id"}}
    while True: 
        user_input = input("What topic do you want to search for?").strip().lower()
        if user_input == "exit":break
        response = researcher_agent.invoke({
           'messages': [HumanMessage(content=user_input)]
        },config=config)
        if researcher_agent.get_state(config).next:
           researcher_agent.invoke(None,config=config)
