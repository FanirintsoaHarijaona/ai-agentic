import os 

from typing import Literal, TypedDict, Annotated
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage,AIMessage,BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

class RouterState(TypedDict):
    messages : Annotated[list[BaseMessage],add_messages]
    category: str
    response: str

def classify_node(state: RouterState) -> dict:
    last_message = state['messages'][-1].content

    response = llm.invoke([
        SystemMessage(content=(
            "classify this message" 
            "Respond with ONLY the category name."
            "Categories: question, complaint, feature_request, praise"
        )),
        HumanMessage(content=last_message)
    ])

    category = response.content[0].get("text","")
    print(f"{category=}")
    valid_categories = {"question","complaint","feature_request","praise"}
    if category not in valid_categories: 
        category ="question"
    return {"category":category}

def handle_question(state: RouterState) -> dict :
    response = llm.invoke([
        SystemMessage(content="You a helpful assistant. Answer the question clearly and concisely"),
        *state["messages"]
    ])
    print(f"{response.content=}")
    return {
        "response": response.content, 
        "messages": [AIMessage(content=response.content)]
    }
    
def handle_complaint(state:RouterState) -> dict:
    response = llm.invoke([
        SystemMessage(content=(
            "You are a customer service agent. The user has a complaint."
            "Respond with empathy , acknowledge the issue, and offer a solution or next steps"
        )),
        *state["messages"]
    ])
    return {
        "response":response.content,
        "messages":[AIMessage(content=response.content)]
    }
def handle_feature_request(state: RouterState) -> dict: 
    response = llm.invoke([
        SystemMessage(content=
        "You are a product manager assistant. The user is requesting a feature."
        "Thank them for the suggestion, ask clarifying questions if needed "
        "and let them know the feedback has been logged"
        ),
        *state["messages"]
    ])
    return {
        "response":response.content, 
        "messages": [AIMessage(content=response.content)]
    }
def handle_praise(state: RouterState) -> dict: 
    response = llm.invoke([
        SystemMessage(
            content=(
                "The user is giving positive feedback. Thank them warmly"
                "and let them know their feedback motivates the team"
            )
        ),
        *state["messages"]
    ])
    return {
        "response":response.content, 
        "messages": [AIMessage(content=response.content)]
    }

def route_by_category(state: RouterState) -> Literal[
    "handle_question", "handle_complaint",
    "handle_feature_request","handle_praise"
]:
    category = state.get("category","question")
    return f"handle_{category}"

workflow = StateGraph(RouterState)

workflow.add_node("classify",classify_node)
workflow.add_node("handle_question",handle_question)
workflow.add_node("handle_complaint",handle_complaint)
workflow.add_node("handle_feature_request",handle_feature_request)
workflow.add_node("handle_praise",handle_praise)

workflow.add_edge(START,"classify")
workflow.add_conditional_edges(
    "classify",
    route_by_category,
    {
        "handle_question":'handle_question', 
        "handle_complaint": 'handle_complaint', 
        "handle_feature_request":'handle_feature_request', 
        "handle_praise": 'handle_praise'
    }
)

workflow.add_edge("handle_question",END)
workflow.add_edge("handle_complaint",END)
workflow.add_edge("handle_feature_request",END)
workflow.add_edge("handle_praise",END)

router_agent = workflow.compile()

def process_message(message: str) -> str: 
    result = router_agent.invoke({
        "messages": [HumanMessage(content=message)],
        #"category":"",
        #"response":"",
    })
    return result["response"]

if __name__=="__main__":
    while True: 
        user_input = input("Enter your message:")
        if user_input.strip().lower() == "exit":
            break 
        response = process_message(user_input)
        print(f"Agent: {response}")

