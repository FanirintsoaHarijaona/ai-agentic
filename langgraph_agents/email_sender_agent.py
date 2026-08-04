from typing import TypedDict , Annotated  
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage,BaseMessage,AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages 
from langgraph.checkpoint.memory import MemorySaver

from dotenv import load_dotenv
load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

class ApprovalState(TypedDict):
    messages : Annotated[list[BaseMessage],add_messages]
    draft_email: str
    approved: bool 
    sent: bool 

def draft_email_node(state: ApprovalState) -> dict: 
    response = llm.invoke([
        SystemMessage(
            content=(
                "Draft a professional email based on the user's request."
                "Return ONLY the email content(subject and body)"
            )
        ),
        *state["messages"]
    ])
    draft = response.content[0].get("text",'')
    #print(f"{'='*60}Draft email{'='*60}\n{draft}")
    return {"draft_email":draft}

def review_node(state: ApprovalState) -> dict: 
    print("Email needing approval before sending")
    print(f"{'='*60}Draft email{'='*60}\n{state["draft_email"]}")

    approval = input("Approve this email?(yes/no):").strip().lower()
    approved = approval =="yes"
    return {"approved":approved}


def send_email_node(state:ApprovalState) -> dict: 
    print("Sending email...")
    return {
        "sent":True,
        "messages":[AIMessage(content="Email sent successfuly")]
    }

def reject_node(state: ApprovalState) -> dict: 
    return {
        "sent":False,
        "messages":[AIMessage(content="Draft email rejected")]
    }

def route_after_review_email(state:ApprovalState) -> Literal["send","reject"]: 
    if state.get("approved",False):
        return "send"
    return "reject"

workflow = StateGraph(ApprovalState)

workflow.add_node("draft",draft_email_node)
workflow.add_node("review",review_node)
workflow.add_node("send", send_email_node)
workflow.add_node("reject", reject_node)

workflow.add_edge(START,'draft')
workflow.add_edge("draft","review")

workflow.add_conditional_edges(
    "review",
    route_after_review_email,
    {
        "send":"send",
        "reject":"reject"
    }
)
workflow.add_edge("send",END)
workflow.add_edge("reject",END)

checkpointer = MemorySaver()
email_agent = workflow.compile(checkpointer=checkpointer,interrupt_before=["send"])

if __name__=="__main__":
    config = {"configurable":{"thread_id":"email_1"}}
    while True: 
        user_input = input("Add information to the email to be sent or type exit to end session:")
        if user_input.strip().lower() == 'exit':
           break
        result = email_agent.invoke({
            'messages':[HumanMessage(content=user_input)],
        },
        config=config)
         