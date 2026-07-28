import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
import json
from operator import itemgetter

load_dotenv()

class CodeReview(BaseModel):
    language: str = Field(description= "The programming language of the code")
    issues: list[str] = Field(description="List of issues found in the code")
    suggestions: list[str] = Field(description="List of improvement suggestions")
    rating: int= Field(description="Code quality rating from 1 to 10")
    summary: str = Field(description="One-paragraph summary of the review")

def review_code(code:str,chain) -> dict: 
    result = chain.invoke({
        "code":code,
        "format_instructions":parser.get_format_instructions()
    })
    return result

def display_review(review:dict) -> None:
    print(f"\n{'='*60}")
    print(f"CODE REVIEW ")
    print(f"Rating: { review['rating']}/10")
    print(f"{'='*60}")

    print(f"\n Summary:\n{review['summary']}")
    if review["issues"]:
        print(f"Issues found:{len(review['issues'])}")
        for i, issue in enumerate(review['issues'],1):
            print(f"{i}:{issue}")
    if review["suggestions"]:
        print(f"\nSuggestions ({len(review['suggestions'])})")
        for i, suggestion in enumerate(review["suggestions"],1):
            print(f" {i}:{suggestion}")
    print(f"\n{'='*60}")

def get_session_history(session_id:str):
    if session_id not in store: 
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]



    
if __name__ =="__main__":
    parser = JsonOutputParser(pydantic_object=CodeReview)
    prompt= ChatPromptTemplate.from_messages([
        (
        "system", 
        "You're an expert code reviewer and a cleaner code professional. Analyze if a provided code snippet is given"
        "and provide a detailed review, or execute the cleaning of the code given earlier if it's in the request. Analyze each line in detal and be specific"
        "if they asked other thing that isn't code ,just respond that you don't know and apologize"
        "{format_instructions}"
        ), 
        MessagesPlaceholder(variable_name="history"),
        (
            "user",
            "{instruction}"
        )
    ])

    model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite",temperature=0)
    chain = prompt | model
    #chain2 = chain | itemgetter("issues") |model | parser2 
    while True:
        first_input =input("Would you like to continue (Yes|No)?")
        if first_input.strip().lower() == "n": 
            print("System stop")
            break
        user_input = []
        print("Paste the code that i should review. And write 'done' in the next line when your request is finished")
        while True: 
            line_input = input()
            if line_input.strip().lower() =="done":
                break
            user_input.append(line_input)
        user_input_string = "\n".join(user_input)
        # for adding memory of the past conversation in the same session
        store = {}
        print(f"{'='*60} Begining of the code review {'='*60}")
        chain_with_history = RunnableWithMessageHistory(
            chain, 
            get_session_history,
            input_messages_key="instruction",
            history_messages_key="history" 
        )
        configurable = {"configurable":{"session_id":123}}
        response = chain_with_history.invoke({"instruction":user_input_string,"format_instructions":parser.get_format_instructions()},config=configurable)
        #print(f"{response.keys()=}")
        display_review(response)
        

