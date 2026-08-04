import os 
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langchain.agents import create_agent
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

from tavily import TavilyClient
from duckduckgo_api_haystack import DuckduckgoApiWebSearch
import requests
from ratelimit import limits

load_dotenv()
ONE_MINUTE = 60

@tool
def web_search(query: str) -> str: 
    """
    Search the web for current information on any topic

    Args: 
        query: the topic that needed to be searched for
    """
    try: 
        client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        response = client.search(query, max_results=5)
        results = []
        for item in response.get("results",[]):
            results.append(
                f"Title: {items['title']}\n"
                f"URL: {item['url']}\n"
                f"Content: {item['content'][:300]}\n"

            )
        if not results: return "No results found for the query"
        return "\n---\n".join(results)
    except Exception as e: 
        return f"Search error: {str(e)}"

@tool 
def summarize_text(text: str, max_sentences: int = 3 ) -> str: 
    """
    Summarize the essentials of any paragraphs

    Args: 
        text: the text to summarize
        max_sentence: the maximum numbers of the text summarized
    """
    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite",temperature=0)
    response = llm.invoke(f"Summarize the following text in {max_senteces} sentences:\n{text}")
    return response.content

def research(question:str,agent,system_message: SystemMessage)-> str:
    """Run a research query through the agent"""
    try:
        result = agent.invoke({
            'messages':[system_message,HumanMessage(content=question)]
        })
        final_result = result.get('messages',[])
        if final_result: 
            return final_result[-1].content
        return final_result
    except Exception as e:
        print(str(e))
        return str(e)

@tool
def calculator (expression: str):
    """
    Compute a mathematic expression. The expression must contain only number and sign of arithmetic operations

    Args: 
        expression: mathematic expression
    """
    expr = ("01234567890+=*()/-%")
    if not all (c not in expr for c in expr):
        return 'Invalid expression'
    computed_expression = 0
    try:
        computed_expression = eval(expression)
        result = computed_expression
    except Exception as e:
        return str(e)
    return f"Result of the expression: {computed_expression}"

@tool
def search_web(query: str)->str:
    """
    Perform a web search of a topic given

    Args: 
        query: the topic to search for
    """
    websearch= DuckduckgoApiWebSearch(top_k=5)
    try:
        results = websearch.run(query=query)
        return results
    except Exception as e:
        return str(e)

@tool
def search_wikipedia(query: str) -> str: 
    """
    Perform a search on wikipedia 

    Args:
        query: the topic to search for
    """
    api_wrapper = WikipediaAPIWrapper()
    tool = WikipediaQueryRun(api_wrapper=api_wrapper)
    try: 
        results = tool.invoke(query)
        return results
    except Exception as e:
        return str(e)

@tool
@limits(calls=5,period =60) 
def news_search(category: str) -> str: 
    """
        Fetch the latest news on anything on the world

        Args: 
            category: the category of the research
    """
    endpoint = "https://newsapi.org/v2/top-headlines"
    results = None
    try:    
        results = requests.post(endpoint,json={"category":category},timeout=5)
        results.raise_status()
        return results
    except Exception as e: 
        return str(e)
    


def main(agent,system_message):
    print("Web Search agent")
    print("Type your research question (or type 'exit' to quit)\n")

    while True:
        question = input("Question:")
        if question.strip().lower() == 'exit':
            print("System stop")
            break
        answer = research(question, agent,system_message)
        print(f"{answer=}")
        

if __name__=="__main__":
    llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite",temperature=0)
    tools = [web_search, summarize_text,calculator,search_wikipedia,search_web,news_search]
    agent = create_agent(llm,tools)
    system_message = SystemMessage(
        content=(
            """You are a research assistant and a calculator. When asked a question.\n
            1. Search the web for relevant, current information\n
            2. Analyze and synthesize the results\n
            3. Provide a clear, well-structured answer with sources\n
            4. If the search results are insufficient, search again with different terms\n
            5. Provide in the response all the tools that you used before arriving to the final result. Precise the names of the functions.\n
            6. If a problem appears when using a tool, choose another tools
            7. If you're gonna need to compute something, just only extract the arithmetic information and feed it to the tool (e.g: what is the half of 8? expression to enter in the tool 8/2). Proceed step by step
            8. Always cite the sources."""
        )
    )
    main(agent,system_message)