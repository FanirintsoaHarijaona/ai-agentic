from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma 
from langchain_core.tools import tool
from langchain.agents import create_agent

from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

product_docs = [
     "The Pro Plan costs $29/month and includes unlimited API calls.",
    "The Starter Plan is free and includes 1000 API calls per month.",
    "The Enterprise Plan has custom pricing and dedicated support.",
    "All plans include email support with 24-hour response time.",
    "Pro and Enterprise plans include priority chat support.",
    "API rate limits: Starter 10 req/s, Pro 100 req/s, Enterprise unlimited.",
]

vectorstore = Chroma.from_texts(product_docs, embeddings)

@tool 
def search_knowledge_base(query : str) -> str: 
    """
        Search the product knnwoledge base for relevant information
    """
    docs = vectorstore.similarity_search(query, k=3)
    return "\n".join(doc.page_content for doc in docs)

@tool 
def get_current_date() -> str: 
    """
        Get the current date
    """
    return datetime.now().strftime("%Y-%m-%d")

agent = create_agent(
    model= llm, 
    tools = [search_knowledge_base,get_current_date],
    system_prompt = "You are helpful product support agent. Use the knowledge base to answer questions accurately."
)

response = agent.invoke({
    "messages": [{"role":"user", "content":"What's the rate limit on the pro plan"}]
})

print(response["messages"][-1].content)

