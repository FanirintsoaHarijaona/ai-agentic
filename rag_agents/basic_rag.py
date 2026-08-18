from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma 
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv
load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

documents = [
    "LangGraph is a library for building stateful multi-agent applications.",
    "LangGraph uses a graph-based approach where nodes are functions and edges define flow.",
    "State in LangGraph is a TypedDict that flows through the graph.",
    "LangGraph supports conditional edges for dynamic routing between nodes.",
    "Human-in-the-loop can be implemented using interrupt_before in LangGraph.",
]

vectorstore = Chroma.from_texts(documents,embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k":3})

template = """
Answer the question based only on the following context. 
if you cannot answer from the context, say "I don't have enough information."

Context: 
{context}

Question : {question}

Answer: 

"""

prompt = ChatPromptTemplate.from_template(template)
 
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs,"question":RunnablePassthrough()}
    | prompt
    | llm 
    | StrOutputParser()
)


answer = rag_chain.invoke("what is crewAI?")
print(answer)
