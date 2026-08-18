from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv
load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

vectorstore = Chroma.from_texts(
    texts=["Returns accepted within 30 days",
            "next friday, the ship is 50% off",
            "The sales are good in september",
            "Almost the half of the woman like man"],
    metadatas=[
        {"source":"returns_policy.pdf","page":1},
        {"source":"shipping-guide.pdf","page":4}
    ],
    embedding=embeddings
)
retriever = vectorstore.as_retriever(search_kwargs={"k":3})

def retrieve_with_sources(question: str):
    docs = retriever.invoke(question)
    print(f"{docs=}")

    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source','unknown')}\n{doc.page_content}]"
        for doc in docs
    )
    template = """
        Answer based on the context blow. Cite your sources. 
        Context : 
        {context}

        Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context":context,"question":question})
    sources = [doc.metadata.get("source") for doc in docs]
    return {"answer":answer,"sources":sources}

result = retrieve_with_sources("What is your return policy")
print(f"{result['answer']=}")
print(f"{result['sources']=}")