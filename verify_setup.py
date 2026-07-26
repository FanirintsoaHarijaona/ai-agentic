import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
load_dotenv()

if __name__=="__main__":

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("There is no Google API KEY")
    else: 
        llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash",
            temperature=0.7, 
            max_retries=2
        )
        response = llm.invoke("Hello, i'm batman")
        print(f"{response.content=}")
        print("Setup complete and verified")
