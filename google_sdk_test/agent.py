import json 
import os 
from dotenv import load_dotenv 
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

def get_weather(city: str) -> str: 
    """ Simulate getting weather data."""
    weather_data = {
        "Tokyo":{
            "temp":19, 
            "condition":"Rainy",
            "humidity":65
        },
        "London":{
            "temp":18, 
            "condition":"Cloudy",
            "humidity":70
        },
        "New York":{
            "temp":25, 
            "condition":"Sunny",
            "humidity":45
        }
    }
    data = weather_data.get(city,{"temp":0,"condition":"Unknown","humidity":0})
    return json.dumps({"city":city,**data})

def calculate(expression: str) -> str: 
    """safely evaluate a math experession"""
    try: 
        allowed_chars = set("0123456789+-*/.()^")
        if all(c in allowed_chars for c in expression):
            result = eval(expression)
            return json.dumps({"expression":expression,"result":result})
        return json.dumps({"error":"Expression can't be computed"})
    except Exception as e:
        return json.dumps({"error":str(e)})

def searches_contact(name: str) -> str: 
    contacts = {
        "Alice":{ "email":"alice@gmail.com","num":"+261 34 25 398 89"},
        "Bob": {"email":"bob@bob.com","num":"+3312142423"},
        "Carter":{"email":"carter@carter.hum","num":"+224353898"}
    }
    contact = contacts.get(name,{"email":"Unknown person","num":"unknown num"})
    return json.dumps({"name":name,**contact})

available_tools = {
    "get_weather":get_weather,
    "calculate":calculate,
    "searches_contact":searches_contact
}

get_weather = types.FunctionDeclaration(
            name="get_weather",
            description="get the current weather for a city", 
            parameters_json_schema={
                "type":"object",
                "properties":{
                    "city":{
                        "type":"string",
                        "description":"The city name (e.g: Tokyo, London)"
                    }
                },
                "required":["city"]
            }
)
calculator = types.FunctionDeclaration(
            name="calculate",
            description="Compute an expression", 
            parameters_json_schema={
                "type":"object",
                "properties":{
                    "expression":{
                        "type":"string",
                        "description":"The math expression(eg: '2+2','1 * 1')"
                    }
                },
                "required":["expression"]
            }
)
search_contact = types.FunctionDeclaration(
    name="searches_contact",
    description="Searches for a contact of a person", 
    parameters_json_schema={
        "type":"object",
        "properties":{
            "name":{
                "type":"string",
                "description":"The name of the person (eg: Paul, Mac)"
            }
        },
        "required":["name"]
    }
)

tools = types.Tool(function_declarations=[get_weather,calculator,search_contact])
def run_agent(user_input: str,messages, max_steps: int=5,) ->str: 
    """Run the agent loop with ReACT-style reasoning."""
    messages.extend([
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_input)]
        ),
        types.Content(
            role="system",
            parts=[types.Part.from_text(text="""You are Alfred in batman and the user is batman. So consider that when answering questions .Think step by step about what the user needs.
                  Use tools when you need external data or calculations.
                "When you have enough information, respond directly""")]
        )
        
    ])
    track_api_call = 0
    for step in range(max_steps):
        print(f"\n-----Step {step+1}----")

        response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents =messages,
            config=types.GenerateContentConfig(tools=[tools])
        )
        message = response.candidates[0].content
        print(f"{message}")
        messages.append(message)
        if not response.function_calls:
            print(f"Agent: {response.text}")
            return response.text

        for tool_call in response.function_calls: 
            func_name = tool_call.name
            #print(f"{type(tool_call.args)=}")
            func_args = tool_call.args

            print(f"Tool call: {func_name}({func_args})")

            if func_name in available_tools: 
                try:
                    result = available_tools[func_name](**func_args)
                    track_api_call += 1
                except Exception as e:
                    print(f"Error on tool calling :{str(e)}")
            else: 
                result = json.dumps({"error":f"Unnknown tool:{func_name}"})

            #print(f"{result=}")

            messages.append(
                types.Content(
                role="user",
                parts=[types.Part.from_text(text=result)]
            ))
            print(f"{track_api_call=}")
    #client.close()
    return "Agent reached maximum steps without completing the task"


def main():
    print("Ai Agent Started. Type 'exit' to quit.\n")
    messages = []
    while True: 
        user_input = input("You: ")
        if user_input.lower()=="exit":
            print("Goodbye")
            break
        run_agent(user_input,messages)
        print()
    client.close()
if __name__=="__main__":
    main()