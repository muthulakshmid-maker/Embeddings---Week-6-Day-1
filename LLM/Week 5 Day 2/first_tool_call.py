import json

from google import genai
from google.genai import types

client = genai.Client()

MODEL = "gemini-3.5-flash-lite"

weather_data = {
    "Chennai": {"temperature": 31, "condition": "light rain"},
    "Mumbai": {"temperature": 29, "condition": "cloudy"},
    "Delhi": {"temperature": 25, "condition": "sunny"},
}


def get_weather(city):
    return weather_data.get(
        city, {"temperature": None, "condition": "Weather data unavailable"}
    )


# Define tool schema
weather_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_weather",
            description="Get current weather information for a city.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "Name of the city"}
                },
                "required": ["city"],
            },
        )
    ]
)

question = "Is it raining in Chennai?"

response = client.models.generate_content(
    model=MODEL,
    contents=question,
    config=types.GenerateContentConfig(tools=[weather_tool], temperature=0),
)

for part in response.candidates[0].content.parts:
    if part.function_call:
        function_call = part.function_call

        print(
            f"Tool requested: {function_call.name}"
            f"({json.dumps(dict(function_call.args))})"
        )

        if function_call.name == "get_weather":
            result = get_weather(**dict(function_call.args))

            tool_response = types.Part.from_function_response(
                name=function_call.name, response=result
            )

            final_response = client.models.generate_content(
                model=MODEL,
                contents=[
                    question,
                    response.candidates[0].content,
                    types.Content(role="user", parts=[tool_response]),
                ],
                config=types.GenerateContentConfig(temperature=0),
            )

            print("Final:", final_response.text)
