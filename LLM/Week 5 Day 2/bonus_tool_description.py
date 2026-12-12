from google import genai
from google.genai import types

client = genai.Client()

MODEL = "gemini-3.5-flash-lite"


def get_order_status(order_id):
    return {"order_id": order_id, "status": "Shipped"}


def get_customer(customer_id):
    return {"customer_id": customer_id, "name": "Arun", "email": "arun@example.com"}


def test_tool_description(description):
    tool = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="get_order_status",
                description=description,
                parameters_json_schema={
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
            ),
            types.FunctionDeclaration(
                name="get_customer",
                description=(
                    "Use this tool to retrieve customer "
                    "name and email using a customer ID."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {"customer_id": {"type": "string"}},
                    "required": ["customer_id"],
                },
            ),
        ]
    )

    response = client.models.generate_content(
        model=MODEL,
        contents="Find the status of order ORD101.",
        config=types.GenerateContentConfig(tools=[tool], temperature=0),
    )

    print("\nTool description:", description)

    for part in response.candidates[0].content.parts:
        if part.function_call:
            print("Selected tool:", part.function_call.name)
            print("Arguments:", dict(part.function_call.args))


print("TEST 1: VAGUE DESCRIPTION")

test_tool_description("Get information.")

print("\nTEST 2: IMPROVED DESCRIPTION")

test_tool_description(
    "Use this tool only when the user asks about "
    "shipping or delivery status of an order. "
    "Requires an order ID and returns its shipping status."
)
