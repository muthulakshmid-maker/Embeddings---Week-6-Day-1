import json

from google import genai
from google.genai import types

client = genai.Client()

MODEL = "gemini-3.5-flash-lite"

orders = {
    "ORD101": {"status": "Shipped", "delivery": "December 14"},
    "ORD102": {"status": "Processing", "delivery": "December 16"},
    "ORD103": {"status": "Delivered", "delivery": "December 10"},
}

customers = {
    "CUST101": {"name": "Arun", "email": "arun@example.com"},
    "CUST102": {"name": "Priya", "email": "priya@example.com"},
    "CUST103": {"name": "Rahul", "email": "rahul@example.com"},
}


def get_order_status(order_id):
    return orders.get(order_id, {"error": "Order not found"})


def get_customer(customer_id):
    return customers.get(customer_id, {"error": "Customer not found"})


def calculate_discount(amount, percent):
    discount = amount * percent / 100
    final_amount = amount - discount

    return {
        "original_amount": amount,
        "discount_percent": percent,
        "discount_amount": round(discount, 2),
        "final_amount": round(final_amount, 2),
    }


tools = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="get_order_status",
                description=(
                    "Use this tool when the user asks about "
                    "an order's shipping or delivery status. "
                    "Returns the order status and expected delivery date."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "description": "The order ID"}
                    },
                    "required": ["order_id"],
                },
            ),
            types.FunctionDeclaration(
                name="get_customer",
                description=(
                    "Use this tool when the user asks for customer "
                    "details using a customer ID. "
                    "Returns the customer's name and email."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "customer_id": {
                            "type": "string",
                            "description": "The customer ID",
                        }
                    },
                    "required": ["customer_id"],
                },
            ),
            types.FunctionDeclaration(
                name="calculate_discount",
                description=(
                    "Use this tool when the user asks to calculate "
                    "a percentage discount on a monetary amount. "
                    "Returns discount amount and final price."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number", "description": "Original price"},
                        "percent": {
                            "type": "number",
                            "description": "Discount percentage",
                        },
                    },
                    "required": ["amount", "percent"],
                },
            ),
        ]
    )
]


available_functions = {
    "get_order_status": get_order_status,
    "get_customer": get_customer,
    "calculate_discount": calculate_discount,
}


def run_conversation(question, max_rounds=5):
    print("\nQUESTION:", question)

    messages = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]

    for round_number in range(max_rounds):
        response = client.models.generate_content(
            model=MODEL,
            contents=messages,
            config=types.GenerateContentConfig(tools=tools, temperature=0),
        )

        model_message = response.candidates[0].content

        # No tool call: model has returned its final answer
        function_calls = [
            part.function_call for part in model_message.parts if part.function_call
        ]

        if not function_calls:
            messages.append(model_message)
            print("\nFINAL ANSWER:")
            print(response.text)
            break

        # Save the model's tool-call message
        messages.append(model_message)

        tool_responses = []

        # Execute all requested tools
        for function_call in function_calls:
            function_name = function_call.name
            arguments = dict(function_call.args)

            print("\nTool requested:", function_name, json.dumps(arguments))

            function_to_call = available_functions.get(function_name)

            if function_to_call:
                result = function_to_call(**arguments)
            else:
                result = {"error": "Unknown function"}

            print("Tool result:", result)

            tool_responses.append(
                types.Part.from_function_response(name=function_name, response=result)
            )

        messages.append(types.Content(role="user", parts=tool_responses))

    else:
        print("\nMaximum tool rounds reached.")

    print("\nCOMPLETE MESSAGE LIST:")
    for message in messages:
        print(message)

    return messages


questions = [
    "What is the status of order ORD101?",
    "Find the details of customer CUST102.",
    "Calculate a 20% discount on an amount of 5000.",
    "What is the status of order ORD103?",
    "Hello! What can you help me with?",
]


for question in questions:
    run_conversation(question)
