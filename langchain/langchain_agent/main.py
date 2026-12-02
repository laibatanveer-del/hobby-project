
from datetime import datetime

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ToolErrorMiddleware,
    ToolRetryMiddleware,
    ModelRetryMiddleware,
)
from langchain.tools import tool
from langchain_ollama import ChatOllama


# --------------------------------------------------
# 1. TOOLS
# --------------------------------------------------

@tool
def calculator(a: float, b: float, operation: str) -> str:
    """
    Perform a mathematical operation on two numbers.

    Args:
        a: First number.
        b: Second number.
        operation: add, subtract, multiply, divide, or percent.
    """

    operations = {
        "add": lambda: a + b,
        "subtract": lambda: a - b,
        "multiply": lambda: a * b,
        "divide": lambda: a / b,
        "percent": lambda: a * b / 100,
    }

    operation = operation.lower().strip()

    if operation not in operations:
        raise ValueError(f"Unsupported operation: {operation}")

    if operation == "divide" and b == 0:
        raise ZeroDivisionError("Cannot divide by zero.")

    result = operations[operation]()

    return f"Result: {result}"


@tool
def get_current_time() -> str:
    """Get the current date and time from the local machine."""

    return datetime.now().astimezone().strftime(
        "%Y-%m-%d %H:%M:%S %Z"
    )


# --------------------------------------------------
# 2. ERROR HANDLER
# --------------------------------------------------

def handle_tool_error(exc: Exception, request) -> str:
    """
    Convert tool exceptions into safe error messages
    that the agent can understand and respond to.
    """

    tool_name = request.tool_call["name"]

    print(
        f"\n[ERROR] Tool '{tool_name}' failed: {type(exc).__name__}",
        flush=True
    )

    return (
        f"Tool '{tool_name}' failed with "
        f"{type(exc).__name__}. "
        "Review the input and try a different approach."
    )


# --------------------------------------------------
# 3. INITIALIZE MODEL
# --------------------------------------------------

model = ChatOllama(
    model="qwen3:4b",
    temperature=0,
    reasoning=False,
    keep_alive="30m",
    num_ctx=2048
)


# --------------------------------------------------
# 4. CREATE AGENT WITH ERROR HANDLING
# --------------------------------------------------

agent = create_agent(
    model=model,
    tools=[
        calculator,
        get_current_time
    ],

    system_prompt="""
        You are a helpful AI assistant.

        You have access to two tools:

        1. calculator:
        Use this for ALL arithmetic calculations.

        Mandatory rules:
        - Always call calculator for arithmetic questions.
        - Never calculate arithmetic mentally.
        - This includes division by zero.
        - If the calculator raises an error, explain the error
            using the tool's returned error message.

        2. get_current_time:
        Use this when asked for the current date or time.

        Tool selection:
        - Use tools whenever their functionality is relevant.
        - Do not invent tool results.
        - Do not answer arithmetic questions without calling calculator.
        - General conceptual questions do not require tools.
    """,

    middleware=[

        # Handles exceptions after retries are exhausted.
        ToolErrorMiddleware(
            on_error=handle_tool_error
        ),

        # Retries failed tool executions.
        ToolRetryMiddleware(
            max_retries=2,
            initial_delay=1.0,
            backoff_factor=2.0,
            jitter=True,
            on_failure="error"
        ),

        # Retries failed model calls.
        ModelRetryMiddleware(
            max_retries=2,
            initial_delay=1.0,
            backoff_factor=2.0,
            jitter=True,
            on_failure="continue"
        ),
    ]
)


# --------------------------------------------------
# 5. USER QUERY
# --------------------------------------------------

# query = "What is 1250 multiplied by 48?"
# query = "What time is it right now?"
# query = "Explain the difference between ETL and ELT."
# query = "What is 25 percent of 800?"
query = "What is 100 divided by zero?"


# --------------------------------------------------
# 6. RUN AGENT WITH STREAMING UPDATES
# --------------------------------------------------

print("\nStarting agent...\n", flush=True)

final_answer = None

try:

    for update in agent.stream(
        {
            "messages": [
                {
                    "role": "user",
                    "content": query
                }
            ]
        },
        stream_mode="updates",
        config={
            "recursion_limit": 8
        }
    ):

        for node, state in update.items():

            print(f"\n[AGENT NODE] {node}", flush=True)

            messages = state.get("messages", [])

            if not messages:
                continue

            message = messages[-1]

            if message.type == "ai":

                if message.tool_calls:

                    print(
                        "[AGENT] Requested tools:",
                        message.tool_calls,
                        flush=True
                    )

                else:

                    final_answer = message.content

                    print(
                        "[AGENT] Final response generated.",
                        flush=True
                    )

            elif message.type == "tool":

                print(
                    f"[TOOL] {message.name}: {message.content}",
                    flush=True
                )

except Exception as exc:

    print(
        f"\n[AGENT ERROR] {type(exc).__name__}: {exc}",
        flush=True
    )


# --------------------------------------------------
# 7. FINAL ANSWER
# --------------------------------------------------

print("\nFINAL ANSWER:")

if final_answer:
    print(final_answer)
else:
    print("Agent could not generate a final response.")
