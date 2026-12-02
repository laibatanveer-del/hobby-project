
from uuid import uuid4

from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

thread_id = str(uuid4())
config = {
    "configurable": {
        "thread_id": thread_id
    }
}

model = ChatOllama(
    model="qwen3:4b",
    temperature=0,
    reasoning=False,
    keep_alive="30m",
    num_ctx=4096
)
checkpointer = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[],

    system_prompt="""
    You are a helpful conversational AI assistant.

    Instructions:
    - Maintain context from previous messages.
    - Use conversation history to understand follow-up questions.
    - Answer clearly and naturally.
    - Ask clarifying questions when necessary.
    - Do not invent information about the user.
    """,

    checkpointer=checkpointer
)

def chat(user_input: str):

    try:

        response = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": user_input
                    }
                ]
            },
            config=config
        )

        final_message = response["messages"][-1]

        print(f"\nASSISTANT: {final_message.content}")

    except Exception as exc:

        print(
            f"\n[ERROR] {type(exc).__name__}: {exc}"
        )


def show_history():

    state = agent.get_state(config)

    messages = state.values.get("messages", [])

    print("\n========== CONVERSATION HISTORY ==========")

    for message in messages:

        if message.type == "human":
            role = "USER"

        elif message.type == "ai":
            role = "ASSISTANT"

        else:
            role = message.type.upper()

        print(f"\n{role}: {message.content}")

    print("\n===========================================")

print("\n===================================")
print("     CONVERSATION AGENT")
print("===================================")

print(f"Thread ID: {thread_id}")

print("\nCommands:")
print("/history  - View conversation history")
print("/new      - Start a new conversation")
print("/exit     - Exit application")

while True:

    user_input = input("\nYOU: ").strip()

    if not user_input:
        continue

    if user_input.lower() == "/exit":
        print("\nConversation ended.")
        break

    elif user_input.lower() == "/history":
        show_history()
        continue

    elif user_input.lower() == "/new":

        thread_id = str(uuid4())

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        print(f"\nStarted new conversation: {thread_id}")
        continue

    chat(user_input)
