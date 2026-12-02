
from typing import TypedDict, Annotated, Any
from operator import add
from time import perf_counter

from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END


MAX_ATTEMPTS = 3


class CodeState(TypedDict):
    user_request: str
    generated_code: str
    review_feedback: str
    approved: bool
    attempts: int
    final_code: str

    # Accumulates metrics from every node execution.
    metrics: Annotated[list[dict], add]


class CodeReview(BaseModel):

    approved: bool = Field(
        description="Whether the generated code satisfies the requirements."
    )

    feedback: str = Field(
        description="Specific issues or explanation for approval."
    )


def initialize_models():

    model = ChatOllama(
        model="qwen3.5:4b",
        temperature=0,
        reasoning=False,
        keep_alive="30m",
        num_ctx=2048
    )

    reviewer_model = model.with_structured_output(
        CodeReview,
        method="json_schema"
    )

    return model, reviewer_model


def collect_metrics(node_name: str, response: Any, elapsed: float):

    metadata = response.response_metadata or {}
    usage = response.usage_metadata or {}

    # Prefer Ollama's native token counts.
    input_tokens = metadata.get("prompt_eval_count")
    output_tokens = metadata.get("eval_count")

    # Fallback to LangChain usage metadata.
    if input_tokens is None:
        input_tokens = usage.get("input_tokens", 0)

    if output_tokens is None:
        output_tokens = usage.get("output_tokens", 0)

    input_tokens = input_tokens or 0
    output_tokens = output_tokens or 0

    return {
        "node": node_name,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "execution_seconds": elapsed,

        # Ollama reports these durations in nanoseconds.
        "prompt_eval_seconds": (
            metadata.get("prompt_eval_duration", 0) / 1_000_000_000
        ),
        "generation_seconds": (
            metadata.get("eval_duration", 0) / 1_000_000_000
        ),
        "model_load_seconds": (
            metadata.get("load_duration", 0) / 1_000_000_000
        )
    }


# -----------------------------------------------
# CODE GENERATOR NODE
# -----------------------------------------------

def code_generator(state: CodeState):

    attempt = state["attempts"] + 1

    print(f"\n[CODE GENERATOR] Attempt {attempt}")

    user_request = state["user_request"]
    feedback = state.get("review_feedback", "")

    prompt = f"""
    You are an experienced Python developer.

    USER REQUIREMENT:
    {user_request}

    REVIEWER FEEDBACK FROM PREVIOUS ATTEMPT:
    {feedback if feedback else "No previous feedback. This is the first attempt."}

    INSTRUCTIONS:

    1. Write Python code that satisfies the original requirement. Only a function.
    2. If reviewer feedback exists, fix the identified issues.
    3. Preserve functionality that was already correct.
    4. Write clean, readable, maintainable Python code.
    5. Include appropriate type hints and a docstring where useful.
    6. Handle relevant edge cases.
    7. Return only Python source code.
    8. Do not include Markdown code fences.
    """

    start = perf_counter()

    response = model.invoke(prompt)

    elapsed = perf_counter() - start

    generated_code = response.content.strip()

    metrics = collect_metrics(
        "code_generator",
        response,
        elapsed
    )

    print("\n[CODE GENERATOR] Generated code:")
    print(generated_code)

    print(
        f"[METRICS] Input: {metrics['input_tokens']} | "
        f"Output: {metrics['output_tokens']} | "
        f"Time: {elapsed:.2f}s"
    )

    return {
        "generated_code": generated_code,
        "attempts": attempt,
        "metrics": [metrics]
    }


def code_reviewer(state: CodeState):

    print("\n[CODE REVIEWER] Reviewing generated code...")

    prompt = f"""
    You are a strict but fair Python code reviewer.

    ORIGINAL REQUIREMENT:
    {state["user_request"]}

    GENERATED CODE:
    {state["generated_code"]}

    Review correctness, syntax, edge cases and completeness.

    Approve correct code. Reject only actual issues.
    Return your evaluation using the required schema.
    """

    start = perf_counter()

    # Get the raw AIMessage instead of the parsed Pydantic object.
    raw_response = model.with_structured_output(
        CodeReview,
        method="json_schema",
        include_raw=True
    ).invoke(prompt)

    elapsed = perf_counter() - start

    # Extract parsed result and raw model response.
    review = raw_response["parsed"]
    message = raw_response["raw"]

    if review is None:
        raise ValueError(
            f"Reviewer parsing failed: {raw_response['parsing_error']}"
        )

    metrics = collect_metrics(
        "code_reviewer",
        message,
        elapsed
    )

    print(f"\n[CODE REVIEWER] Approved: {review.approved}")
    print(f"[CODE REVIEWER] Feedback: {review.feedback}")

    print(
        f"[METRICS] Input: {metrics['input_tokens']} | "
        f"Output: {metrics['output_tokens']} | "
        f"Time: {elapsed:.2f}s"
    )

    return {
        "approved": review.approved,
        "review_feedback": review.feedback,
        "metrics": [metrics]
    }


# -----------------------------------------------
# CONDITIONAL ROUTER
# -----------------------------------------------

def route_after_review(state: CodeState):

    if state["approved"]:

        print("\n[ROUTER] Code approved. Moving to finalizer.")

        return "finalizer"

    if state["attempts"] >= MAX_ATTEMPTS:

        print("\n[ROUTER] Maximum attempts reached.")

        return "finalizer"

    print("\n[ROUTER] Code rejected. Sending back to generator.")

    return "code_generator"


# -----------------------------------------------
# FINALIZER NODE
# -----------------------------------------------

def finalizer(state: CodeState):

    print("\n[FINALIZER] Preparing final code...")

    return {
        "final_code": state["generated_code"]
    }


# -----------------------------------------------
# GRAPH CONSTRUCTION
# -----------------------------------------------

def build_graph():

    builder = StateGraph(CodeState)

    builder.add_node("code_generator", code_generator)
    builder.add_node("code_reviewer", code_reviewer)
    builder.add_node("finalizer", finalizer)

    builder.add_edge(START, "code_generator")
    builder.add_edge("code_generator", "code_reviewer")

    builder.add_conditional_edges(
        "code_reviewer",
        route_after_review,
        {
            "code_generator": "code_generator",
            "finalizer": "finalizer"
        }
    )

    builder.add_edge("finalizer", END)

    return builder.compile()


# -----------------------------------------------
# GRAPH VISUALIZATION
# -----------------------------------------------

def show_graph(graph):

    print("\n========== GRAPH STRUCTURE ==========\n")

    try:

        mermaid = graph.get_graph().draw_mermaid()

        print(mermaid)

        graph.get_graph().draw_mermaid_png(
            output_file_path="code_review_graph.png"
        )

        print("\nGraph saved as code_review_graph.png")

    except Exception as error:

        print(f"Visualization error: {error}")


def show_metrics(metrics):

    print("\n========== NODE-LEVEL TOKEN USAGE ==========\n")

    total_input = 0
    total_output = 0
    total_execution = 0

    for metric in metrics:

        print(f"NODE: {metric['node']}")

        print(f"Input Tokens:       {metric['input_tokens']}")
        print(f"Output Tokens:      {metric['output_tokens']}")
        print(f"Total Tokens:       {metric['total_tokens']}")
        print(f"Execution Time:     {metric['execution_seconds']:.2f}s")

        print(
            f"Prompt Evaluation:  {metric['prompt_eval_seconds']:.2f}s"
        )

        print(
            f"Generation Time:    {metric['generation_seconds']:.2f}s"
        )

        print(
            f"Model Load Time:    {metric['model_load_seconds']:.2f}s"
        )

        print("-" * 45)

        total_input += metric["input_tokens"]
        total_output += metric["output_tokens"]
        total_execution += metric["execution_seconds"]

    print("\n========== WORKFLOW SUMMARY ==========")

    print(f"Total LLM Calls:    {len(metrics)}")
    print(f"Total Input Tokens: {total_input}")
    print(f"Total Output Tokens:{total_output}")
    print(f"Total Tokens:       {total_input + total_output}")
    print(f"Total Node Time:    {total_execution:.2f}s")

def run_workflow(graph, user_request):

    initial_state = {
        "user_request": user_request,
        "generated_code": "",
        "review_feedback": "",
        "approved": False,
        "attempts": 0,
        "final_code": "",
        "metrics": []
    }

    result = graph.invoke(
        initial_state,
        config={
            "recursion_limit": 12
        }
    )

    print("\n========== WORKFLOW RESULT ==========")

    print(f"\nApproved: {result['approved']}")
    print(f"Attempts: {result['attempts']}")

    print("\n========== FINAL PYTHON CODE ==========\n")

    print(result["final_code"])

    if not result["approved"]:

        print("\n[WARNING] Code was not approved.")

        print(
            "\nLast review feedback:",
            result["review_feedback"]
        )

    show_metrics(result["metrics"])

    return result


if __name__ == "__main__":

    model, reviewer_model = initialize_models()

    graph = build_graph()

    show_graph(graph)

    while True:

        user_request = input(
            "\nDescribe the Python code you need (or /exit): "
        ).strip()

        if user_request.lower() == "/exit":
            break

        if not user_request:
            continue

        try:

            run_workflow(graph, user_request)

        except Exception as error:

            print(
                f"\n[ERROR] {type(error).__name__}: {error}"
            )
