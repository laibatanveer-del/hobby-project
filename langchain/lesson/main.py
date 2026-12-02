# ---------------------------------------------------------- invoke, batch, stream
# from langchain_ollama import ChatOllama
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser


# # 1. Initialize model
# model = ChatOllama(
#     model="qwen3:4b",
#     temperature=0.3
# )

# # 2. Create prompt template
# prompt = ChatPromptTemplate.from_messages([
#     ("system", "You are an AI tutor. Explain concepts at a {level} level."),
#     ("human", "{question}")
# ])

# # 3. Initialize output parser
# parser = StrOutputParser()

# # 4. Compose the chain
# chain = prompt | model | parser

# # 5. Execute
# response = chain.invoke({
#     "level": "beginner",
#     "question": "Explain how vector databases work."
# })

# response = chain.batch([
#     {"level": "beginner", "question": "What is RAG?"},
#     {"level": "intermediate", "question": "What is LCEL?"},
#     {"level": "advanced", "question": "What is attention?"}
# ])

# print(response)

# for chunk in chain.stream({
#     "level": "beginner",
#     "question": "Explain vector databases."
# }):
#     print(chunk, end="", flush=True)

# ---------------------------------------------------------- RunnablePassthrough, RunnableLambda

# from langchain_core.runnables import (
#     RunnableLambda,
#     RunnablePassthrough
# )

# def clean_question(data):
#     return data["question"].strip().lower()

# def count_words(data):
#     return len(data["clean_question"].split())


# chain = (RunnablePassthrough.assign(
#     clean_question = RunnableLambda(clean_question)
# )
# |
# RunnablePassthrough.assign(
#     word_count = RunnableLambda(count_words)
# ))

# result = chain.invoke({
#     "question": "  iS my NaMe laIbA?  "
# })

# print(result)

# ---------------------------------------------------------- RunnableParallel

# from langchain_core.runnables import (
#     RunnableLambda,
#     RunnableParallel,
#     RunnablePassthrough
# )

# def make_uppercase(text):
#     return text.upper()

# def count_words(text):
#     return len(text.split())

# def reverse_text(text):
#     return text[::-1]


# # parallel_chain = RunnableParallel(
# #     uppercase=RunnableLambda(make_uppercase),
# #     word_count=RunnableLambda(count_words),
# #     reversed=RunnableLambda(reverse_text)
# # )

# parallel_chain = RunnableParallel({
#     "original": RunnablePassthrough(), #to test the original text is also passed through
#     "uppercase": make_uppercase,
#     "word_count": count_words,
# }) # we can also pass dict of functions directly to RunnableParallel
# result = parallel_chain.invoke("Learning LangChain is interesting")

# print(result)

# ---------------------------------------------------------- RunnableBranch, basically a simple if-else statement
# from langchain_core.runnables import RunnableBranch, RunnableLambda

# def direct_response(data):
#     return f"Direct response: {data['question']}"

# def knowledge_response(data):
#     return f"Send to RAG: {data['question']}"

# router = RunnableBranch(
#     (
#         lambda x: x["query_type"] == "general",
#         RunnableLambda(direct_response)
#     ),
#     (
#         lambda x: x["query_type"] == "knowledge",
#         RunnableLambda(knowledge_response)
#     ),
#     RunnableLambda(lambda x: "Unsupported query type")
# )

# result = router.invoke({
#     "query_type": "any",
#     # "query_type": "general",
#     # "query_type": "knowledge",
#     "question": "Explain vector embeddings"
# })

# print(result)

# ---------------------------------------------------------- RunnableFallback, basically a try-except statement
# from langchain_core.runnables import RunnableLambda

# def primary_response(question):
#     raise RuntimeError("Primary model unavailable")

# def fallback_response(question):
#     return "The AI service is temporarily unavailable. Please try again."

# primary = RunnableLambda(primary_response)

# chain = primary.with_fallbacks([
#     RunnableLambda(fallback_response)
# ])

# result = chain.invoke("What is RAG?")

# print(result)

# ---------------------------------------------------------- retry with fallbacks
# from langchain_core.output_parsers import StrOutputParser
# from langchain_ollama import ChatOllama

# primary_model = ChatOllama(
#     model="llama3.2:3b"
# )

# fallback_model = ChatOllama(
#     model="qwen3:4b"
# )

# parser = StrOutputParser()

# resilient_chain = (
#     primary_model
#     .with_retry(
#         retry_if_exception_type=(TimeoutError, ConnectionError),
#         stop_after_attempt=2
#     )
#     .with_fallbacks([fallback_model])
#     | parser
# )

# result = resilient_chain.invoke("Hello")
# print(result)
# ---------------------------------------------------------- document loaders text
# from langchain_community.document_loaders import PyPDFLoader

# loader = PyPDFLoader("documents/2024-ESH-MASTERplan-Blood-Pressure_publication_2025-1-1.pdf")

# documents = loader.load()

# print(f"Total pages: {len(documents)}")

# print(documents[0].page_content)
# print(documents[0].metadata)
# -------------inspecting makeup pdf
from langchain_community.document_loaders import PyPDFLoader

PDF_PATH = "documents/Makeup PDF.pdf"

loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

print("Total pages:", len(documents))

for doc in documents[:5]:
    print("\n" + "=" * 60)
    print("Metadata:", doc.metadata)
    print("Content length:", len(doc.page_content))
    print("Content preview:")
    print(doc.page_content[:1000])
