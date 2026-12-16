
from ingestion.embeddings import generate_query_embedding
from database.vector_store import retrieve_documents
from retrieval.reranker import rerank_documents
from generation.prompt_builder import build_messages
from generation.llm import generate_answer


# User question
query = "Explain the difference between Python and Java."


# 1. Generate query embedding
query_embedding = generate_query_embedding(query)


# 2. Retrieve candidate documents
results = retrieve_documents(
    query_embedding,
    n_results=5
)


# 3. Rerank retrieved documents
ranked_results = rerank_documents(
    query,
    results,
    top_n=3
)


# 4. Construct messages
system_prompt, user_prompt = build_messages(
    query,
    ranked_results
)


# 5. Generate final answer
answer = generate_answer(
    system_prompt,
    user_prompt
)


# 6. Display answer
print("\n========== DOCBOT ANSWER ==========\n")
print(answer)
