
from ingestion.embeddings import generate_query_embedding
from database.vector_store import retrieve_documents
from retrieval.reranker import rerank_documents
from generation.prompt_builder import build_prompt

# User question
query = "What is inheritance in Java?"

# Step 1: Generate query embedding
query_embedding = generate_query_embedding(query)

# Step 2: Retrieve candidate documents
results = retrieve_documents(
    query_embedding,
    n_results=5
)

# Step 3: Rerank documents
ranked_results = rerank_documents(
    query,
    results,
    top_n=3
)

# Step 4: Construct prompt
prompt = build_prompt(
    query,
    ranked_results
)

# Step 5: Display final prompt
print("\n========== FINAL PROMPT ==========\n")
print(prompt)