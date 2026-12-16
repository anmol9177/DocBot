
from ingestion.embeddings import generate_query_embedding
from database.vector_store import retrieve_documents
from retrieval.reranker import rerank_documents


query = "What is inheritance in Java?"


# Step 1: Generate query embedding
query_embedding = generate_query_embedding(query)


# Step 2: Retrieve 5 candidate chunks
results = retrieve_documents(
    query_embedding,
    n_results=5
)


# Step 3: Rerank the retrieved chunks
ranked_results = rerank_documents(
    query,
    results,
    top_n=3
)


# Step 4: Display final results
print("\n========== RERANKED DOCUMENTS ==========")

for i, result in enumerate(ranked_results):

    print(f"\nRank: {i + 1}")
    print("Document:", result["document"])
    print("Source:", result["metadata"])
    print("ChromaDB Distance:", result["distance"])
    print("Reranker Score:", result["rerank_score"])
