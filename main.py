
# ==========================================
# DocBot - MAIN PIPELINE
# ==========================================

# 1. Import modules
from ingestion.loaders import load_documents
from ingestion.chunking import split_documents
from ingestion.embeddings import generate_embeddings
from database.vector_store import store_embeddings


# 2. Document Loading
documents = load_documents()

print("\n========== DOCUMENT LOADING ==========")
print("Total documents:", len(documents))


# 3. Text Chunking
chunks = split_documents(documents)

print("\n========== TEXT CHUNKING ==========")
print("Total chunks:", len(chunks))


# 4. Embedding Generation
embeddings = generate_embeddings(chunks)

print("\n========== EMBEDDING GENERATION ==========")
print("Embedding shape:", embeddings.shape)
print("Total embeddings:", len(embeddings))
print("Vector dimensions:", len(embeddings[0]))


# 5. Store in ChromaDB
print("\n========== CHROMADB STORAGE ==========")

store_embeddings(chunks, embeddings)


# 6. Pipeline Completion
print("\n======================================")
print("RAG INGESTION PIPELINE COMPLETED!")
print("======================================")
