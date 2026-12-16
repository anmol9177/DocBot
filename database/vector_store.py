import chromadb

client = chromadb.PersistentClient(
    path = "./database/chroma_db"
)

collection = client.get_or_create_collection(
    name = "DocBot_Base"
)

def store_embeddings(chunks,embeddings):
    ids = [f"chunk_{i}" for i in range (len(chunks))]
    
    documents = [chunk.page_content for chunk in chunks]
    
    metadatas = [chunk.metadata for chunk in chunks]
    
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )
    
    print("Embeddings tored successfully.")
    print("Total stored chunks:", collection.count())
    
def retrieve_documents(query_embedding, n_results=3):
    
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=n_results,
        include=["documents","metadatas","distances"]
        
    )
    
    return results