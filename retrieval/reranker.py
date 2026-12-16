from sentence_transformers import CrossEncoder

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

def rerank_documents(query, results, top_n=3):
    
    documents = results["documents"][0]
    
    metadatas = results["metadatas"][0]
    
    distances = results["distances"][0]
    
    pairs = [
        [query,document]
        
        for document in documents
    ]
    
    scores = reranker.predict(pairs)
    
    ranked_results = []
    
    for i in range(len(documents)):
        ranked_results.append({
            "document": documents[i],
            "metadata": metadatas[i],
            "distance": distances[i],
            "rerank_score": float(scores[i])
        })
        
    ranked_results.sort(
        key=lambda x: x["rerank_score"],
        reverse = True
    )
    
    return ranked_results[:top_n]
    
    