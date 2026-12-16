
def build_messages(query, ranked_results):

    # System instructions
    system_prompt = """
    You are DocBot, an AI assistant that answers
    questions using technical documentation.

    Follow these rules:
    1. Answer using only the provided context.
    2. Do not invent or assume information.
    3. If the answer is unavailable in the context,
       clearly state that you don't know.
    4. Explain concepts clearly and concisely.
    5. Cite the source document used.
    """

    # Build retrieved context
    context = ""

    for i, result in enumerate(ranked_results):

        context += f"""
        Context {i+1}:
        Source: {result['metadata']['source']}
        Content: {result['document']}
        """

    # Construct user message
    user_prompt = f"""
    REFERENCE CONTEXT:
    {context}

    USER QUESTION:
    {query}

    ANSWER:
    """

    return system_prompt, user_prompt
