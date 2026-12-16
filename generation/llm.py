import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url= "https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY")
)

Model = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

def generate_answer(system_prompt,user_prompt):
    response = client.chat.completions.create(
        model=Model,
        
        messages = [
            {
                "role":"system",
                "content": system_prompt
            },
            
            {
                "role":"user",
                "content":user_prompt
            }
        ],
        
        temperature = 0.2,
        max_tokens=500
    )
    
    answer = response.choices[0].message.content
    return answer