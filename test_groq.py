
import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv(Path(__file__).resolve().parent / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Groq API key not found in .env")

print("Initializing Groq client...", flush=True)

client = Groq(
    api_key=api_key,
    timeout=30.0
)

print("Sending request to Groq...", flush=True)

try:
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful AI assistant."
            },
            {
                "role": "user",
                "content": "Explain Retrieval Augmented Generation in three simple sentences."
            }
        ],
        max_completion_tokens=300
    )

    print("\nGroq response received!\n")
    print(response.choices[0].message.content)

except Exception as e:
    print("\nGroq request failed:", str(e))
