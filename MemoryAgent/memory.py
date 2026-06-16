from dotenv import load_dotenv
from mem0 import Memory
import os
import json

# Gemini SDK
from google import genai
from google.genai import types

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# ✅ Mem0 Config (FIXED)
config = {
    "version": "v1.1",

    # ✅ Local embedding via sentence-transformers
    "embedder": {
        "provider": "huggingface",
        "config": {
            "model": "multi-qa-MiniLM-L6-cos-v1"
        }
    },

    # ✅ Dummy LLM (required but not used)
    "llm": {
        "provider": "ollama",
        "config": {
            "model": "gemma2:2b", 
            "temperature": 0.1,
            "max_tokens": 2000,
        }
    },

    # ✅ Neo4j (same)
    "graph_store": {
        "provider": "neo4j",
        "config": {
            "url": NEO4J_URI,
            "username": NEO4J_USERNAME,
            "password": NEO4J_PASSWORD
        }
    },

    # ✅ Qdrant (same)
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": "localhost",
            "port": 6333,
            "collection_name": "memories",
            "embedding_model_dims": 384
        }
    }
}

# ✅ Initialize Memory
mem_client = Memory.from_config(config)

# ✅ Gemini client
client = genai.Client(api_key=GOOGLE_API_KEY)

# 🔁 Chat Loop
while True:
    user_query = input("> ")

    # 🔍 Search memory
    search_memory = mem_client.search(
        query=user_query,
        filters={"user_id": "memories"}
    )

    memories = [
        f"ID: {mem.get('id')}\nMemory: {mem.get('memory')}"
        for mem in search_memory.get("results", [])
    ]

    print("Found Memories:", memories)

    # 🧠 System prompt
    SYSTEM_PROMPT = f"""
Here is the context about the user:
{json.dumps(memories, indent=2)}
"""

    # 🤖 Gemini response
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT
        ),
        contents=user_query
    )

    ai_response = response.text

    print("AI:", ai_response)

    # 💾 Save memory
    mem_client.add(
        user_id="memories",
        messages=[
            {"role": "user", "content": user_query},
            {"role": "assistant", "content": ai_response}
        ]
    )

    print("Memory has been saved...\n")