#!/usr/bin/env python3
"""Build LightRAG index for locomo conv-26."""

import os
import sys
import json
import asyncio
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "mem" / "LightRAG"))

import nest_asyncio
nest_asyncio.apply()

for k in list(os.environ.keys()):
    if 'proxy' in k.lower():
        del os.environ[k]

RAG_BASE = str(PROJECT_ROOT / "memory" / "rag_storage")
CONV_FILE = str(PROJECT_ROOT / "benchmark" / "locomo" / "data" / "con" / "conv-26.json")
WORKING_DIR = os.path.join(RAG_BASE, "conv26")

os.makedirs(WORKING_DIR, exist_ok=True)

def extract_contexts():
    with open(CONV_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    contexts = []
    n = 1
    while f"session_{n}" in data:
        session = data[f"session_{n}"]
        date_time = data.get(f"session_{n}_date_time", "")
        for d in session:
            dia_id = d.get("dia_id", "")
            speaker = d.get("speaker", "Unknown")
            text = d.get("text", d.get("clean_text", ""))
            if text:
                ctx = f"{speaker} said, {text}"
                contexts.append({"content": ctx, "dia_id": dia_id, "date_time": date_time})
        n += 1
    print(f"Extracted {len(contexts)} dialog turns from {n-1} sessions")
    return contexts

async def build_lightrag(contexts):
    from lightrag import LightRAG
    from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed
    if os.environ.get("OPENAI_BASE_URL") and not os.environ.get("OPENAI_API_BASE"):
        os.environ["OPENAI_API_BASE"] = os.environ["OPENAI_BASE_URL"]
    rag = LightRAG(
        working_dir=WORKING_DIR,
        embedding_func=openai_embed,
        llm_model_func=gpt_4o_mini_complete,
        chunk_token_size=1200,
        chunk_overlap_token_size=100,
    )
    await rag.initialize_storages()
    texts = [c["content"] for c in contexts]
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        retries = 3
        while retries > 0:
            try:
                await rag.ainsert(batch)
                break
            except Exception as e:
                retries -= 1
                print(f"  Batch {i//batch_size}: retry, error: {e}")
                time.sleep(5)
        print(f"  Batch {i//batch_size}: {'OK' if retries>0 else 'FAILED'} ({len(batch)} chunks)")
    await rag.finalize_storages()
    print(f"LightRAG built at: {WORKING_DIR}")

def main():
    print("Step 1: Extracting contexts from conv-26...")
    contexts = extract_contexts()
    print("Step 2: Building LightRAG index...")
    asyncio.run(build_lightrag(contexts))
    print("Done!")

if __name__ == "__main__":
    main()
