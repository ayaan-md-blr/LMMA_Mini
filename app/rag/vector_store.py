"""
Vector Store Module
Handles ChromaDB initialization, document loading, chunking, and storage.
"""

import json
import os
import chromadb


class VectorStore:
    def __init__(self, persist_dir: str = "chroma_data"):
        self.persist_dir = persist_dir

        # NEW Chroma client (fixed)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = None

    def initialize_collection(self, collection_name: str = "game_reviews"):
        try:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"✓ Collection ready: {collection_name}")
        except Exception as e:
            print("Error creating collection:", e)
            raise e

    def chunk_text(self, text: str, chunk_size: int = 300, overlap: int = 50):
        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]

            if chunk.strip():
                chunks.append(chunk)

            start = end - overlap

        return chunks

    def load_reviews_from_json(self, json_path: str):
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"File not found: {json_path}")

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        reviews = data.get("reviews", [])

        documents = []
        metadatas = []
        ids = []

        for review_idx, review in enumerate(reviews):
            game = review.get("game", "Unknown")
            review_text = review.get("review", "")

            chunks = self.chunk_text(review_text)

            for chunk_idx, chunk in enumerate(chunks):
                doc_id = f"{review_idx}_{chunk_idx}"

                documents.append(chunk)
                metadatas.append({
                    "game": game,
                    "chunk": chunk_idx
                })
                ids.append(doc_id)

        if documents:
            existing_count = self.collection.count()

            if existing_count == 0:
                self.collection.add(
                    ids=ids,
                    documents=documents,
                    metadatas=metadatas
                )
                print(f"✓ Added {len(documents)} chunks")

    def search(self, query: str, top_k: int = 3):
        if self.collection is None:
            raise RuntimeError("Collection not initialized")

        results = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )

        output = []

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for i in range(len(docs)):
            output.append({
                "document": docs[i],
                "game": metas[i].get("game", "Unknown"),
                "similarity": round(1 - dists[i], 3)
            })

        return output

    def get_collection_stats(self):
        if self.collection is None:
            return {"error": "No collection"}

        return {
            "name": self.collection.name,
            "count": self.collection.count()
        }