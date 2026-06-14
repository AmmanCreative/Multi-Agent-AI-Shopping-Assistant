from __future__ import annotations

import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from pymongo import MongoClient

from daraz import DEFAULT_COLLECTION_NAME, DEFAULT_DB_NAME, DEFAULT_MONGO_URI


VECTOR_DB_PATH = "vector_db/products_faiss"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

load_dotenv()


def build_product_text(product: dict) -> str:
    parts = [
        f"Title: {product.get('title', '')}",
        f"Price: {product.get('price', '')}",
        f"Category: {product.get('category', '')}",
        f"Subcategory: {product.get('subcategory', '')}",
        f"Source: {product.get('source', '')}",
        f"Link: {product.get('link', '')}",
    ]
    return "\n".join(part for part in parts if part.strip())


def load_products_from_mongodb(
    mongo_uri: str = DEFAULT_MONGO_URI,
    db_name: str = DEFAULT_DB_NAME,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> list[Document]:
    with MongoClient(mongo_uri, serverSelectionTimeoutMS=5000) as client:
        collection = client[db_name][collection_name]
        products = list(collection.find({}, {"_id": 1, "title": 1, "price": 1, "category": 1, "subcategory": 1, "source": 1, "link": 1, "image": 1}))

    documents = []
    for product in products:
        link = product.get("link")
        title = product.get("title")
        if not link or not title:
            continue

        documents.append(
            Document(
                page_content=build_product_text(product),
                metadata={
                    "mongo_id": str(product["_id"]),
                    "title": title,
                    "price": product.get("price"),
                    "category": product.get("category"),
                    "subcategory": product.get("subcategory"),
                    "source": product.get("source"),
                    "link": link,
                    "image": product.get("image"),
                },
            )
        )

    return documents


def get_embeddings() -> HuggingFaceEndpointEmbeddings:
    return HuggingFaceEndpointEmbeddings(model=EMBEDDING_MODEL_NAME)


def parse_price(price: object) -> float | None:
    if price is None:
        return None

    match = re.search(r"[\d,]+(?:\.\d+)?", str(price))
    if not match:
        return None

    return float(match.group(0).replace(",", ""))


def embed_products_to_faiss(
    vector_db_path: str = VECTOR_DB_PATH,
    mongo_uri: str = DEFAULT_MONGO_URI,
    db_name: str = DEFAULT_DB_NAME,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> int:
    documents = load_products_from_mongodb(
        mongo_uri=mongo_uri,
        db_name=db_name,
        collection_name=collection_name,
    )
    if not documents:
        return 0

    vectorstore = FAISS.from_documents(documents, get_embeddings())
    output_path = Path(vector_db_path)
    output_path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(output_path))
    return len(documents)


def search_products(
    query: str,
    top_k: int = 3,
    vector_db_path: str = VECTOR_DB_PATH,
    rank_low_price: bool = False,
    candidate_k: int | None = None,
    metadata_filter: dict | None = None,
    min_price: float | None = None,
    max_price: float | None = None,
    target_price: float | None = None,
) -> list[dict]:
    index_path = Path(vector_db_path)
    if not (index_path / "index.faiss").exists() or not (index_path / "index.pkl").exists():
        raise FileNotFoundError(
            f"Vector DB not found at {vector_db_path}. Run the embedding agent first."
        )

    vectorstore = FAISS.load_local(
        str(index_path),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )
    search_k = candidate_k or top_k
    results = vectorstore.similarity_search_with_score(query, k=search_k)

    products = []
    for document, score in results:
        metadata = document.metadata
        if metadata_filter and not metadata_matches(metadata, metadata_filter):
            continue

        price_value = parse_price(metadata.get("price"))
        if min_price is not None and (price_value is None or price_value < min_price):
            continue
        if max_price is not None and (price_value is None or price_value > max_price):
            continue

        products.append(
            {
                "title": metadata.get("title"),
                "price": metadata.get("price"),
                "price_value": price_value,
                "category": metadata.get("category"),
                "subcategory": metadata.get("subcategory"),
                "source": metadata.get("source"),
                "link": metadata.get("link"),
                "image": metadata.get("image"),
                "score": float(score),
                "details": document.page_content,
            }
        )

    if target_price is not None:
        products.sort(
            key=lambda product: (
                product["price_value"] is None,
                abs(product["price_value"] - target_price)
                if product["price_value"] is not None
                else float("inf"),
                product["score"],
            )
        )
    elif rank_low_price:
        products.sort(
            key=lambda product: (
                product["price_value"] is None,
                product["price_value"] if product["price_value"] is not None else float("inf"),
                product["score"],
            )
        )

    return products[:top_k]


def metadata_matches(metadata: dict, metadata_filter: dict) -> bool:
    for key, expected in metadata_filter.items():
        actual = metadata.get(key)
        if isinstance(expected, dict) and "$in" in expected:
            if actual not in expected["$in"]:
                return False
        elif actual != expected:
            return False
    return True
