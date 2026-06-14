from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from pymongo import MongoClient

from daraz import DEFAULT_COLLECTION_NAME, DEFAULT_DB_NAME, DEFAULT_MONGO_URI
from tools import embed_stored_products, recommend_top_products, scrape_daraz_category
from vector_store import VECTOR_DB_PATH


load_dotenv()

CATEGORY_FILTERS = {
    "laptops": {"source": "daraz", "subcategory": "laptops"},
    "mobiles": {"source": "daraz", "subcategory": "mobiles"},
    "tablets": {"source": "daraz", "subcategory": "tablets"},
    "ac": {"source": "daraz", "subcategory": "ac"},
    "refrigerators": {"source": "daraz", "subcategory": "refrigerators"},
    "washing_machines": {"source": "daraz", "subcategory": "washing_machines"},
    "microwave_ovens": {"source": "daraz", "subcategory": "microwave_ovens"},
    "appliances": {"source": "daraz", "category": "appliances"},
    "headphones": {"source": "daraz", "subcategory": "headphones"},
    "smart_watches": {"source": "daraz", "subcategory": "smart_watches"},
    "accessories": {"source": "daraz", "subcategory": {"$in": ["headphones", "smart_watches"]}},
}


def build_agent_llm() -> ChatHuggingFace:
    model = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        task="text_generation",
        temperature=0.0,
        max_new_tokens=120,
    )
    return ChatHuggingFace(llm=model)


@dataclass
class AgentMessage:
    sender: str
    receiver: str
    content: str


@dataclass
class AgentContext:
    user_query: str
    category: str
    subcategory: str | None = None
    freshness_hours: int = 24
    top_k: int = 10
    mongo_uri: str = DEFAULT_MONGO_URI
    db_name: str = DEFAULT_DB_NAME
    collection_name: str = DEFAULT_COLLECTION_NAME
    data_exists: bool | None = None
    data_fresh: bool | None = None
    vector_db_exists: bool | None = None
    scraped_this_request: bool = False
    final_response: str = ""
    messages: list[AgentMessage] = field(default_factory=list)

    def add_message(self, sender: str, receiver: str, content: str) -> None:
        self.messages.append(AgentMessage(sender=sender, receiver=receiver, content=content))


@dataclass
class CollaborativeLLMAgent:
    llm: ChatHuggingFace | None = None

    def think(self, prompt: str, fallback: str) -> str:
        try:
            model = self.llm or build_agent_llm()
            response = model.invoke(prompt)
            content = getattr(response, "content", str(response)).strip()
            return content or fallback
        except Exception:
            return fallback


@dataclass
class DataCheckAgent:
    name = "data_check_agent"
    llm: ChatHuggingFace | None = None

    def run(self, context: AgentContext) -> AgentContext:
        context.data_exists = self.data_exists(context)
        context.data_fresh = self.data_is_fresh(context) if context.data_exists else False
        context.vector_db_exists = self.vector_db_exists()

        freshness_reply = "new data is available" if context.data_fresh else "data is missing or old"
        vector_reply = "FAISS index exists" if context.vector_db_exists else "FAISS index is missing"
        fallback = (
            f"For category '{context.category}', {freshness_reply}. "
            f"MongoDB data exists: {context.data_exists}. {vector_reply}."
        )
        message = CollaborativeLLMAgent(self.llm).think(
            (
                "You are the Data Check Agent in a multi-agent shopping assistant. "
                "Write one short message to the LLM orchestrator using these facts: "
                f"category={context.category}, data_exists={context.data_exists}, "
                f"data_fresh={context.data_fresh}, vector_db_exists={context.vector_db_exists}."
            ),
            fallback,
        )
        context.add_message(
            self.name,
            "llm_orchestrator",
            message,
        )
        return context

    def data_exists(self, context: AgentContext) -> bool:
        with MongoClient(context.mongo_uri, serverSelectionTimeoutMS=5000) as client:
            collection = client[context.db_name][context.collection_name]
            return collection.count_documents(self.category_filter(context), limit=1) > 0

    def data_is_fresh(self, context: AgentContext) -> bool:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=context.freshness_hours)
        with MongoClient(context.mongo_uri, serverSelectionTimeoutMS=5000) as client:
            collection = client[context.db_name][context.collection_name]
            latest = collection.find_one(
                self.category_filter(context),
                {"last_scraped": 1},
                sort=[("last_scraped", -1)],
            )

        if not latest or not latest.get("last_scraped"):
            return False

        scraped_at = self.parse_scraped_at(latest["last_scraped"])
        return scraped_at >= cutoff

    def parse_scraped_at(self, value: Any) -> datetime:
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)

        scraped_at = datetime.strptime(str(value), "%Y-%m-%d %H:%M:%S")
        return scraped_at.replace(tzinfo=timezone.utc)

    def category_filter(self, context: AgentContext) -> dict[str, Any]:
        lookup_key = context.subcategory or context.category
        return CATEGORY_FILTERS[lookup_key]

    def vector_db_exists(self) -> bool:
        vector_path = Path(VECTOR_DB_PATH)
        return (vector_path / "index.faiss").exists() and (vector_path / "index.pkl").exists()


@dataclass
class ScraperAgent:
    name = "scraper_agent"
    llm: ChatHuggingFace | None = None

    def run(self, context: AgentContext) -> AgentContext:
        fallback = f"I am scraping only the '{context.category}' category because data is missing or old."
        message = CollaborativeLLMAgent(self.llm).think(
            (
                "You are the Scraper Agent in a multi-agent shopping assistant. "
                "Write one short message to the Embedding Agent. Explain that you "
                f"will scrape only category '{context.category}' because the data is missing or old."
            ),
            fallback,
        )
        context.add_message(
            self.name,
            "embedding_agent",
            message,
        )
        scrape_daraz_category.invoke({"category": context.subcategory or context.category})
        context.data_exists = True
        context.data_fresh = True
        context.scraped_this_request = True
        return context


@dataclass
class EmbeddingAgent:
    name = "embedding_agent"
    llm: ChatHuggingFace | None = None

    def run(self, context: AgentContext) -> AgentContext:
        reason = "new products were scraped" if context.scraped_this_request else "the vector database is missing"
        fallback = f"I am creating FAISS embeddings because {reason}."
        message = CollaborativeLLMAgent(self.llm).think(
            (
                "You are the Embedding Agent in a multi-agent shopping assistant. "
                "Write one short message to the Recommendation Agent. Explain that "
                f"you will create FAISS embeddings because {reason}."
            ),
            fallback,
        )
        context.add_message(
            self.name,
            "recommendation_agent",
            message,
        )
        embed_stored_products.invoke({})
        context.vector_db_exists = True
        return context


@dataclass
class RecommendationAgent:
    name = "recommendation_agent"
    llm: ChatHuggingFace | None = None

    def run(self, context: AgentContext) -> AgentContext:
        fallback = f"I am recommending products for '{context.user_query}' in category '{context.category}'."
        message = CollaborativeLLMAgent(self.llm).think(
            (
                "You are the Recommendation Agent in a multi-agent shopping assistant. "
                "Write one short message to the LLM orchestrator. Explain that you "
                f"will recommend products for query '{context.user_query}' in category '{context.category}'."
            ),
            fallback,
        )
        context.add_message(
            self.name,
            "llm_orchestrator",
            message,
        )
        context.final_response = recommend_top_products.invoke(
            {
                "query": context.user_query,
                "top_k": context.top_k,
                "rank_low_price": True,
                "category": context.subcategory or context.category,
            }
        )
        return context


def build_data_check_agent() -> DataCheckAgent:
    return DataCheckAgent()


def build_scraper_agent() -> ScraperAgent:
    return ScraperAgent()


def build_embedding_agent() -> EmbeddingAgent:
    return EmbeddingAgent()


def build_recommendation_agent() -> RecommendationAgent:
    return RecommendationAgent()
