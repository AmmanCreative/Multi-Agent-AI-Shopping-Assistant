from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from agents import (
    AgentContext,
    build_data_check_agent,
    build_embedding_agent,
    build_recommendation_agent,
    build_scraper_agent,
)
from daraz import DEFAULT_COLLECTION_NAME, DEFAULT_DB_NAME, DEFAULT_MONGO_URI


load_dotenv()

logger = logging.getLogger(__name__)

SUPPORTED_CATEGORIES = ("laptops", "mobiles", "tablets", "appliances", "accessories")
UNSUPPORTED_RESPONSE = (
    "Sorry, this shopping assistant currently supports only laptops, mobiles, "
    "tablets, appliances, and accessories."
)

FALLBACK_CATEGORY_HINTS = {
    "laptops": [
        "gaming laptop",
        "laptop",
        "notebook",
        "ultrabook",
        "dell",
        "hp",
        "lenovo",
        "asus",
        "acer",
        "macbook",
    ],
    "mobiles": [
        "smartphone",
        "mobile",
        "phone",
        "samsung",
        "xiaomi",
        "realme",
        "vivo",
        "oppo",
        "iphone",
    ],
    "tablets": ["tablet", "tab", "ipad", "samsung tab", "xiaomi pad"],
    "appliances": [
        "appliance",
        "ac",
        "air conditioner",
        "refrigerator",
        "fridge",
        "washing machine",
        "microwave",
    ],
    "accessories": ["headphones", "earbuds", "smartwatch", "smart watch", "airpods"],
}

SUBCATEGORY_HINTS = {
    "ac": ["ac", "air conditioner", "air conditioning"],
    "refrigerators": ["refrigerator", "fridge"],
    "washing_machines": ["washing machine", "washer"],
    "microwave_ovens": ["microwave", "microwave oven"],
    "headphones": ["headphones", "earbuds", "airpods"],
    "smart_watches": ["smartwatch", "smart watch"],
}

SUBCATEGORY_TO_CATEGORY = {
    "ac": "appliances",
    "refrigerators": "appliances",
    "washing_machines": "appliances",
    "microwave_ovens": "appliances",
    "headphones": "accessories",
    "smart_watches": "accessories",
}


@dataclass(frozen=True)
class LLMDecision:
    category: str
    supported: bool
    confidence: float
    action: str


@dataclass
class OrchestratorResult:
    category: str | None
    supported: bool
    subcategory: str | None = None
    agents_called: list[str] = field(default_factory=list)
    response: str = ""
    confidence: float = 0.0
    action: str = "terminate"
    data_exists: bool | None = None
    data_fresh: bool | None = None
    collaboration_messages: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ShoppingAssistantOrchestrator:
    freshness_hours: int = 24
    default_top_k: int = 10
    mongo_uri: str = DEFAULT_MONGO_URI
    db_name: str = DEFAULT_DB_NAME
    collection_name: str = DEFAULT_COLLECTION_NAME
    executed_agents: list[str] = field(default_factory=list)
    llm: ChatHuggingFace | None = field(default=None, repr=False)

    def run(self, user_query: str) -> dict[str, Any]:
        return self.run_structured(user_query).to_dict()

    def run_structured(self, user_query: str) -> OrchestratorResult:
        self.executed_agents.clear()
        query = user_query.strip()
        self.log("User Query Received")

        if not query:
            return OrchestratorResult(
                category=None,
                supported=False,
                response="Please provide a product search query.",
            )

        try:
            decision = self.classify_intent(query)
            subcategory = self.detect_subcategory(query)
            if subcategory:
                decision = LLMDecision(
                    category=SUBCATEGORY_TO_CATEGORY[subcategory],
                    supported=True,
                    confidence=max(decision.confidence, 0.95),
                    action="recommend",
                )
            self.log(f"Category = {decision.category}")
            self.log(f"Subcategory = {subcategory}")
            self.log(f"Supported = {decision.supported}")

            if not decision.supported or decision.category not in SUPPORTED_CATEGORIES:
                return OrchestratorResult(
                    category=decision.category,
                    supported=False,
                    subcategory=subcategory,
                    confidence=decision.confidence,
                    action="terminate",
                    response=UNSUPPORTED_RESPONSE,
                )

            context = AgentContext(
                user_query=query,
                category=decision.category,
                subcategory=subcategory,
                freshness_hours=self.freshness_hours,
                top_k=self.detect_top_k(query),
                mongo_uri=self.mongo_uri,
                db_name=self.db_name,
                collection_name=self.collection_name,
            )

            self.log("Calling Data Check Agent")
            context = self.call_once(
                "data_check_agent",
                lambda: build_data_check_agent().run(context),
            )
            self.log(f"Data Exists = {context.data_exists}")
            self.log(f"Data Fresh = {context.data_fresh}")

            if not context.data_exists or not context.data_fresh:
                self.log("Calling Scraper Agent")
                context = self.call_once(
                    "scraper_agent",
                    lambda: build_scraper_agent().run(context),
                )
                self.log("Calling Embedding Agent")
                context = self.call_once(
                    "embedding_agent",
                    lambda: build_embedding_agent().run(context),
                )
            elif not context.vector_db_exists:
                self.log("Calling Embedding Agent")
                context = self.call_once(
                    "embedding_agent",
                    lambda: build_embedding_agent().run(context),
                )

            self.log("Calling Recommendation Agent")
            context = self.call_once(
                "recommendation_agent",
                lambda: build_recommendation_agent().run(context),
            )

            return OrchestratorResult(
                category=decision.category,
                supported=True,
                subcategory=subcategory,
                confidence=decision.confidence,
                action=decision.action,
                agents_called=self.executed_agents.copy(),
                response=context.final_response,
                data_exists=context.data_exists,
                data_fresh=context.data_fresh,
                collaboration_messages=[asdict(message) for message in context.messages],
            )
        except Exception as exc:
            return OrchestratorResult(
                category=None,
                supported=False,
                agents_called=self.executed_agents.copy(),
                response=f"Workflow stopped because an agent failed: {exc}",
            )

    def classify_intent(self, user_query: str) -> LLMDecision:
        try:
            raw_response = self.get_llm().invoke(self.classification_prompt(user_query))
            content = getattr(raw_response, "content", str(raw_response))
            decision = self.parse_llm_json(content)
        except Exception as exc:
            self.log(f"LLM classification failed, using fallback classifier: {exc}")
            decision = self.fallback_classify(user_query)

        category = str(decision.get("category", "unknown")).strip().lower()
        supported = bool(decision.get("supported", category in SUPPORTED_CATEGORIES))
        action = str(decision.get("action", "recommend" if supported else "terminate")).strip().lower()

        try:
            confidence = float(decision.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0

        if category not in SUPPORTED_CATEGORIES:
            supported = False
            if action != "terminate":
                action = "terminate"

        return LLMDecision(
            category=category,
            supported=supported,
            confidence=max(0.0, min(confidence, 1.0)),
            action=action,
        )

    def get_llm(self) -> ChatHuggingFace:
        if self.llm is None:
            model = HuggingFaceEndpoint(
                repo_id="Qwen/Qwen2.5-7B-Instruct",
                task="text_generation",
                temperature=0.0,
                max_new_tokens=160,
            )
            self.llm = ChatHuggingFace(llm=model)
        return self.llm

    def classification_prompt(self, user_query: str) -> str:
        return f"""
You are the central LLM orchestrator for a Daraz shopping assistant.
Classify the user's product intent into exactly one category.

Supported categories:
- laptops
- mobiles
- tablets
- appliances
- accessories

Recognize variations and brands:
- laptops: gaming laptop, notebook, ultrabook, Dell, HP, Lenovo, Asus, Acer, MacBook
- mobiles: smartphone, phone, Samsung, Xiaomi, Realme, Vivo, Oppo, iPhone
- tablets: tablet, tab, iPad, Samsung Tab, Xiaomi Pad
- appliances: AC, air conditioner, refrigerator, fridge, washing machine, microwave
- accessories: headphones, earbuds, smartwatch, smart watch, AirPods

If the request is not for a supported category, set supported to false and action to terminate.
Return only valid JSON with this exact shape:
{{"category":"tablets","supported":true,"confidence":0.95,"action":"recommend"}}

User query: {user_query}
""".strip()

    def parse_llm_json(self, content: str) -> dict[str, Any]:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            raise ValueError("LLM did not return a JSON object.")
        return json.loads(match.group(0))

    def fallback_classify(self, user_query: str) -> dict[str, Any]:
        normalized_query = user_query.lower()
        best_category = None
        best_score = 0
        for category, hints in FALLBACK_CATEGORY_HINTS.items():
            score = sum(1 for hint in hints if self.phrase_matches(normalized_query, hint))
            if score > best_score:
                best_category = category
                best_score = score

        if best_category is None:
            return {
                "category": "unknown",
                "supported": False,
                "confidence": 0.0,
                "action": "terminate",
            }

        return {
            "category": best_category,
            "supported": True,
            "confidence": min(0.65 + (best_score * 0.1), 0.95),
            "action": "recommend",
        }

    def phrase_matches(self, normalized_query: str, phrase: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(phrase.lower())}(?!\w)", normalized_query) is not None

    def detect_top_k(self, user_query: str) -> int:
        match = re.search(r"\b(?:top|show|recommend|give me)\s+(\d{1,2})\b", user_query.lower())
        if not match:
            return self.default_top_k
        return max(1, min(int(match.group(1)), 20))

    def detect_subcategory(self, user_query: str) -> str | None:
        normalized_query = user_query.lower()
        for subcategory, hints in SUBCATEGORY_HINTS.items():
            if any(self.phrase_matches(normalized_query, hint) for hint in hints):
                return subcategory
        return None

    def call_once(self, agent_name: str, callback: Callable[[], Any]) -> Any:
        if agent_name in self.executed_agents:
            raise RuntimeError(f"{agent_name} was already executed for this request.")

        self.executed_agents.append(agent_name)
        return callback()

    def log(self, message: str) -> None:
        formatted = f"[LLM ORCHESTRATOR] {message}"
        logger.info(formatted)
        print(formatted)


def build_shopping_assistant_orchestrator() -> ShoppingAssistantOrchestrator:
    return ShoppingAssistantOrchestrator()


if __name__ == "__main__":
    assistant = build_shopping_assistant_orchestrator()
    query = input("Enter your product query: ").strip()
    print(json.dumps(assistant.run(query), indent=2))
