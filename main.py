from __future__ import annotations

import re
from pathlib import Path

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from orchestrator import UNSUPPORTED_RESPONSE, build_shopping_assistant_orchestrator


BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="Shopping Assistant API")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)


class Product(BaseModel):
    title: str
    price: str
    parsed_price: str
    category: str
    source: str
    link: str


class SearchResponse(BaseModel):
    query: str
    status: str
    message: str | None = None
    executed_agents: list[str] = Field(default_factory=list)
    products: list[Product] = Field(default_factory=list)
    raw_response: str | None = None


def parse_products(response: str) -> list[Product]:
    pattern = re.compile(
        r"(?ms)^\d+\.\s(?P<title>.*?)\n"
        r"\s+Price:\s(?P<price>.*?)\n"
        r"\s+Parsed Price:\s(?P<parsed_price>.*?)\n"
        r"\s+Category:\s(?P<category>.*?)\n"
        r"\s+Source:\s(?P<source>.*?)\n"
        r"\s+Link:\s(?P<link>.*?)(?=\n\d+\.|\Z)"
    )
    return [Product(**match.groupdict()) for match in pattern.finditer(response)]


def run_search(query: str) -> SearchResponse:
    assistant = build_shopping_assistant_orchestrator()
    result = assistant.run(query)
    response = result.get("response", "")
    executed_agents = result.get("agents_called") or sorted(assistant.executed_agents)

    if not result.get("supported") or response == UNSUPPORTED_RESPONSE or response.startswith("Workflow stopped"):
        return SearchResponse(
            query=query,
            status="error",
            message=response,
            executed_agents=executed_agents,
        )

    products = parse_products(response)
    if products:
        return SearchResponse(
            query=query,
            status="ok",
            message=f"Found {len(products)} products.",
            executed_agents=executed_agents,
            products=products,
        )

    return SearchResponse(
        query=query,
        status="ok",
        message="The assistant returned a response, but no product cards could be parsed.",
        executed_agents=executed_agents,
        raw_response=response,
    )


@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.post("/api/search", response_model=SearchResponse)
async def search_products(request: SearchRequest) -> SearchResponse:
    return await run_in_threadpool(run_search, request.query.strip())
