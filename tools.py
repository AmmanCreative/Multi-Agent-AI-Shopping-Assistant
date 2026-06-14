from __future__ import annotations

import asyncio
import re

from langchain_core.tools import tool

from daraz import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DB_NAME,
    DEFAULT_MONGO_URI,
    load_categories,
    scrape_daraz_categories,
)
from vector_store import VECTOR_DB_PATH, embed_products_to_faiss, search_products


RECOMMENDATION_CATEGORY_FILTERS = {
    "laptops": {"subcategory": "laptops"},
    "mobiles": {"subcategory": "mobiles"},
    "tablets": {"subcategory": "tablets"},
    "ac": {"subcategory": "ac"},
    "refrigerators": {"subcategory": "refrigerators"},
    "washing_machines": {"subcategory": "washing_machines"},
    "microwave_ovens": {"subcategory": "microwave_ovens"},
    "appliances": {"category": "appliances"},
    "accessories": {"subcategory": {"$in": ["headphones", "smart_watches"]}},
}

SCRAPER_CATEGORY_GROUPS = {
    "laptops": {"electronics": ["laptops"]},
    "mobiles": {"electronics": ["mobiles"]},
    "tablets": {"electronics": ["tablets"]},
    "ac": {"appliances": ["ac"]},
    "refrigerators": {"appliances": ["refrigerators"]},
    "washing_machines": {"appliances": ["washing_machines"]},
    "microwave_ovens": {"appliances": ["microwave_ovens"]},
    "appliances": {"appliances": ["ac", "refrigerators", "washing_machines", "microwave_ovens"]},
    "headphones": {"electronics": ["headphones"]},
    "smart_watches": {"electronics": ["smart_watches"]},
    "accessories": {"electronics": ["headphones", "smart_watches"]},
}


def parse_price_constraints(query: str) -> tuple[float | None, float | None]:
    normalized_query = query.lower().replace(",", "")
    min_price = None
    max_price = None

    for match in re.finditer(r"\d+(?:\.\d+)?", normalized_query):
        value = float(match.group(0))
        before = normalized_query[max(0, match.start() - 35) : match.start()]

        above_pos = max(before.rfind(word) for word in ["above", "over", "more than", "greater than", "minimum", "min"])
        below_pos = max(before.rfind(word) for word in ["under", "below", "less than", "maximum", "max"])

        if above_pos > below_pos:
            min_price = value
        elif below_pos > above_pos:
            max_price = value

    return min_price, max_price


def parse_target_price(query: str) -> float | None:
    normalized_query = query.lower().replace(",", "")
    numbers = [float(match.group(0)) for match in re.finditer(r"\d+(?:\.\d+)?", normalized_query)]
    if not numbers:
        return None

    if any(word in normalized_query for word in ["above", "over", "more than", "greater than", "under", "below", "less than"]):
        return None

    return numbers[-1]


@tool
def scrape_all_daraz_products(
    categories_file: str = "config/categories_daraz.yaml",
    max_pages: int = 3,
) -> str:
    """Scrape every Daraz product link from the categories file and store them in MongoDB."""
    categories = load_categories(categories_file)
    changed_count = asyncio.run(
        scrape_daraz_categories(
            categories=categories,
            mongo_uri=DEFAULT_MONGO_URI,
            db_name=DEFAULT_DB_NAME,
            collection_name=DEFAULT_COLLECTION_NAME,
            max_pages=max_pages,
        )
    )
    return (
        "Scraped all configured Daraz product links from "
        f"{categories_file} and stored products in "
        f"{DEFAULT_DB_NAME}.{DEFAULT_COLLECTION_NAME}. "
        f"Daraz product count change: {changed_count}."
    )


@tool
def scrape_daraz_category(
    category: str,
    categories_file: str = "config/categories_daraz.yaml",
    max_pages: int = 3,
) -> str:
    """Scrape one supported Daraz category and store the products in MongoDB."""
    safe_category = category.strip().lower()
    if safe_category not in SCRAPER_CATEGORY_GROUPS:
        supported = ", ".join(sorted(SCRAPER_CATEGORY_GROUPS))
        raise ValueError(f"Unsupported scrape category '{category}'. Supported: {supported}.")

    all_categories = load_categories(categories_file)
    selected_categories = {}
    for group_name, subcategory_names in SCRAPER_CATEGORY_GROUPS[safe_category].items():
        available_group = all_categories.get(group_name, {})
        selected_subcategories = {
            subcategory_name: available_group[subcategory_name]
            for subcategory_name in subcategory_names
            if subcategory_name in available_group
        }
        if selected_subcategories:
            selected_categories[group_name] = selected_subcategories

    if not selected_categories:
        raise ValueError(f"No Daraz URLs configured for category '{safe_category}'.")

    changed_count = asyncio.run(
        scrape_daraz_categories(
            categories=selected_categories,
            mongo_uri=DEFAULT_MONGO_URI,
            db_name=DEFAULT_DB_NAME,
            collection_name=DEFAULT_COLLECTION_NAME,
            max_pages=max_pages,
        )
    )
    return (
        f"Scraped Daraz category '{safe_category}' from {categories_file} and stored "
        f"products in {DEFAULT_DB_NAME}.{DEFAULT_COLLECTION_NAME}. "
        f"Daraz product count change: {changed_count}."
    )


@tool
def embed_stored_products() -> str:
    """Embed stored MongoDB products and save them to the local FAISS vector database."""
    embedded_count = embed_products_to_faiss()
    if embedded_count == 0:
        return (
            f"No products found in {DEFAULT_DB_NAME}.{DEFAULT_COLLECTION_NAME}. "
            "Run the scraper agent before embedding."
        )

    return (
        f"Embedded {embedded_count} products from "
        f"{DEFAULT_DB_NAME}.{DEFAULT_COLLECTION_NAME} and saved the vector DB at "
        f"{VECTOR_DB_PATH}."
    )


@tool
def recommend_top_products(
    query: str,
    top_k: int = 3,
    rank_low_price: bool = True,
    category: str | None = None,
) -> str:
    """Recommend matching products from the vector database, optionally ranking lower prices first."""
    safe_query = query.strip()
    if not safe_query:
        return "Please provide a product search query."

    metadata_filter = None
    if category:
        metadata_filter = RECOMMENDATION_CATEGORY_FILTERS.get(category)

    min_price, max_price = parse_price_constraints(safe_query)
    target_price = parse_target_price(safe_query)
    products = search_products(
        safe_query,
        top_k=top_k,
        rank_low_price=rank_low_price and target_price is None,
        candidate_k=max(top_k, 200),
        metadata_filter=metadata_filter,
        min_price=min_price,
        max_price=max_price,
        target_price=target_price,
    )
    if not products:
        return f"No matching products found for '{safe_query}'."

    if target_price is not None:
        ranking_note = f"ranked closest to Rs. {target_price:g}"
    elif rank_low_price:
        ranking_note = "ranked by lowest price"
    else:
        ranking_note = "ranked by vector relevance"
    price_note = ""
    if min_price is not None:
        price_note += f", price >= {min_price:g}"
    if max_price is not None:
        price_note += f", price <= {max_price:g}"
    lines = [f"Top {len(products)} products for '{safe_query}' ({ranking_note}{price_note}):"]
    for index, product in enumerate(products, start=1):
        lines.extend(
            [
                f"{index}. {product.get('title')}",
                f"   Price: {product.get('price')}",
                f"   Parsed Price: {product.get('price_value')}",
                f"   Category: {product.get('category')} / {product.get('subcategory')}",
                f"   Source: {product.get('source')}",
                f"   Link: {product.get('link')}",
            ]
        )

    return "\n".join(lines)
