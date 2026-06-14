from __future__ import annotations

import argparse
import asyncio
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse

import yaml
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright
from pymongo import MongoClient

DEFAULT_MONGO_URI = "mongodb://localhost:27017/"
DEFAULT_DB_NAME = "ecomerce_prd"
DEFAULT_COLLECTION_NAME = "scrpe_prd"

PRODUCT_SELECTORS = [
    "div[data-qa-locator='product-item']",
    "div.Bm3ON",
    "div.gridItem--Yd0sa",
]
TITLE_SELECTORS = [
    "a[title]",
    ".RfADt a",
    "a",
]
PRICE_SELECTORS = [
    "span[data-qa-locator='product-price']",
    ".aBrP0 span",
    ".ooOxS",
]
IMAGE_SELECTORS = [
    "img",
]
NEXT_PAGE_SELECTORS = [
    "li.ant-pagination-next:not(.ant-pagination-disabled) a",
    "a[title='Next Page']",
]

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
]


def now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def load_categories(path: str) -> dict:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    categories = data.get("categories", {})
    if not categories:
        raise ValueError(f"No categories found in {path}")
    return categories


def normalize_link(raw_link: str) -> str:
    value = raw_link.strip()
    if value.startswith("//"):
        return f"https:{value}"
    if value.startswith("/"):
        return urljoin("https://www.daraz.pk", value)
    return value


def build_page_url(base_url: str, page_num: int) -> str:
    if page_num <= 1:
        return base_url
    parsed = urlparse(base_url)
    query = parse_qs(parsed.query)
    query["page"] = [str(page_num)]
    updated = parsed._replace(query=urlencode(query, doseq=True))
    return urlunparse(updated)


async def extract_text(scope, selectors: list[str]) -> str | None:
    for selector in selectors:
        try:
            loc = scope.locator(selector)
            if await loc.count() == 0:
                continue
            text = (await loc.first.inner_text()).strip()
            if text:
                return text
        except Exception:
            continue
    return None


async def extract_attr(scope, selectors: list[str], attr: str) -> str | None:
    for selector in selectors:
        try:
            loc = scope.locator(selector)
            if await loc.count() == 0:
                continue
            value = await loc.first.get_attribute(attr)
            if value and value.strip():
                return value.strip()
        except Exception:
            continue
    return None


async def wait_for_product_selector(page) -> str | None:
    for selector in PRODUCT_SELECTORS:
        try:
            await page.wait_for_selector(selector, timeout=12000)
            return selector
        except PlaywrightTimeoutError:
            continue
    return None


async def has_next_page(page) -> bool:
    for selector in NEXT_PAGE_SELECTORS:
        try:
            loc = page.locator(selector)
            if await loc.count() > 0 and await loc.first.is_visible():
                return True
        except Exception:
            continue
    return False


class DarazScraper:
    def __init__(self, mongo_uri: str, db_name: str, collection_name: str):
        self.client = MongoClient(mongo_uri)
        self.db = self.client[db_name]
        self.collection = self.db[collection_name]
        self.collection.create_index("link", unique=True)

    async def scrape_cycle(self, categories: dict, max_pages: int) -> None:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(user_agent=random.choice(USER_AGENTS))
            page = await context.new_page()
            page.set_default_timeout(30000)
            for category, subcategories in categories.items():
                for subcategory, url in subcategories.items():
                    await self._scrape_subcategory(page, category, subcategory, url, max_pages)
            await context.close()
            await browser.close()

    async def _scrape_subcategory(self, page, category: str, subcategory: str, url: str, max_pages: int) -> None:
        print(f"\n--- Scraping {subcategory} under {category} ---")
        scraped_links: set[str] = set()
        had_product_page = False
        page_num = 1
        while True:
            if max_pages > 0 and page_num > max_pages:
                break
            target = build_page_url(url, page_num)
            print(f"Page {page_num}: {target}")
            try:
                await page.goto(target, wait_until="domcontentloaded", timeout=60000)
                await page.wait_for_load_state("networkidle", timeout=15000)
            except PlaywrightTimeoutError:
                print(f"[WARN] Timeout while loading {target}")
                break

            selector = await wait_for_product_selector(page)
            if not selector:
                page_title = (await page.title()).lower()
                if "access denied" in page_title or "forbidden" in page_title:
                    print(f"[WARN] Daraz blocked access for {subcategory}.")
                else:
                    print(f"[WARN] No product selector found for {subcategory} page {page_num}.")
                break

            cards = page.locator(selector)
            count = await cards.count()
            if count == 0:
                break
            had_product_page = True
            print(f"Found {count} cards on page {page_num}.")

            for idx in range(count):
                card = cards.nth(idx)
                raw_link = await extract_attr(card, TITLE_SELECTORS, "href")
                if not raw_link:
                    continue
                link = normalize_link(raw_link)
                if not link or link in scraped_links:
                    continue
                scraped_links.add(link)
                title = await extract_attr(card, ["a[title]"], "title")
                if not title:
                    title = await extract_text(card, TITLE_SELECTORS)
                if not title:
                    continue
                price = await extract_text(card, PRICE_SELECTORS) or "No Price"
                image = await extract_attr(card, IMAGE_SELECTORS, "src")
                if not image:
                    image = await extract_attr(card, IMAGE_SELECTORS, "data-src")

                doc = {
                    "category": category,
                    "subcategory": subcategory,
                    "title": title.strip(),
                    "link": link,
                    "price": price.strip(),
                    "image": image,
                    "source": "daraz",
                    "last_scraped": now_stamp(),
                }
                self.collection.update_one({"link": link}, {"$set": doc}, upsert=True)

            if not await has_next_page(page):
                break
            page_num += 1
            await asyncio.sleep(random.uniform(1.0, 2.2))

        if had_product_page and scraped_links:
            existing_links = {
                row["link"]
                for row in self.collection.find(
                    {"source": "daraz", "category": category, "subcategory": subcategory},
                    {"_id": 0, "link": 1},
                )
            }
            stale = list(existing_links - scraped_links)
            if stale:
                result = self.collection.delete_many({"source": "daraz", "link": {"$in": stale}})
                print(f"Removed {result.deleted_count} stale products in {subcategory}.")
        elif not had_product_page:
            print(f"[INFO] Cleanup skipped for {subcategory} due to blocked/empty scrape.")


async def scrape_daraz_categories(
    categories: dict,
    mongo_uri: str = DEFAULT_MONGO_URI,
    db_name: str = DEFAULT_DB_NAME,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    max_pages: int = 1,
) -> int:
    scraper = DarazScraper(
        mongo_uri=mongo_uri,
        db_name=db_name,
        collection_name=collection_name,
    )
    before_count = scraper.collection.count_documents({"source": "daraz"})
    await scraper.scrape_cycle(categories=categories, max_pages=max_pages)
    after_count = scraper.collection.count_documents({"source": "daraz"})
    scraper.client.close()
    return after_count - before_count


async def main() -> None:
    parser = argparse.ArgumentParser(description="Daraz Playwright scraper")
    parser.add_argument("--once", action="store_true", help="Run one cycle and exit")
    parser.add_argument("--categories-file", default="config/categories_daraz.yaml")
    parser.add_argument("--max-pages", type=int, default=3, help="Max pages per subcategory (0 = until next button ends)")
    parser.add_argument("--interval-seconds", type=int, default=10800)
    parser.add_argument("--mongo-uri", default=None)
    parser.add_argument("--db-name", default=None)
    parser.add_argument("--collection-name", default=None)
    args = parser.parse_args()

    mongo_uri = args.mongo_uri or os.getenv("MONGO_URI", DEFAULT_MONGO_URI)
    db_name = args.db_name or os.getenv("DARAZ_SCRAPER_DB", DEFAULT_DB_NAME)
    collection_name = args.collection_name or os.getenv("DARAZ_SCRAPER_COLLECTION", DEFAULT_COLLECTION_NAME)
    categories = load_categories(args.categories_file)
    scraper = DarazScraper(mongo_uri=mongo_uri, db_name=db_name, collection_name=collection_name)

    if args.once:
        await scraper.scrape_cycle(categories=categories, max_pages=args.max_pages)
        return

    while True:
        await scraper.scrape_cycle(categories=categories, max_pages=args.max_pages)
        print(f"Sleeping for {args.interval_seconds} seconds before next cycle.")
        await asyncio.sleep(args.interval_seconds)


if __name__ == "__main__":
    asyncio.run(main())
