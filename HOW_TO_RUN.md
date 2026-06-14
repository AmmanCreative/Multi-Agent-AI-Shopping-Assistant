# How To Run

## 1. Start MongoDB

Make sure your local MongoDB is running:

```powershell
mongodb://localhost:27017/
```

The project uses:

```text
database: ecomerce_prd
collection: scrpe_prd
vector db: vector_db/products_faiss
```

## 2. Add Hugging Face Key

Your `.env` file should contain your Hugging Face token.

Example:

```env
HUGGINGFACEHUB_API_TOKEN=your_token_here
```

## 3. Run The Shopping Assistant

### Option A: FastAPI Frontend UI

Use this command:

```powershell
python -m uvicorn main:app --reload
```

Then open:

```text
http://127.0.0.1:8000
```

The FastAPI backend exposes:

```text
GET  /
POST /api/search
```

If FastAPI or Uvicorn is missing, install them:

```powershell
pip install fastapi uvicorn
```

### Option B: Terminal Chat

Use this command:

```powershell
python -X utf8 -B .\orchestrator.py
```

Then enter a query, for example:

```text
Recommend a gaming laptop under 150000
Recommend a mobile phone
Recommend an iPad under 100000
Recommend an AC
Recommend headphones
```

Type this to stop:

```text
exit
```

## 4. What The Orchestrator Does

The orchestrator is the only user-facing agent.

It receives the user query, classifies the main category, detects a more specific
subcategory when possible, and then decides which agents should run.

Supported categories:

```text
laptops
mobiles
tablets
appliances
accessories
```

Supported subcategory detection:

```text
ac -> appliances
air conditioner -> appliances
refrigerators -> appliances
washing_machines -> appliances
microwave_ovens -> appliances
headphones -> accessories
smart_watches -> accessories
```

Example:

```text
User query: Recommend an AC above 80000
Detected category: appliances
Detected subcategory: ac
MongoDB filter: source=daraz, subcategory=ac
```

If the category is unsupported, it stops immediately:

```text
Sorry, this shopping assistant currently supports only laptops, mobiles, tablets, appliances, and accessories.
```

If data exists and is fresh, it skips scraping and embedding, then calls the
Recommendation Agent.

If data is missing or outdated, it runs the agents in this order:

```text
Data Check Agent -> Scraper Agent -> Embedding Agent -> Recommendation Agent
```

If MongoDB data is fresh but the FAISS vector database is missing, it runs:

```text
Data Check Agent -> Embedding Agent -> Recommendation Agent
```

Each agent can run only once per user request.

The orchestrator returns a structured response with:

```text
category
subcategory
supported
confidence
action
agents_called
response
data_exists
data_fresh
collaboration_messages
```

## 5. Optional Direct Commands

Run only the scraper:

```powershell
python -X utf8 -B .\daraz.py --once --max-pages 1
```

Run only the embedding tool:

```powershell
python -X utf8 -B -c "from tools import embed_stored_products; print(embed_stored_products.invoke({}))"
```

Run only a recommendation:

```powershell
python -X utf8 -B -c "from tools import recommend_top_products; print(recommend_top_products.invoke({'query': 'laptop', 'top_k': 3, 'rank_low_price': True, 'category': 'laptops'}))"
```
