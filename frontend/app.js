const form = document.querySelector("#search-form");
const queryInput = document.querySelector("#query");
const button = document.querySelector("#search-button");
const statusBox = document.querySelector("#status");
const results = document.querySelector("#results");

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function setStatus(type, message) {
  statusBox.className = `status ${type}`;
  statusBox.innerHTML = `<span class="status-dot"></span><span>${escapeHtml(message)}</span>`;
}

function renderProducts(products) {
  results.innerHTML = products
    .map(
      (product, index) => `
        <article class="product-card">
          <div class="card-top">
            <div class="rank">${index + 1}</div>
            <div class="source">${escapeHtml(product.source)}</div>
          </div>
          <h2 class="product-title">${escapeHtml(product.title)}</h2>
          <div class="price">${escapeHtml(product.price)}</div>
          <div class="category">${escapeHtml(product.category)}</div>
          <a class="product-link" href="${escapeHtml(product.link)}" target="_blank" rel="noreferrer">Open product</a>
        </article>
      `
    )
    .join("");
}

function renderRawResponse(response) {
  results.innerHTML = `<div class="empty-state">${escapeHtml(response || "No products found.")}</div>`;
}

async function search(query) {
  button.disabled = true;
  results.innerHTML = "";
  setStatus("loading", "Searching products and checking the data pipeline...");

  try {
    const response = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });

    const data = await response.json();
    if (!response.ok || data.status === "error") {
      setStatus("error", data.message || "Search failed.");
      renderRawResponse(data.message);
      return;
    }

    const agents = data.executed_agents?.length ? data.executed_agents.join(", ") : "none";
    setStatus("success", `${data.message} Executed agents: ${agents}.`);

    if (data.products?.length) {
      renderProducts(data.products);
    } else {
      renderRawResponse(data.raw_response);
    }
  } catch (error) {
    setStatus("error", "Could not connect to the FastAPI backend.");
    renderRawResponse(error.message);
  } finally {
    button.disabled = false;
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const query = queryInput.value.trim();
  if (query) {
    search(query);
  }
});

document.querySelectorAll("[data-query]").forEach((example) => {
  example.addEventListener("click", () => {
    queryInput.value = example.dataset.query;
    search(example.dataset.query);
  });
});
