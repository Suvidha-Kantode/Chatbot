from ddgs import DDGS


def web_search(query: str, max_results: int = 4) -> str:
    try:
        results = DDGS().text(query, max_results=max_results)
        if not results:
            return f"No web results found for '{query}'."

        lines = []
        for item in results:
            title = item.get("title", "")
            body = item.get("body", "")
            href = item.get("href", "")
            lines.append(f"- {title}: {body} ({href})")
        return "\n".join(lines)
    except Exception as err:
        return f"Web search failed: {err}"