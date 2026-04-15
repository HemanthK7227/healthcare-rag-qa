def format_citations(retrieved: list[dict]) -> list[dict]:
    """Convert raw retrieved chunks into structured citation objects."""
    citations = []
    seen = set()
    for r in retrieved:
        meta = r.get("metadata", {})
        doc = meta.get("document", "Unknown")
        page = meta.get("page")
        key = f"{doc}:{page}"
        if key not in seen:
            citations.append({
                "document": doc,
                "page": page,
                "section": meta.get("section"),
                "similarity_score": round(r.get("similarity_score", 0.0), 3),
            })
            seen.add(key)
    return citations
