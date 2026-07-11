from __future__ import annotations

from typing import Dict, List, Optional

from ums_raw.search_hybrid import hybrid_search


def retrieve(query: str, mode: str = "hybrid") -> List[Dict[str, object]]:
    if mode == "hybrid":
        return hybrid_search(query)
    if mode == "keyword":
        from ums_raw.search_keyword import keyword_search

        return keyword_search(query)
    if mode == "vector":
        from ums_raw.search_vector import vector_search

        return vector_search(query)
    return hybrid_search(query)
