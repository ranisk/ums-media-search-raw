from __future__ import annotations

from typing import Dict, List

import requests

from ums_raw.config import LOCAL_LLM_MODEL, LOCAL_LLM_URL


def extractive_answer(question: str, evidence: List[Dict[str, object]]) -> str:
    if not evidence:
        return "I could not find supporting evidence in the indexed local content."
    sentences = []
    seen = set()
    for item in evidence[:5]:
        text = str(item.get("text") or item.get("matched_text") or "")
        if text and text not in seen:
            sentences.append(text)
            seen.add(text)
    answer = " ".join(sentences[:3])
    sources = []
    for idx, item in enumerate(evidence[:5], start=1):
        page = item.get("page")
        start = item.get("start_time")
        end = item.get("end_time")
        label = item.get("file")
        if page is not None:
            label += f", page {page}"
        elif start is not None and end is not None:
            label += f", {start:02.0f}-{end:02.0f}"
        sources.append(f"{idx}. {label}")
    return f"Answer: {answer}\n\nSources:\n" + "\n".join(sources)


def local_answer(question: str, evidence: List[Dict[str, object]]) -> str:
    if not LOCAL_LLM_URL:
        return extractive_answer(question, evidence)
    context = "\n".join(
        f"- {item.get('file')} | {item.get('text')}"
        for item in evidence[:5]
    )
    prompt = (
        "You must answer only from the retrieved local context. "
        "Do not invent facts. If the answer is not present in the context, say so. "
        "Include source references in the answer.\n\n"
        f"Question: {question}\n\nContext:\n{context}"
    )
    payload = {
        "model": LOCAL_LLM_MODEL or "llama3",
        "prompt": prompt,
        "stream": False,
    }
    try:
        response = requests.post(LOCAL_LLM_URL, json=payload, timeout=20)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, dict):
            text = data.get("response") or data.get("content") or data.get("text") or ""
        else:
            text = str(data)
        if text:
            return f"{text}\n\nSources:\n" + "\n".join(
                f"{idx}. {item.get('file')}"
                for idx, item in enumerate(evidence[:5], start=1)
            )
    except Exception:
        pass
    return extractive_answer(question, evidence)
