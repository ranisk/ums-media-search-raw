from __future__ import annotations

from typing import List

from ums_raw.rag_answer import extractive_answer, local_answer
from ums_raw.rag_retrieve import retrieve


def chat_loop(mode: str = "extractive", history_limit: int = 5) -> None:
    history: List[str] = []
    while True:
        try:
            question = input("Question> ")
        except EOFError:
            break
        if not question.strip():
            continue
        evidence = retrieve(question)
        if mode == "local":
            answer = local_answer(question, evidence)
        else:
            answer = extractive_answer(question, evidence)
        print(answer)
        history.append(question)
        if len(history) > history_limit:
            history = history[-history_limit:]
