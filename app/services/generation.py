import os
from typing import Any

from app.models.schemas import CitationReference
from app.services.ingestion import get_async_openai_client


async def generate_grounded_answer(
    question: str, context: list[dict[str, Any]]
) -> tuple[str, list[CitationReference]]:
    if not context:
        return (
            "I couldn't find any relevant context in the uploaded documents to answer your question.",
            [],
        )

    context_blocks: list[str] = []
    citations: list[CitationReference] = []

    for idx, item in enumerate(context, start=1):
        context_blocks.append(
            f"[Source {idx}] (File: {item['document']}, Page: {item['page']})\n{item['text']}\n"
        )
        citations.append(
            CitationReference(
                source_id=idx,
                document=item["document"],
                page=item["page"],
                chunk_id=item["chunk_id"],
                score=item.get("score"),
                snippet=item["text"][:240] + ("..." if len(item["text"]) > 240 else ""),
                document_id=item.get("document_id"),
            )
        )

    formatted_context = "\n".join(context_blocks)

    system_prompt = (
        "You are a precise, grounded document QA assistant. Answer the user's question using ONLY the provided context.\n\n"
        "Grounding & Reference Rules:\n"
        "1. Every factual statement or key piece of information in your answer MUST include an inline citation citing the source number, for example [1] or [1, 2].\n"
        "2. Place citations directly after the sentence or clause they support.\n"
        "3. If the context does not contain enough information to answer the question, state: 'I cannot determine the answer from the uploaded documents.'\n"
        "4. Do not make up facts or extrapolate beyond the provided text."
    )

    user_prompt = f"<context>\n{formatted_context}\n</context>\n\nQuestion: {question}"

    client = get_async_openai_client()
    chat_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

    response = await client.chat.completions.create(
        model=chat_model,
        temperature=0.1,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    raw_answer = response.choices[0].message.content or ""
    return raw_answer.strip(), citations


async def generate_answer(question: str, context: list[dict[str, Any]]) -> str:
    """Convenience wrapper returning answer string."""
    answer, _ = await generate_grounded_answer(question, context)
    return answer

