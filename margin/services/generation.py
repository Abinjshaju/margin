import json
import os
from typing import Any, AsyncGenerator

from margin.models.schemas import CitationReference
from margin.services.ingestion import get_async_openai_client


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
        "Grounding & Synthesis Rules:\n"
        "1. Every factual statement or key piece of information in your answer MUST include an inline citation citing the source number, for example [1] or [1, 2].\n"
        "2. Place citations directly after the sentence or clause they support.\n"
        "3. Synthesize information across narrative text, bullet points, and tables (e.g. relate city/facility names like Fremont to their state like California, and incorporate capacities and statuses described across both text and tables).\n"
        "4. If the context does not contain enough information to answer the question, state: 'I cannot determine the answer from the uploaded documents.'\n"
        "5. Do not make up facts or extrapolate beyond the provided text."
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


async def generate_grounded_stream(
    question: str, context: list[dict[str, Any]]
) -> AsyncGenerator[str, None]:
    """Streams SSE events (citations metadata followed by delta tokens and completion)."""
    if not context:
        yield f"event: citations\ndata: {json.dumps([])}\n\n"
        yield f"event: delta\ndata: {json.dumps({'text': 'I could not find any relevant context in the uploaded documents to answer your question.'})}\n\n"
        yield f"event: done\ndata: {{}}\n\n"
        return

    context_blocks: list[str] = []
    citations_data: list[dict[str, Any]] = []

    for idx, item in enumerate(context, start=1):
        context_blocks.append(
            f"[Source {idx}] (File: {item['document']}, Page: {item['page']})\n{item['text']}\n"
        )
        citations_data.append(
            {
                "source_id": idx,
                "document": item["document"],
                "page": item["page"],
                "chunk_id": item["chunk_id"],
                "score": item.get("score"),
                "snippet": item["text"][:240] + ("..." if len(item["text"]) > 240 else ""),
                "document_id": item.get("document_id"),
            }
        )

    # 1. Send citations immediately so UI can render source cards
    yield f"event: citations\ndata: {json.dumps(citations_data)}\n\n"

    formatted_context = "\n".join(context_blocks)
    system_prompt = (
        "You are a precise, grounded document QA assistant. Answer the user's question using ONLY the provided context.\n\n"
        "Grounding & Synthesis Rules:\n"
        "1. Every factual statement or key piece of information in your answer MUST include an inline citation citing the source number, for example [1] or [1, 2].\n"
        "2. Place citations directly after the sentence or clause they support.\n"
        "3. Synthesize information across narrative text, bullet points, and tables (e.g. relate city/facility names like Fremont to their state like California, and incorporate capacities and statuses described across both text and tables).\n"
        "4. If the context does not contain enough information to answer the question, state: 'I cannot determine the answer from the uploaded documents.'\n"
        "5. Do not make up facts or extrapolate beyond the provided text."
    )

    user_prompt = f"<context>\n{formatted_context}\n</context>\n\nQuestion: {question}"

    client = get_async_openai_client()
    chat_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

    stream = await client.chat.completions.create(
        model=chat_model,
        temperature=0.1,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        stream=True,
    )

    async for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices and chunk.choices[0].delta else None
        if delta:
            yield f"event: delta\ndata: {json.dumps({'text': delta})}\n\n"

    yield f"event: done\ndata: {{}}\n\n"


async def generate_answer(question: str, context: list[dict[str, Any]]) -> str:
    """Convenience wrapper returning answer string."""
    answer, _ = await generate_grounded_answer(question, context)
    return answer


