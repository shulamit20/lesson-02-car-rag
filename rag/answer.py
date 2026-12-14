"""Answers a question from the retrieved chunks, as a Pydantic object with citations."""
from pydantic import BaseModel, Field

from rag.chunking import Chunk

MODEL = "claude-haiku-5-5"

SYSTEM = """אתה עונה על שאלות של לקוחות חברת הרכב "אופק רכב".
ענה רק על סמך הקטעים שבתוך <chunk>. אל תשתמש בידע כללי.
לכל טענה בתשובה, הוסף ציטוט: מזהה הקטע וציטוט מדויק מתוכו, מילה במילה.
אם הקטעים לא מספיקים כדי לענות, החזר insufficient_context=true, בלי ציטוטים.
ענה בעברית, במשפטים קצרים."""


class Citation(BaseModel):
    chunk_id: str = Field(description="The chunk id, exactly as it appears in <chunk id=...>")
    quote: str = Field(description="An exact quote from that chunk, word for word")


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    insufficient_context: bool


def build_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f'<chunk id="{c.id}">\n{c.text}\n</chunk>' for c in chunks)


def ask(question: str, chunks: list[Chunk], client=None) -> tuple[Answer, object]:
    """Returns the parsed Answer and the token usage. Needs ANTHROPIC_API_KEY in the environment."""
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    response = client.messages.parse(
        model=MODEL,
        max_tokens=4000,
        system=SYSTEM,
        messages=[{"role": "user", "content": f"{build_context(chunks)}\n\nשאלה: {question}"}],
        output_format=Answer,
    )
    return response.parsed_output, response.usage


def verify_citations(answer: Answer, chunks: list[Chunk]) -> list[Citation]:
    """TODO (step 5): return the citations that are NOT backed by the chunks.

    A citation is bad if its chunk_id is not one of the chunks we sent,
    or if its quote does not appear in that chunk's text.
    An empty list means every citation checks out.
    """
    def normalize(text: str) -> str:
        return " ".join(text.split())

    texts = {c.id: normalize(c.text) for c in chunks}
    bad = []
    for citation in answer.citations:
        text = texts.get(citation.chunk_id)
        if text is None or normalize(citation.quote) not in text:
            bad.append(citation)
    return bad


def ask_gemini(question: str, chunks: list[Chunk]) -> tuple[Answer, object]:
    """Same as ask(), but with Gemini. Needs GEMINI_API_KEY in the environment."""
    import os
    from types import SimpleNamespace

    from google import genai
    from google.genai import types

    import truststore
    truststore.inject_into_ssl()
    
    client = genai.Client()
    response = client.models.generate_content(
        model=os.environ.get("GEMINI_MODEL", "gemini-flash-latest"),
        contents=f"{build_context(chunks)}\n\nשאלה: {question}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            max_output_tokens=4000,
            response_mime_type="application/json",
            response_schema=Answer,
        ),
    )
    answer = Answer.model_validate_json(response.text)
    meta = response.usage_metadata
    usage = SimpleNamespace(
        input_tokens=(meta.prompt_token_count or 0) if meta else 0,
        output_tokens=(meta.candidates_token_count or 0) if meta else 0,
    )
    return answer, usage