"""Manual check of verify_citations, without calling any model."""
from rag.answer import Answer, Citation, verify_citations
from rag.chunking import chunk_by_headings
from rag.loader import load_docs

# The chunks we "sent" to the model: the engine section of אופק סיטי
chunks = [c for d in load_docs() if d.id == "of-210-city" for c in chunk_by_headings(d)]
sent = [c for c in chunks if c.meta["section"] == "מנוע והנעה"]
print("chunk sent to the model:", sent[0].id)
print(sent[0].text, "\n")

tests = [
    ("exact quote",                    Citation(chunk_id=sent[0].id, quote="| נפח מנוע | 1,200 סמ״ק |")),
    ("quote over two lines, one space", Citation(chunk_id=sent[0].id, quote="| נפח מנוע | 1,200 סמ״ק | | הספק | 84 כוח סוס |")),
    ("extra spaces inside",            Citation(chunk_id=sent[0].id, quote="נפח   מנוע  |   1,200 סמ״ק")),
    ("invented number",                Citation(chunk_id=sent[0].id, quote="| נפח מנוע | 1,600 סמ״ק |")),
    ("chunk that was not sent",        Citation(chunk_id="of-e7#1", quote="נפח מנוע")),
]
answer = Answer(answer="test", citations=[c for _, c in tests], insufficient_context=False)
bad = verify_citations(answer, sent)

for name, c in tests:
    print(f"{'✗ rejected' if c in bad else '✓ accepted'}  {name}:  {c.chunk_id}  \"{c.quote}\"")
