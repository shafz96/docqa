import io

from docx import Document

from app.engine import KnowledgeBase, Sessions, answer_question, chunk_pages, contextualize, split_sentences

TXT = b"""Acme Corp was founded in 1998 in Austin, Texas. The company builds industrial robots.

Refund policy. Customers may return any robot within 30 days of delivery for a full refund.
Returns after 30 days are only accepted if the unit is defective.

Support hours. The support team is available Monday to Friday from 9am to 6pm Central time.
Emergency repairs can be requested at any time through the customer portal.
"""


def make_kb():
    kb = KnowledgeBase()
    kb.add_document("acme.txt", TXT)
    return kb


def test_chunking_keeps_sentences_and_overlaps():
    text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(40))
    chunks = chunk_pages([(1, text)], max_words=30, overlap=1)
    assert len(chunks) > 3
    last_of_first = split_sentences(chunks[0][1])[-1]
    assert split_sentences(chunks[1][1])[0] == last_of_first  # shared sentence


def test_retrieval_finds_right_passage():
    hits = make_kb().search("How long do I have to return a robot?")
    assert hits and "30 days" in hits[0][0].text


def test_answer_is_grounded():
    result = answer_question(make_kb(), Sessions(), "When is support available?")
    assert "Monday to Friday" in result["answer"]
    assert result["sources"][0]["page"] == 1


def test_unrelated_question_is_declined():
    result = answer_question(make_kb(), Sessions(), "What is the airspeed of a swallow?")
    assert result["mode"] == "none" and result["sources"] == []


def test_follow_up_uses_history():
    kb, sessions = make_kb(), Sessions()
    answer_question(kb, sessions, "Where was Acme founded?", session_id="s1")
    assert "Acme" in contextualize("and when?", sessions.history("s1"))
    result = answer_question(kb, sessions, "and when was it founded?", session_id="s1")
    assert "1998" in result["answer"]


def test_docx_upload_and_delete():
    buf = io.BytesIO()
    d = Document()
    d.add_paragraph("The warranty lasts for two years from the purchase date.")
    d.save(buf)
    kb = KnowledgeBase()
    info = kb.add_document("terms.docx", buf.getvalue())
    assert kb.search("how long is the warranty")[0][0].doc_name == "terms.docx"
    assert kb.delete_document(info["id"]) and kb.search("warranty") == []


def test_document_filter():
    kb = make_kb()
    other = kb.add_document("other.txt", b"The warranty lasts for two years. Batteries are excluded.")
    hits = kb.search("warranty", doc_ids=[other["id"]])
    assert hits and all(c.doc_id == other["id"] for c, _ in hits)


def test_persistence(tmp_path):
    KnowledgeBase(str(tmp_path)).add_document("acme.txt", TXT)
    reloaded = KnowledgeBase(str(tmp_path))
    assert reloaded.list_documents() and reloaded.search("refund")
