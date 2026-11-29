import re


def is_heading(line):
    return len(line.split()) <= 8 and not line.rstrip().endswith((".", ":", "?", "!"))


def split_sections(text):
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    body = lines[1:] if len(lines) > 1 else lines
    sections = []
    heading = None
    for line in body:
        if is_heading(line):
            if heading:
                sections.append(heading)
            heading = line
        else:
            sections.append(f"{heading}: {line}" if heading else line)
            heading = None
    if heading:
        sections.append(heading)
    return sections


def split_long(words, size, overlap):
    pieces = []
    start = 0
    while start < len(words):
        pieces.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return pieces


def last_sentence(text):
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return sentences[-1] if sentences else ""


def chunk_document(document, max_words=120, overlap=25):
    units = []
    for section in split_sections(document["text"]):
        words = section.split()
        units.extend(split_long(words, max_words, overlap) if len(words) > max_words else [section])

    chunks = []
    current = []
    count = 0
    for unit in units:
        size = len(unit.split())
        if current and count + size > max_words:
            chunks.append(" ".join(current))
            carry = last_sentence(current[-1])
            current = [carry] if 0 < len(carry.split()) <= overlap else []
            count = sum(len(u.split()) for u in current)
        current.append(unit)
        count += size
    if current:
        chunks.append(" ".join(current))

    return [
        {
            "id": f"{document['source']}#{i}",
            "source": document["source"],
            "title": document["title"],
            "text": f"{document['title']}. {text}",
        }
        for i, text in enumerate(chunks)
    ]


def chunk_documents(documents, max_words=120, overlap=25):
    chunks = []
    for document in documents:
        chunks.extend(chunk_document(document, max_words, overlap))
    return chunks
