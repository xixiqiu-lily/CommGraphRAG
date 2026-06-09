from dataclasses import dataclass


@dataclass
class TextChunk:
    chunk_id: str
    document_id: str
    filename: str
    text: str
    chunk_index: int


class TextChunker:
    def __init__(self, chunk_size: int = 900, overlap: int = 150):
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, document_id: str, filename: str, text: str) -> list[TextChunk]:
        clean = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        chunks: list[TextChunk] = []
        start = 0
        index = 0
        while start < len(clean):
            end = min(start + self.chunk_size, len(clean))
            piece = clean[start:end].strip()
            if piece:
                chunks.append(
                    TextChunk(
                        chunk_id=f"{document_id}_chunk_{index:05d}",
                        document_id=document_id,
                        filename=filename,
                        text=piece,
                        chunk_index=index,
                    )
                )
                index += 1
            if end == len(clean):
                break
            start = end - self.overlap
        return chunks
