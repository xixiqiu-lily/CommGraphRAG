import subprocess
from pathlib import Path
import fitz
from pypdf import PdfReader

from comm_graphrag.core.config import get_settings


class PdfParser:
    """PDF parser with MinerU-first strategy and local fallback.

    MinerU command is optional. Configure `.env`:
    MINERU_CMD=mineru -p {input} -o {output}
    The fallback parser is enough for MVP demos with text-based PDFs.
    """

    def __init__(self):
        self.settings = get_settings()

    def parse(self, pdf_path: Path, document_id: str) -> str:
        if self.settings.mineru_cmd:
            mineru_text = self._parse_with_mineru(pdf_path, document_id)
            if mineru_text.strip():
                return mineru_text
        text = self._parse_with_pymupdf(pdf_path)
        if not text.strip():
            text = self._parse_with_pypdf(pdf_path)
        return text

    def _parse_with_mineru(self, pdf_path: Path, document_id: str) -> str:
        out_dir = Path(self.settings.parsed_dir) / document_id
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = self.settings.mineru_cmd.format(input=str(pdf_path), output=str(out_dir))
        try:
            subprocess.run(cmd, shell=True, check=True, timeout=600, capture_output=True, text=True)
        except Exception:
            return ""
        markdown_files = sorted(out_dir.rglob("*.md"))
        text_files = sorted(out_dir.rglob("*.txt"))
        contents = []
        for file in markdown_files + text_files:
            try:
                contents.append(file.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
        return "\n\n".join(contents)

    @staticmethod
    def _parse_with_pymupdf(pdf_path: Path) -> str:
        try:
            doc = fitz.open(pdf_path)
            return "\n".join(page.get_text("text") for page in doc)
        except Exception:
            return ""

    @staticmethod
    def _parse_with_pypdf(pdf_path: Path) -> str:
        try:
            reader = PdfReader(str(pdf_path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            return ""
