"""
Step 1: read the PDF files and turn them into clean text, page by page.

Parsers (text-only, no OCR):
  - pymupdf_raw   : PyMuPDF text as it is
  - pymupdf_clean : PyMuPDF + remove references + remove noise  (the one we use)
Both read the text layer inside the PDF. No OCR, no computer vision.
"""
import os
import re
import unicodedata

from src import config


def clean_text(raw_text):
    """
    Make the text easier to search:
      0. normalize special characters (ligatures like 'ﬁ' -> 'fi')
      1. join words that were split with a hyphen at the end of a line
         ("English-\\nto-German" stays, but "transla-\\ntion" becomes "translation")
      2. replace every run of spaces / new lines / tabs with one space
    """
    text = raw_text

    # 0) turn special print characters into normal ones, e.g. the ligature "ﬁ" -> "fi"
    text = unicodedata.normalize("NFKC", text)

    # a lowercase letter, a hyphen, a line break, then a lowercase letter -> join them
    text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)

    # all kinds of white space become one normal space
    text = re.sub(r"\s+", " ", text)

    text = text.strip()
    return text


def read_pdf_with_pymupdf(pdf_path):
    """Return a list of raw page texts using PyMuPDF."""
    import pymupdf

    page_texts = []
    document = pymupdf.open(pdf_path)
    for page in document:
        page_texts.append(page.get_text("text"))
    document.close()
    return page_texts


def read_pdf_with_pypdf(pdf_path):
    """Return a list of raw page texts using pypdf."""
    from pypdf import PdfReader

    page_texts = []
    reader = PdfReader(pdf_path)
    for page in reader.pages:
        text = page.extract_text()
        if text is None:
            text = ""
        page_texts.append(text)
    return page_texts


# ---------------------------------------------------------------------------
# Cleaning of the "noise" (used by the "pymupdf_clean" parser)
# ---------------------------------------------------------------------------

# arXiv stamp printed on the side of the first page, e.g. "arXiv:1706.03762v7 [cs.CL] 2 Aug 2023"
ARXIV_STAMP = re.compile(r"arXiv:\d{4}\.\d{4,5}v\d+\s*\[[^\]]*\]\s*\d{1,2}\s+\w{3}\s+\d{4}")

# a line that is only the word References (sometimes with a section number before it)
REFERENCES_HEADING = re.compile(r"\s*(\d+\s+)?(References|REFERENCES|Bibliography)\s*")


def cut_references(raw_pages):
    """
    Remove the reference list: keep everything BEFORE the line "References"
    and drop that line and every page after it.
    (Note: in the Adam paper this also drops the appendix that comes after the references.)
    """
    kept_pages = []
    found = False
    for raw_text in raw_pages:
        if found:
            kept_pages.append("")          # keep the page slot so page numbers stay correct
            continue
        lines = raw_text.split("\n")
        kept_lines = []
        for line in lines:
            if REFERENCES_HEADING.fullmatch(line):
                found = True
                break
            kept_lines.append(line)
        kept_pages.append("\n".join(kept_lines))
    return kept_pages


def find_repeated_lines(raw_pages, min_fraction=0.4, min_length=15):
    """
    Running headers / footers repeat on many pages
    (e.g. "Published as a conference paper at ICLR 2015").
    A line is "repeated" if it appears on at least 40% of the pages.
    Short lines (< 15 characters) are ignored, because math symbols like "t" or "X"
    also appear on many pages and are NOT headers.
    """
    pages_containing = {}
    for raw_text in raw_pages:
        lines_on_this_page = set()
        for line in raw_text.split("\n"):
            line = line.strip()
            if len(line) >= min_length:
                lines_on_this_page.add(line)
        for line in lines_on_this_page:
            if line in pages_containing:
                pages_containing[line] = pages_containing[line] + 1
            else:
                pages_containing[line] = 1

    repeated = set()
    for line in pages_containing:
        if pages_containing[line] >= min_fraction * len(raw_pages):
            repeated.add(line)
    return repeated


def remove_noise_lines(raw_pages):
    """Remove arXiv stamps, page-number lines and repeated headers/footers."""
    repeated = find_repeated_lines(raw_pages)
    cleaned_pages = []
    for raw_text in raw_pages:
        raw_text = ARXIV_STAMP.sub(" ", raw_text)
        kept_lines = []
        for line in raw_text.split("\n"):
            stripped = line.strip()
            if stripped.isdigit():            # a line that is only a page number
                continue
            if stripped in repeated:          # running header / footer
                continue
            kept_lines.append(line)
        cleaned_pages.append("\n".join(kept_lines))
    return cleaned_pages


def parse_paper(paper_name, parser_name):
    """
    Read one paper with one parser.
    Parsers:
        "pymupdf_raw"   : PyMuPDF text, only basic clean_text
        "pymupdf_clean" : PyMuPDF text + remove references + remove noise lines  (our choice)
        "pypdf"         : pypdf text, only basic clean_text
    Returns a list of pages: {"paper": "attention", "page": 1, "text": "..."}
    Page numbers start at 1 (like in a PDF viewer).
    """
    pdf_path = os.path.join(config.PAPERS_DIR, paper_name + ".pdf")

    if parser_name == "pymupdf_raw":
        raw_pages = read_pdf_with_pymupdf(pdf_path)
    elif parser_name == "pymupdf_clean":
        raw_pages = read_pdf_with_pymupdf(pdf_path)
        raw_pages = cut_references(raw_pages)
        raw_pages = remove_noise_lines(raw_pages)
    elif parser_name == "pypdf":
        raw_pages = read_pdf_with_pypdf(pdf_path)
    else:
        raise ValueError("Unknown parser: " + parser_name)

    pages = []
    page_number = 1
    for raw_text in raw_pages:
        text = clean_text(raw_text)
        if text != "":                    # skip pages that became empty (after the references)
            pages.append({"paper": paper_name, "page": page_number, "text": text})
        page_number = page_number + 1
    return pages


def parse_all_papers(parser_name):
    """Parse all 6 papers with one parser and return all their pages in one list."""
    all_pages = []
    for paper_name in config.PAPER_NAMES:
        pages = parse_paper(paper_name, parser_name)
        for page in pages:
            all_pages.append(page)
    return all_pages


if __name__ == "__main__":
    # Quick look: print the first 300 characters of page 1 of every paper, for each parser
    for parser_name in config.PARSERS:
        print("=" * 30, parser_name, "=" * 30)
        for paper_name in config.PAPER_NAMES:
            pages = parse_paper(paper_name, parser_name)
            total_chars = 0
            for page in pages:
                total_chars = total_chars + len(page["text"])
            print(f"{paper_name}: {len(pages)} pages, {total_chars} characters")
            print("   ", pages[0]["text"][:300])
