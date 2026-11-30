"""
Step 2: cut the text of each paper into small overlapping pieces (chunks).

Two methods, so we can MEASURE which one is better:

1) "fixed"  : sliding window over words
     words:  w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 ...
     chunk size = 4, overlap = 1 word  ->  step = 4 - 1 = 3
     chunk 1: w1 w2 w3 w4
     chunk 2: w4 w5 w6 w7        (w4 is shared = overlap)
   Simple, but it cuts sentences in the middle.

2) "sentence" : pack WHOLE sentences until the chunk is full
     sentences: S1 (30 words) S2 (40) S3 (50) S4 (20) ...   chunk size = 100
     chunk 1: S1 S2            (70 words; adding S3 would make 120 > 100)
     chunk 2: S2 S3 S4         (overlap = repeat the last sentence(s) of the previous chunk)
   A sentence is never cut, unless one sentence alone is longer than the chunk size.

Size is counted in WORDS. Every chunk remembers its paper and the pages it covers.
"""

# words that end with "." but do NOT end a sentence
ABBREVIATIONS = {"e.g.", "i.e.", "al.", "fig.", "eq.", "vs.", "etc.", "sec.", "tab.", "cf.", "no.", "dr.", "prof."}


def collect_words(pages_of_one_paper):
    """Put all words of a paper in one list, and remember the page of every word."""
    all_words = []
    word_pages = []
    for page in pages_of_one_paper:
        for word in page["text"].split(" "):
            if word == "":
                continue
            all_words.append(word)
            word_pages.append(page["page"])
    return all_words, word_pages


def make_chunk(paper_name, chunk_number, words, pages):
    return {
        "chunk_id": f"{paper_name}_{chunk_number}",
        "paper": paper_name,
        "page": pages[0],              # page where the chunk starts
        "end_page": pages[-1],         # page where the chunk ends
        "text": " ".join(words),
        "num_words": len(words),
    }


# ---------------------------------------------------------------------------
# Method 1: fixed-size sliding window
# ---------------------------------------------------------------------------
def chunk_fixed(pages_of_one_paper, chunk_size, overlap_fraction):
    all_words, word_pages = collect_words(pages_of_one_paper)
    paper_name = pages_of_one_paper[0]["paper"]

    overlap_words = int(round(chunk_size * overlap_fraction))
    step = chunk_size - overlap_words
    if step < 1:
        step = 1

    chunks = []
    start = 0
    chunk_number = 0
    while start < len(all_words):
        end = start + chunk_size
        if end > len(all_words):
            end = len(all_words)
        chunks.append(make_chunk(paper_name, chunk_number, all_words[start:end], word_pages[start:end]))
        chunk_number = chunk_number + 1
        if end == len(all_words):
            break
        start = start + step
    return chunks


# ---------------------------------------------------------------------------
# Method 2: sentence-aware
# ---------------------------------------------------------------------------
def is_sentence_end(word, next_word):
    """
    A word ends a sentence if:
      - it ends with . ! or ?
      - it is not a known abbreviation (e.g. "et al.")
      - the next word starts with a capital letter (or there is no next word)
    """
    if not (word.endswith(".") or word.endswith("!") or word.endswith("?")):
        return False
    if word.lower() in ABBREVIATIONS:
        return False
    if next_word is None:
        return True
    first_char = next_word[0]
    return first_char.isupper()


def split_into_sentences(all_words, word_pages):
    """Returns a list of sentences; each sentence = (list of words, list of pages)."""
    sentences = []
    current_words = []
    current_pages = []
    for index in range(len(all_words)):
        word = all_words[index]
        current_words.append(word)
        current_pages.append(word_pages[index])

        if index + 1 < len(all_words):
            next_word = all_words[index + 1]
        else:
            next_word = None

        if is_sentence_end(word, next_word):
            sentences.append((current_words, current_pages))
            current_words = []
            current_pages = []

    if len(current_words) > 0:                 # last piece without a final "."
        sentences.append((current_words, current_pages))
    return sentences


def cut_long_sentence(sentence, chunk_size):
    """A sentence longer than chunk_size is cut into pieces of chunk_size words (rare)."""
    words, pages = sentence
    pieces = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        pieces.append((words[start:end], pages[start:end]))
        start = end
    return pieces


def chunk_by_sentences(pages_of_one_paper, chunk_size, overlap_fraction):
    all_words, word_pages = collect_words(pages_of_one_paper)
    paper_name = pages_of_one_paper[0]["paper"]
    overlap_words = int(round(chunk_size * overlap_fraction))

    # 1) sentences, with very long ones cut
    sentences = []
    for sentence in split_into_sentences(all_words, word_pages):
        if len(sentence[0]) > chunk_size:
            for piece in cut_long_sentence(sentence, chunk_size):
                sentences.append(piece)
        else:
            sentences.append(sentence)

    # 2) pack sentences into chunks
    chunks = []
    chunk_number = 0
    current = []            # list of sentences in the chunk being built
    current_length = 0

    for sentence in sentences:
        sentence_length = len(sentence[0])

        if current_length + sentence_length > chunk_size and len(current) > 0:
            # the chunk is full -> save it
            words = []
            pages = []
            for s_words, s_pages in current:
                words.extend(s_words)
                pages.extend(s_pages)
            chunks.append(make_chunk(paper_name, chunk_number, words, pages))
            chunk_number = chunk_number + 1

            # overlap: start the next chunk with the last sentence(s) of this one,
            # as long as they fit inside overlap_words
            overlap = []
            overlap_length = 0
            position = len(current) - 1
            while position >= 0:
                previous_length = len(current[position][0])
                if overlap_length + previous_length > overlap_words:
                    break
                overlap.insert(0, current[position])
                overlap_length = overlap_length + previous_length
                position = position - 1

            current = overlap
            current_length = overlap_length

        current.append(sentence)
        current_length = current_length + sentence_length

    if len(current) > 0:
        words = []
        pages = []
        for s_words, s_pages in current:
            words.extend(s_words)
            pages.extend(s_pages)
        chunks.append(make_chunk(paper_name, chunk_number, words, pages))

    return chunks


# ---------------------------------------------------------------------------
def chunk_all_pages(all_pages, chunk_size, overlap_fraction, method="sentence"):
    """
    all_pages: pages of all papers (output of parsing.parse_all_papers).
    Chunks each paper separately, so a chunk never mixes two papers.
    """
    pages_by_paper = {}
    paper_order = []
    for page in all_pages:
        paper_name = page["paper"]
        if paper_name not in pages_by_paper:
            pages_by_paper[paper_name] = []
            paper_order.append(paper_name)
        pages_by_paper[paper_name].append(page)

    all_chunks = []
    for paper_name in paper_order:
        if method == "fixed":
            paper_chunks = chunk_fixed(pages_by_paper[paper_name], chunk_size, overlap_fraction)
        elif method == "sentence":
            paper_chunks = chunk_by_sentences(pages_by_paper[paper_name], chunk_size, overlap_fraction)
        else:
            raise ValueError("Unknown chunking method: " + method)
        for chunk in paper_chunks:
            all_chunks.append(chunk)
    return all_chunks


def page_label(chunk):
    """'page 4' or 'pages 4-5' (used when showing sources)."""
    if chunk["page"] == chunk["end_page"]:
        return f"page {chunk['page']}"
    return f"pages {chunk['page']}-{chunk['end_page']}"
