"""
Download the 5 arXiv papers if they are missing (used by the online demo).

Why: the arXiv license does not let us re-publish the PDFs in our GitHub repo,
so the deployed app fetches them from arXiv itself the first time it starts.
deepnets.pdf is CC BY 4.0, so it may live in the repo (with attribution in NOTICE.md).
"""
import os
import urllib.request

from src import config

ARXIV_IDS = {
    "attention": "1706.03762",
    "word2vec": "1301.3781",
    "seq2seq": "1409.3215",
    "distilling": "1503.02531",
    "adam": "1412.6980",
}


def ensure_papers():
    os.makedirs(config.PAPERS_DIR, exist_ok=True)
    for paper_name in ARXIV_IDS:
        path = os.path.join(config.PAPERS_DIR, paper_name + ".pdf")
        if os.path.exists(path):
            continue
        url = "https://arxiv.org/pdf/" + ARXIV_IDS[paper_name]
        print("Downloading", paper_name, "from", url)
        request = urllib.request.Request(url, headers={"User-Agent": "papers-rag-course-project"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        with open(path, "wb") as file:
            file.write(data)


if __name__ == "__main__":
    ensure_papers()
    print("Papers ready in", config.PAPERS_DIR)
