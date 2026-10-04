"""Build and save the BM25 index: python -m perl.retrieval [--corpus PATH] [--out DIR]"""

import argparse
import time

from perl.retrieval.bm25 import CORPUS, INDEX_DIR, Retriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(CORPUS))
    parser.add_argument("--out", default=str(INDEX_DIR))
    args = parser.parse_args()

    start = time.time()
    retriever = Retriever.build(args.corpus)
    retriever.save(args.out)
    print(f"indexed {len(retriever.docs)} paragraphs into {args.out} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
