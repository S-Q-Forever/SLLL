"""Stream bounded prefixes of official monolingual Wikipedia fastText vectors.

No corpus, bilingual dictionary, aligned vectors, benchmark, or GPU is used.
Each language has a 600-second wall-clock budget and a 150 MiB body limit.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent
PAGE = "https://fasttext.cc/docs/en/pretrained-vectors.html"
LICENSE = "https://creativecommons.org/licenses/by-sa/3.0/"
ROWS, DIMENSIONS = 50000, 300
BYTE_LIMIT = 150 * 1024 * 1024


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def download(language):
    url = f"https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.{language}.vec"
    destination = ROOT / f"wiki.{language}.top50000.vec"
    partial = ROOT / f"wiki.{language}.top50000.vec.partial"
    metadata_path = ROOT / f"wiki.{language}.top50000.provenance.json"
    if any(path.exists() for path in (destination, partial, metadata_path)):
        raise FileExistsError(f"Existing artifact for {language}; refusing to replace it")
    started, created = time.monotonic(), utc_now()
    deadline = started + 600
    metadata = {"condition": "external_monolingual_pretraining; distinct from same50k training",
                "language": language, "official_page": PAGE, "official_url": url,
                "license": {"name": "CC BY-SA 3.0", "url": LICENSE, "verified_source": PAGE},
                "training": "Official per-language Wikipedia fastText 300-dimensional skip-gram vectors; not the aligned-vector release",
                "attribution": "Bojanowski, Grave, Joulin and Mikolov (2017), Enriching Word Vectors with Subword Information, TACL 5:135-146",
                "selection": "first 50,000 vector rows in source order (officially descending word frequency); no benchmark-dependent selection",
                "modification": "header rewritten to 50000 300; selected vector-row bytes preserved exactly",
                "started_utc": created, "wall_limit_seconds": 600, "body_byte_limit": BYTE_LIMIT,
                "cross_language_training_or_dictionary_used": False, "benchmark_read": False,
                "rows_written": 0, "received_body_bytes": 0, "status": "incomplete"}
    source_digest, local_digest = hashlib.sha256(), hashlib.sha256()
    words, buffer, header, row_count, next_progress = set(), b"", None, 0, 10000
    request = urllib.request.Request(url, headers={"User-Agent": "Codex-research/1.0",
        "Range": f"bytes=0-{BYTE_LIMIT - 1}", "Accept-Encoding": "identity"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response, partial.open("xb") as output:
            metadata.update(http_status=response.status, response_url=response.url,
                            response_headers=dict(response.headers), etag=response.headers.get("ETag"),
                            last_modified=response.headers.get("Last-Modified"),
                            content_range=response.headers.get("Content-Range"))
            while row_count < ROWS:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Per-language 600-second budget exhausted")
                # read1 performs at most one buffered socket read, so this timeout
                # applies to the remaining wall budget, including slow responses.
                response.fp.raw._sock.settimeout(min(20.0, remaining))
                chunk = response.read1(min(65536, BYTE_LIMIT - metadata["received_body_bytes"]))
                if not chunk:
                    raise EOFError("Source/range ended before 50,000 complete vectors")
                metadata["received_body_bytes"] += len(chunk)
                buffer += chunk
                lines = buffer.split(b"\n")
                buffer = lines.pop()
                for line in lines:
                    raw = line + b"\n"
                    if header is None:
                        header = line.decode("ascii").strip()
                        total_rows, dimensions = map(int, header.split())
                        if dimensions != DIMENSIONS or total_rows < ROWS:
                            raise ValueError(f"Unexpected source header: {header}")
                        metadata.update(source_header=header, source_rows=total_rows, dimensions=dimensions)
                        source_digest.update(raw)
                        local_header = f"{ROWS} {DIMENSIONS}\n".encode("ascii")
                        output.write(local_header)
                        local_digest.update(local_header)
                        continue
                    word_bytes, vector_bytes = line.split(b" ", 1)
                    word = word_bytes.decode("utf-8")
                    vector = np.fromstring(vector_bytes.decode("ascii"), sep=" ", dtype=np.float32)
                    if not word or word in words or len(vector) != DIMENSIONS or not np.isfinite(vector).all():
                        raise ValueError(f"Invalid/duplicate vector row {row_count + 1}")
                    words.add(word)
                    output.write(raw)
                    source_digest.update(raw)
                    local_digest.update(raw)
                    row_count += 1
                    metadata["rows_written"] = row_count
                    if row_count >= next_progress:
                        print(json.dumps({"language": language, "rows": row_count,
                                          "seconds": round(time.monotonic() - started, 2)}), flush=True)
                        next_progress += 10000
                    if row_count == ROWS:
                        break
            output.flush()
            os.fsync(output.fileno())
        if time.monotonic() > deadline:
            raise TimeoutError("Per-language deadline exceeded")
        os.replace(partial, destination)
        metadata.update(status="complete", path=str(destination), bytes=destination.stat().st_size,
                        sha256=local_digest.hexdigest(), selected_source_prefix_sha256=source_digest.hexdigest(),
                        unique_words=len(words), completed_utc=utc_now())
    except Exception as exc:
        metadata.update(error=repr(exc), failed_utc=utc_now())
        if partial.exists():
            # This path was exclusively created by this invocation, under ROOT.
            partial.unlink()
    finally:
        metadata["elapsed_seconds"] = round(time.monotonic() - started, 3)
        with metadata_path.open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, ensure_ascii=False, indent=2)
        print(json.dumps({"language": language, "status": metadata["status"], "rows": row_count,
                          "seconds": metadata["elapsed_seconds"], "error": metadata.get("error")}), flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=("en", "de", "both"), default="both")
    args = parser.parse_args()
    languages = ("en", "de") if args.language == "both" else (args.language,)
    with ThreadPoolExecutor(max_workers=len(languages)) as pool:
        results = list(pool.map(download, languages))
    if any(result["status"] != "complete" for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
