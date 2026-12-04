"""Document loading and chunking for the clinical corpus.

* ``data/guidelines/*.md``  – clinical practice guideline summaries (synthetic, educational)
* ``data/ehr/*.json``       – synthetic de-identified EHR discharge/visit summaries

In AWS mode the same chunks are written as ``.txt`` + ``.metadata.json``
sidecars to S3 so that the Bedrock Knowledge Base data source picks up the
``patient_id`` / ``doc_type`` metadata used for filtered retrieval.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from healthcare_agents.config import get_settings


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


def _split_markdown(md: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (doc title, [(section heading, body)])."""
    title_match = re.search(r"^#\s+(.+)$", md, re.M)
    title = title_match.group(1).strip() if title_match else "Untitled"
    sections: list[tuple[str, str]] = []
    for block in re.split(r"^##\s+", md, flags=re.M)[1:]:
        heading, _, body = block.partition("\n")
        sections.append((heading.strip(), body.strip()))
    if not sections:
        sections.append((title, md))
    return title, sections


def chunk_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    """Paragraph-aware chunking with character overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paras:
        if len(buf) + len(p) + 1 <= max_chars:
            buf = f"{buf}\n{p}".strip()
            continue
        if buf:
            chunks.append(buf)
            buf = buf[-overlap:] + "\n" + p if overlap else p
        else:
            buf = p
        while len(buf) > max_chars:
            chunks.append(buf[:max_chars])
            buf = buf[max_chars - overlap:]
    if buf:
        chunks.append(buf)
    return chunks


def load_guidelines(directory: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        title, sections = _split_markdown(path.read_text(encoding="utf-8"))
        for s_idx, (heading, body) in enumerate(sections):
            for c_idx, piece in enumerate(chunk_text(body)):
                chunks.append(Chunk(
                    chunk_id=f"{path.stem}#{s_idx}.{c_idx}",
                    doc_id=path.stem,
                    title=f"{title} — {heading}",
                    text=f"{heading}: {piece}",
                    metadata={"doc_type": "guideline", "source": path.name},
                ))
    return chunks


def load_ehr_summaries(directory: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        pid = rec["patient_id"]
        body = "\n\n".join(f"{k.replace('_', ' ').title()}: {v if isinstance(v, str) else ', '.join(v)}"
                           for k, v in rec.items() if k not in {"patient_id", "encounter_date"})
        for c_idx, piece in enumerate(chunk_text(body)):
            chunks.append(Chunk(
                chunk_id=f"{pid}#{c_idx}",
                doc_id=pid,
                title=f"EHR summary {pid} ({rec.get('encounter_date', 'n/a')})",
                text=piece,
                metadata={"doc_type": "ehr_summary", "patient_id": pid, "source": path.name},
            ))
    return chunks


def load_corpus(data_dir: Path | None = None) -> list[Chunk]:
    data_dir = data_dir or get_settings().data_dir
    return load_guidelines(data_dir / "guidelines") + load_ehr_summaries(data_dir / "ehr")


def export_for_bedrock_kb(chunks: list[Chunk], out_dir: Path) -> int:
    """Write chunks + metadata sidecars in the layout Bedrock Knowledge Bases expects."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in chunks:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", c.chunk_id)
        (out_dir / f"{safe}.txt").write_text(f"{c.title}\n\n{c.text}", encoding="utf-8")
        (out_dir / f"{safe}.txt.metadata.json").write_text(
            json.dumps({"metadataAttributes": {**c.metadata, "title": c.title}}), encoding="utf-8")
    return len(chunks)


def main() -> None:  # pragma: no cover - CLI
    parser = argparse.ArgumentParser(description="Chunk the clinical corpus and export it for Bedrock KB")
    parser.add_argument("--out", type=Path, default=get_settings().artifacts_dir / "kb_export")
    parser.add_argument("--upload-bucket", help="S3 bucket to upload the export to (AWS mode)")
    parser.add_argument("--prefix", default="kb/")
    args = parser.parse_args()

    chunks = load_corpus()
    n = export_for_bedrock_kb(chunks, args.out)
    print(f"Exported {n} chunks to {args.out}")
    print(json.dumps([asdict(c) for c in chunks[:2]], indent=2)[:800])

    if args.upload_bucket:
        import boto3

        s3 = boto3.client("s3")
        for f in args.out.iterdir():
            s3.upload_file(str(f), args.upload_bucket, f"{args.prefix}{f.name}",
                           ExtraArgs={"ServerSideEncryption": "aws:kms"})
        print(f"Uploaded to s3://{args.upload_bucket}/{args.prefix} — now run StartIngestionJob")


if __name__ == "__main__":  # pragma: no cover
    main()
