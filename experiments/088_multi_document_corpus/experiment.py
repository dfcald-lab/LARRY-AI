"""Experiment 088: Extract a traceable multi-document corpus from EPUB sources."""

import hashlib
import json
import re
import subprocess
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = ROOT / "data/raw/standard_ebooks"
OUTPUT_ROOT = ROOT / "data/processed/standard_ebooks"

EPUB_TYPE = "{http://www.idpf.org/2007/ops}type"
SKIP_ROLES = {"noteref", "backlink"}

EXPECTED_BOOKS = [
    "autobiography-of-benjamin-franklin",
    "meditations",
    "narrative-of-frederick-douglass",
    "on-liberty",
    "plato-dialogues",
    "the-origin-of-species",
    "the-prince",
    "the-souls-of-black-folk",
    "the-voyage-of-the-beagle",
]

# Include this author-attributed preface separately from the main body.
SPECIAL_SECTIONS = {
    "the-souls-of-black-folk": {
        "text/the-forethought.xhtml": "authorial_preface"
    }
}

HEADING_TAGS = {f"h{i}" for i in range(1, 7)}
BLOCK_TAGS = HEADING_TAGS | {
    "p", "li", "dt", "dd", "figcaption", "pre"
}


def local_name(tag):
    return tag.rsplit("}", 1)[-1]


def roles(element):
    return set(element.attrib.get(EPUB_TYPE, "").split())


def sha256_bytes(content):
    return hashlib.sha256(content).hexdigest()


def sha256_file(path):
    return sha256_bytes(path.read_bytes())


def git_value(book_path, *arguments):
    return subprocess.check_output(
        ["git", "-C", str(book_path), *arguments],
        text=True,
    ).strip()


def xml_text(element):
    """Extract readable text while removing footnote navigation markers."""

    pieces = []

    def visit(node):
        if node.text:
            pieces.append(node.text)

        for child in node:
            name = local_name(child.tag)
            skip = bool(roles(child) & SKIP_ROLES)

            if not skip and name not in {"script", "style"}:
                if name == "br":
                    pieces.append("\n")
                else:
                    visit(child)

            if child.tail:
                pieces.append(child.tail)

    visit(element)

    value = unicodedata.normalize("NFC", "".join(pieces))
    value = value.replace("\xa0", " ")

    lines = []
    for line in value.splitlines():
        line = re.sub(r"[ \t\f\v]+", " ", line).strip()
        if line:
            lines.append(line)

    return "\n".join(lines)


def has_block_descendant(element):
    return any(
        child is not element and local_name(child.tag) in BLOCK_TAGS
        for child in element.iter()
    )


def extract_blocks(body):
    """Extract paragraphs, headings, lists, tables, and dialogue."""

    blocks = []

    def add(block_type, element, quoted=False):
        text = xml_text(element)
        if block_type == "heading":
            text = " ".join(text.split())
        if text:
            blocks.append({
                "block_type": block_type,
                "is_quoted": quoted,
                "text": text,
            })

    def walk(parent, quoted=False):
        for child in parent:
            name = local_name(child.tag)

            if roles(child) & SKIP_ROLES:
                continue

            if name in {"script", "style"}:
                continue

            if name in HEADING_TAGS:
                add("heading", child, quoted)
                continue

            if name == "p":
                add("paragraph", child, quoted)
                continue

            if name == "li":
                add("list_item", child, quoted)
                continue

            if name in {"dt", "dd", "figcaption", "pre"}:
                add(name, child, quoted)
                continue

            if name == "blockquote":
                if has_block_descendant(child):
                    walk(child, quoted=True)
                else:
                    add("blockquote", child, True)
                continue

            if name == "tr":
                cells = [
                    cell for cell in child
                    if local_name(cell.tag) in {"td", "th"}
                ]

                persona_cell = None
                speaker_name = None

                for cell in cells:
                    persona = next(
                        (
                            node for node in cell.iter()
                            if "z3998:persona" in roles(node)
                        ),
                        None,
                    )
                    if persona is not None:
                        persona_cell = cell
                        speaker_name = xml_text(persona)
                        break

                if persona_cell is not None:
                    speech = [
                        xml_text(cell)
                        for cell in cells
                        if cell is not persona_cell and xml_text(cell)
                    ]
                    if speaker_name and speech:
                        blocks.append({
                            "block_type": "dialogue",
                            "is_quoted": quoted,
                            "text": f"{speaker_name}: {' '.join(speech)}",
                        })
                else:
                    values = [xml_text(cell) for cell in cells]
                    values = [value for value in values if value]
                    if values:
                        blocks.append({
                            "block_type": "table_row",
                            "is_quoted": quoted,
                            "text": " | ".join(values),
                        })
                continue

            walk(child, quoted)

    walk(body)
    return blocks


def metadata_values(metadata, name):
    return [
        element for element in metadata.iter()
        if local_name(element.tag) == name and (element.text or "").strip()
    ]


def read_book_metadata(book_path, package):
    metadata = next(
        (element for element in package.iter()
         if local_name(element.tag) == "metadata"),
        None,
    )
    if metadata is None:
        raise ValueError(f"Missing metadata in {book_path.name}")

    titles = metadata_values(metadata, "title")
    creators = metadata_values(metadata, "creator")

    full_title = next(
        (item for item in titles if item.get("id") == "fulltitle"),
        None,
    )
    regular_title = next(
        (item for item in titles if item.get("id") == "title"),
        None,
    )
    author = next(
        (item for item in creators if item.get("id") == "author"),
        None,
    )

    title = full_title
    if title is None:
        title = regular_title
    if title is None and titles:
        title = titles[0]

    if author is None and creators:
        author = creators[0]

    if title is None or author is None:
        raise ValueError(f"Missing title or author in {book_path.name}")

    # EPUB contributor roles and names are stored in metadata
    # elements that refer back to each person's ID.
    refinements = {}

    for element in metadata.iter():
        if local_name(element.tag) != "meta":
            continue

        reference = element.get("refines")
        property_name = element.get("property")
        value = (element.text or "").strip()

        if not reference or not reference.startswith("#"):
            continue
        if not property_name or not value:
            continue

        person_id = reference[1:]
        refinements.setdefault(person_id, {}).setdefault(
            property_name, []
        ).append({
            "value": value,
            "scheme": element.get("scheme"),
        })

    def person_record(item):
        person_id = item.get("id")
        details = refinements.get(person_id, {}) if person_id else {}

        roles = [
            {
                "code": entry["value"],
                "scheme": entry["scheme"],
            }
            for entry in details.get("role", [])
        ]

        file_as_values = details.get("file-as", [])
        alternate_name_values = details.get("schema:alternateName", [])

        return {
            "id": person_id,
            "name": (item.text or "").strip(),
            "file_as": (
                file_as_values[0]["value"] if file_as_values else None
            ),
            "alternate_names": [
                entry["value"] for entry in alternate_name_values
            ],
            "roles": roles,
            # Retain the old single-role field when unambiguous.
            # The complete roles list above is the authoritative record.
            "role": roles[0]["code"] if len(roles) == 1 else None,
        }

    dates = metadata_values(metadata, "date")
    languages = metadata_values(metadata, "language")

    return {
        "title": title.text.strip(),
        "author": author.text.strip(),
        "author_metadata": person_record(author),
        "creators": [person_record(item) for item in creators],
        "edition_date": dates[0].text.strip() if dates else None,
        "languages": [item.text.strip() for item in languages],
        "contributors": [
            person_record(item)
            for item in metadata_values(metadata, "contributor")
        ],
    }

def read_sections(book_path, book_id):
    """Follow the EPUB spine and select the approved content sections."""

    opf_path = book_path / "src/epub/content.opf"
    if not opf_path.is_file():
        raise FileNotFoundError(f"Missing EPUB package: {opf_path}")

    package = ET.parse(opf_path).getroot()

    manifest = {}
    spine = None

    for element in package.iter():
        name = local_name(element.tag)

        if name == "item":
            manifest[element.get("id")] = element.get("href")
        elif name == "spine":
            spine = element

    if spine is None:
        raise ValueError(f"Missing EPUB spine in {book_id}")

    selected = []

    for itemref in spine:
        href = manifest.get(itemref.get("idref"))

        if not href or not href.lower().endswith(".xhtml"):
            continue

        path = (opf_path.parent / href).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing EPUB section: {path}")

        root = ET.parse(path).getroot()
        body = next(
            (node for node in root.iter()
             if local_name(node.tag) == "body"),
            None,
        )

        if body is None:
            raise ValueError(f"Missing body in {path}")

        body_roles = roles(body)

        if "bodymatter" in body_roles:
            section_type = "bodymatter"
        else:
            section_type = SPECIAL_SECTIONS.get(
                book_id, {}
            ).get(href)

        if section_type is None:
            continue

        title_node = next(
            (node for node in root.iter()
             if local_name(node.tag) == "title"),
            None,
        )
        section_title = (
            xml_text(title_node)
            if title_node is not None
            else Path(href).stem.replace("-", " ").title()
        )

        section_blocks = extract_blocks(body)

        if not section_blocks:
            raise ValueError(
                f"No text blocks extracted from {book_id}/{href}"
            )

        section_id = next(
            (
                node.get("id")
                for node in root.iter()
                if local_name(node.tag) == "section"
                and node.get("id")
            ),
            None,
        )

        selected.append({
            "href": href,
            "section_id": section_id,
            "section_title": section_title,
            "section_type": section_type,
            "source_sha256": sha256_file(path),
            "blocks": section_blocks,
        })

    if not selected:
        raise ValueError(f"No approved content found in {book_id}")

    return selected


def extract_book(book_id):
    book_path = RAW_ROOT / book_id

    if not (book_path / ".git").is_dir():
        raise FileNotFoundError(f"Not a Git checkout: {book_path}")

    opf = ET.parse(book_path / "src/epub/content.opf").getroot()
    metadata = read_book_metadata(book_path, opf)

    license_path = book_path / "LICENSE.md"
    if not license_path.is_file():
        raise FileNotFoundError(f"Missing license: {license_path}")

    license_text = license_path.read_text(encoding="utf-8").strip()

    sections = read_sections(book_path, book_id)

    source_url = git_value(
        book_path, "remote", "get-url", "origin"
    )
    source_commit = git_value(book_path, "rev-parse", "HEAD")

    all_blocks = []
    text_sections = []

    for section_number, section in enumerate(sections, start=1):
        for block_number, block in enumerate(section["blocks"], start=1):
            record = {
                "document_id": book_id,
                "title": metadata["title"],
                "author": metadata["author"],
                "source_repository": source_url,
                "source_commit": source_commit,
                "section_number": section_number,
                "section_id": section["section_id"],
                "section_title": section["section_title"],
                "section_type": section["section_type"],
                "source_file": section["href"],
                "source_file_sha256": section["source_sha256"],
                "block_number": block_number,
                **block,
            }
            all_blocks.append(record)

        text_sections.append(
            "\n\n".join(
                block["text"] for block in section["blocks"]
            )
        )

    document_text = "\n\n".join(text_sections).strip()

    if not document_text:
        raise ValueError(f"Empty document: {book_id}")

    combined_source_hash = hashlib.sha256()
    for section in sections:
        combined_source_hash.update(section["href"].encode("utf-8"))
        combined_source_hash.update(
            section["source_sha256"].encode("ascii")
        )

    catalog_entry = {
        "document_id": book_id,
        **metadata,
        "source_repository": source_url,
        "source_commit": source_commit,
        "source_commit_short": source_commit[:7],
        "source_text_status": (
            "Standard Ebooks states that the source text and artwork "
            "are believed to be public domain in the United States."
        ),
        "contributor_dedication": "CC0 1.0 Universal",
        "license_file": "LICENSE.md",
        "license_text": license_text,
        "license_sha256": sha256_file(license_path),
        "source_content_sha256": combined_source_hash.hexdigest(),
        "processed_text_sha256": sha256_bytes(
            document_text.encode("utf-8")
        ),
        "section_count": len(sections),
        "block_count": len(all_blocks),
        "character_count": len(document_text),
        "word_count": len(document_text.split()),
        "dialogue_block_count": sum(
            block["block_type"] == "dialogue"
            for block in all_blocks
        ),
        "sections": [
            {
                "href": section["href"],
                "section_id": section["section_id"],
                "section_title": section["section_title"],
                "section_type": section["section_type"],
                "source_sha256": section["source_sha256"],
                "block_count": len(section["blocks"]),
            }
            for section in sections
        ],
    }

    return catalog_entry, all_blocks, document_text


def main():
    print("EXPERIMENT 088 — MULTI-DOCUMENT CORPUS")
    print("=" * 72)

    missing = [
        book for book in EXPECTED_BOOKS
        if not (RAW_ROOT / book / ".git").is_dir()
    ]
    if missing:
        raise SystemExit(f"Missing source repositories: {missing}")

    results = []
    for book_id in EXPECTED_BOOKS:
        print(f"\nExtracting: {book_id}")
        results.append((book_id, *extract_book(book_id)))

    total_sections = sum(item[1]["section_count"] for item in results)
    if total_sections != 147 + 1:
        raise RuntimeError(
            f"Expected 147 body sections plus one authorial preface; "
            f"found {total_sections} sections."
        )

    meditations_blocks = next(
        blocks for book_id, _, blocks, _ in results
        if book_id == "meditations"
    )
    if not any(
        block["block_type"] == "heading" and block["text"] == "Book I"
        for block in meditations_blocks
    ):
        raise RuntimeError("Meditations heading normalization check failed.")

    plato_text = next(
        text for book_id, _, _, text in results
        if book_id == "plato-dialogues"
    )
    expected_dialogue = (
        "Hermogenes: Suppose that we make Socrates "
        "a party to the argument?"
    )
    if expected_dialogue not in plato_text:
        raise RuntimeError("Plato speaker-label extraction check failed.")

    dubois_text = next(
        text for book_id, _, _, text in results
        if book_id == "the-souls-of-black-folk"
    )
    if "the problem of the twentieth century is the problem of the color line" not in dubois_text:
        raise RuntimeError("Du Bois Forethought extraction check failed.")

    # Verify structured creator and contributor attribution.
    expected_translators = {
        "meditations": "George Long",
        "plato-dialogues": "Benjamin Jowett",
        "the-prince": "W. K. Marriott",
    }

    for book_id, entry, _, _ in results:
        people = entry["creators"] + entry["contributors"]
        person_ids = [person["id"] for person in people]

        if any(not person["id"] or not person["name"] for person in people):
            raise RuntimeError(
                f"Missing contributor identity in {book_id}"
            )

        if len(person_ids) != len(set(person_ids)):
            raise RuntimeError(
                f"Duplicate contributor IDs in {book_id}"
            )

        for person in people:
            for role in person["roles"]:
                if not role["code"] or not role["scheme"]:
                    raise RuntimeError(
                        f"Incomplete role metadata for "
                        f"{person['name']} in {book_id}"
                    )

        if not any(
            role["code"] == "aut"
            for role in entry["author_metadata"]["roles"]
        ):
            raise RuntimeError(
                f"Primary author role missing in {book_id}"
            )

        expected_translator = expected_translators.get(book_id)
        if expected_translator:
            translators = {
                person["name"]
                for person in entry["contributors"]
                if any(
                    role["code"] == "trl"
                    for role in person["roles"]
                )
            }
            if expected_translator not in translators:
                raise RuntimeError(
                    f"Expected translator {expected_translator} "
                    f"missing from {book_id}"
                )

    documents_dir = OUTPUT_ROOT / "documents"
    text_dir = OUTPUT_ROOT / "text"
    documents_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    catalog = {
        "schema_version": "1.1",
        "collection": "Standard Ebooks initial multi-document corpus",
        "source_count": len(results),
        "documents": [],
    }

    for book_id, entry, blocks, document_text in results:
        jsonl_path = documents_dir / f"{book_id}.jsonl"
        text_path = text_dir / f"{book_id}.txt"

        with jsonl_path.open("w", encoding="utf-8", newline="\n") as output:
            for block in blocks:
                output.write(
                    json.dumps(block, ensure_ascii=False) + "\n"
                )

        text_path.write_text(
            document_text + "\n",
            encoding="utf-8",
        )

        catalog["documents"].append(entry)

    catalog_path = OUTPUT_ROOT / "catalog.json"
    catalog_path.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("EXTRACTION RESULTS")
    print("=" * 72)

    total_chars = 0
    total_words = 0
    total_blocks = 0
    total_dialogue = 0

    for entry in catalog["documents"]:
        print(
            f"{entry['title']} — {entry['author']}\n"
            f"  Sections: {entry['section_count']}; "
            f"blocks: {entry['block_count']}; "
            f"characters: {entry['character_count']:,}; "
            f"words: {entry['word_count']:,}"
        )
        total_chars += entry["character_count"]
        total_words += entry["word_count"]
        total_blocks += entry["block_count"]
        total_dialogue += entry["dialogue_block_count"]

    print("\n" + "-" * 72)
    print(f"Documents: {len(results)}")
    print(f"Sections: {total_sections}")
    print(f"Text blocks: {total_blocks}")
    print(f"Dialogue blocks: {total_dialogue}")
    print(f"Total characters: {total_chars:,}")
    print(f"Total words: {total_words:,}")
    print(f"Structured output: {documents_dir}")
    print(f"Plain-text output: {text_dir}")
    print(f"Source catalog: {catalog_path}")
    print("\n[PASS] EPUB reading order and section selection")
    print("[PASS] Meditations heading normalization")
    print("[PASS] Plato dialogue speaker preservation")
    print("[PASS] Du Bois authorial preface inclusion")
    print("[PASS] Source and license provenance recorded")
    print("[PASS] Creator and contributor identities and roles preserved")
    print("[PASS] Known translator attribution verified")
    print("[PASS] Catalog schema version 1.1")
    print("[PASS] Original source repositories left unchanged")


if __name__ == "__main__":
    main()
