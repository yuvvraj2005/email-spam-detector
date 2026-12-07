import csv
import re
from pathlib import Path
from email import policy
from email.parser import BytesParser
from html import unescape

RAW = Path("data/raw")
OUTPUT = Path("data/processed/emails.csv")


def clean_html(text):
    text = re.sub(
        r"<(script|style).*?</\1>",
        " ",
        text,
        flags=re.I | re.S
    )
    return unescape(re.sub(r"<[^>]+>", " ", text))


def extract_body(message):
    parts = []

    for part in message.walk():
        if part.get_content_disposition() == "attachment":
            continue

        if part.get_content_type() not in ("text/plain", "text/html"):
            continue

        try:
            content = str(part.get_content())
            if part.get_content_type() == "text/html":
                content = clean_html(content)
            parts.append(content)
        except Exception:
            continue

    return "\n".join(parts)


def load_folder(folder, label):
    records = []

    if not folder.exists():
        raise FileNotFoundError(f"Missing folder: {folder}")

    for path in folder.rglob("*"):
        if not path.is_file() or path.name in ("cmds", "README"):
            continue

        try:
            with path.open("rb") as f:
                msg = BytesParser(policy=policy.default).parse(f)

            subject = str(msg.get("subject", ""))
            body = extract_body(msg)
            text = re.sub(r"\s+", " ", f"{subject}\n{body}").strip()

            if len(text) >= 10:
                records.append({"text": text, "label": label})

        except Exception as exc:
            print(f"Skipped {path.name}: {exc}")

    return records


def main():
    ham = load_folder(RAW / "easy_ham", "ham")
    spam = load_folder(RAW / "spam_2", "spam")
    records = ham + spam

    if not records:
        raise RuntimeError("No emails extracted. Check the dataset folders.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(records)

    print("\nDataset preparation successful")
    print(f"Ham emails : {len(ham)}")
    print(f"Spam emails: {len(spam)}")
    print(f"Total      : {len(records)}")
    print(f"Saved      : {OUTPUT}")


if __name__ == "__main__":
    main()
