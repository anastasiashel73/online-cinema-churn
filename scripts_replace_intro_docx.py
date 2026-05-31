from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import shutil
import tempfile
import xml.etree.ElementTree as ET


DOCX_PATH = Path("/Users/masya/ВКР/ВКР.docx")
INTRO_PATH = Path(__file__).parent / "docs" / "vkr_new_intro.md"
BACKUP_PATH = DOCX_PATH.with_name("ВКР_before_intro_rewrite.docx")

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"w": W}
ET.register_namespace("w", W)


def para_text(p):
    return "".join(t.text or "" for t in p.findall(".//w:t", NS)).strip()


def clear_and_set_text(p, text):
    p_pr = p.find("w:pPr", NS)
    for child in list(p):
        if child is not p_pr:
            p.remove(child)
    run = ET.SubElement(p, f"{{{W}}}r")
    t = ET.SubElement(run, f"{{{W}}}t")
    t.text = text


def read_intro_paragraphs():
    lines = INTRO_PATH.read_text(encoding="utf-8").splitlines()
    paragraphs = []
    buf = []
    for line in lines:
        line = line.strip()
        if not line:
            if buf:
                paragraphs.append(" ".join(buf).strip())
                buf = []
            continue
        if line.startswith("# "):
            if buf:
                paragraphs.append(" ".join(buf).strip())
                buf = []
            paragraphs.append(line[2:].strip())
        else:
            buf.append(line)
    if buf:
        paragraphs.append(" ".join(buf).strip())
    return paragraphs


def main():
    if not DOCX_PATH.exists():
        raise FileNotFoundError(DOCX_PATH)
    if not INTRO_PATH.exists():
        raise FileNotFoundError(INTRO_PATH)

    if not BACKUP_PATH.exists():
        shutil.copy2(DOCX_PATH, BACKUP_PATH)

    with ZipFile(DOCX_PATH, "r") as zin:
        document_xml = zin.read("word/document.xml")
        root = ET.fromstring(document_xml)
        body = root.find("w:body", NS)
        children = list(body)
        paragraphs = [c for c in children if c.tag == f"{{{W}}}p"]

        start_para = None
        end_para = None
        for p in paragraphs:
            text = para_text(p)
            if start_para is None and text.startswith("ВВЕДЕНИЕ 1,5"):
                start_para = p
                continue
            if start_para is not None and text == "АНАЛИТИЧЕСКАЯ ЧАСТЬ":
                end_para = p
                break

        if start_para is None or end_para is None:
            raise RuntimeError("Could not find introduction boundaries in DOCX")

        start_idx = children.index(start_para)
        end_idx = children.index(end_para)
        old_block = children[start_idx:end_idx]
        heading_template = old_block[0]
        body_template = old_block[1] if len(old_block) > 1 else old_block[0]

        intro_paragraphs = read_intro_paragraphs()
        new_block = []
        for i, text in enumerate(intro_paragraphs):
            template = heading_template if i == 0 else body_template
            p = deepcopy(template)
            clear_and_set_text(p, text)
            new_block.append(p)

        for item in old_block:
            body.remove(item)
        insert_at = list(body).index(end_para)
        for offset, p in enumerate(new_block):
            body.insert(insert_at + offset, p)

        updated_xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
            tmp_path = Path(tmp.name)

        with ZipFile(tmp_path, "w", ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "word/document.xml":
                    data = updated_xml
                zout.writestr(item, data)

    shutil.move(tmp_path, DOCX_PATH)
    print(f"Updated: {DOCX_PATH}")
    print(f"Backup:  {BACKUP_PATH}")


if __name__ == "__main__":
    main()
