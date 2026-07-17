"""Generate docs/source/feature-of-week.md for the current ISO week.

The selected feature is stable for the full week (seeded by year+week).
Run this script once per week (or on each docs build) to refresh the page.
"""

import inspect
import json
import random
import re
import sys
import textwrap
from datetime import date
from pathlib import Path

from numpydoc.docscrape import ClassDoc, FunctionDoc

import esda

OUTPUT = Path(__file__).parent.parent / "docs" / "source" / "feature-of-week.md"
NOTEBOOKS_DIR = Path(__file__).parent.parent / "docs" / "source" / "user-guide"


def _collect_features():
    return [
        (name, obj)
        for name, obj in inspect.getmembers(esda)
        if (inspect.isclass(obj) or inspect.isfunction(obj))
        and not name.startswith("_")
        and getattr(obj, "__module__", "").startswith("esda.")
    ]


def _pick(features, year, week):
    rng = random.Random(f"{year}-W{week:02d}")
    return rng.choice(features)


def _signature(name, obj):
    try:
        sig = inspect.signature(obj)
        return f"{name}{sig}"
    except (ValueError, TypeError):
        return name


def _render_params(params):
    if not params:
        return ""
    lines = ["## Parameters\n"]
    for p in params:
        pname = p.name.strip()
        ptype = p.type.strip() if p.type else ""
        desc = " ".join(p.desc).strip()
        header = f"**`{pname}`**" + (f" : *{ptype}*" if ptype else "")
        lines.append(f"- {header}  \n  {desc}")
    return "\n".join(lines) + "\n"


def _render_attributes(attrs):
    if not attrs:
        return ""
    lines = ["## Attributes\n"]
    for a in attrs:
        aname = a.name.strip()
        atype = a.type.strip() if a.type else ""
        desc = " ".join(a.desc).strip()
        header = f"**`{aname}`**" + (f" : *{atype}*" if atype else "")
        lines.append(f"- {header}  \n  {desc}")
    return "\n".join(lines) + "\n"


def _render_examples(examples):
    if not examples:
        return ""
    body = "\n".join(examples)
    return f"## Examples\n\n```python\n{body}\n```\n"


def _notebook_title(nb_path):
    nb = json.loads(nb_path.read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "markdown":
            for line in "".join(cell["source"]).splitlines():
                if line.startswith("#"):
                    return line.lstrip("#").strip().rstrip("#").strip()
    return nb_path.stem.replace("_", " ").title()


def _find_notebooks(name):
    """Return list of (title, doc-path) for notebooks that use `name`."""
    patterns = [
        rf"from esda.*import.*\b{re.escape(name)}\b",
        rf"esda\.{re.escape(name)}\b",
        rf"\b{re.escape(name)}\(",
    ]
    matches = []
    for nb_path in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
        nb = json.loads(nb_path.read_text())
        for cell in nb["cells"]:
            src = "".join(cell["source"])
            if any(re.search(p, src) for p in patterns):
                title = _notebook_title(nb_path)
                matches.append((title, f"user-guide/{nb_path.stem}"))
                break
    return matches


def _render_notebooks(name, notebooks):
    if not notebooks:
        return ""
    links = "\n".join(f"- [{title}]({path})" for title, path in notebooks)
    return f"## User Guide\n\nThe following notebooks demonstrate `{name}`:\n\n{links}\n"


def _render_section(title, lines):
    if not lines:
        return ""
    body = textwrap.dedent("\n".join(lines)).strip()
    return f"## {title}\n\n{body}\n"


def generate(year=None, week=None):
    today = date.today()
    iso = today.isocalendar()
    year = year or iso[0]
    week = week or iso[1]

    features = _collect_features()
    name, obj = _pick(features, year, week)

    is_class = inspect.isclass(obj)
    doc = ClassDoc(obj) if is_class else FunctionDoc(obj)

    summary = " ".join(doc["Summary"]).strip()
    extended = "\n".join(doc["Extended Summary"]).strip()
    notes = _render_section("Notes", doc["Notes"])
    references = _render_section("References", doc["References"])
    params = _render_params(doc["Parameters"])
    attrs = _render_attributes(doc["Attributes"]) if is_class else ""
    examples = _render_examples(doc["Examples"])
    notebooks = _render_notebooks(name, _find_notebooks(name))
    sig = _signature(name, obj)
    kind = "Class" if is_class else "Function"
    module = obj.__module__

    md = f"""\
# Feature of the Week: `{name}`

*Week {week}, {year} — auto-generated; do not edit by hand.*

Each week a randomly selected class or function from `esda` is highlighted here.
The goal is to surface corners of the package that are easy to overlook, and to
help users discover functionality they might not find through the main user guide.

---

**{kind}** from `{module}`

{summary}

```python
{sig}
```

{extended}

{notebooks}
{params}
{attrs}
{notes}
{references}
{examples}
"""

    OUTPUT.write_text(md.strip() + "\n")
    print(f"Written: {OUTPUT}  ({name}, week {week} of {year})")


if __name__ == "__main__":
    year = int(sys.argv[1]) if len(sys.argv) > 1 else None
    week = int(sys.argv[2]) if len(sys.argv) > 2 else None
    generate(year, week)
