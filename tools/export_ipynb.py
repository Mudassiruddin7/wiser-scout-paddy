"""Turn each marimo notebook, plus the results of its last molab run, into a Jupyter notebook (.ipynb) with the outputs
saved inside it, so GitHub shows the run the way Colab does: code, then its figures and tables underneath.

    python tools/export_ipynb.py                 # every notebook; writes ipynb/<name>.ipynb
    python tools/export_ipynb.py 04              # one notebook
    python tools/export_ipynb.py --code-only 05  # code only, no outputs

Nothing is re-run. marimo writes the cells in order (`marimo export ipynb`); then every file a cell saves (a figure .png,
a table .csv, the findings .md) is looked up in that notebook's results folder (from tools/fetch_results.py) and attached
under the cell that wrote it. A note at the top says which run the outputs come from.

The TiHAN flight (notebook 05) has no stated licence, so its outputs stay out until TiHAN agrees: 05 is always written
code-only unless --allow-tihan is given. Notebook 06 has no results until it has been run on molab.
"""
import argparse
import base64
import io
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

NB = Path(__file__).resolve().parents[1]
NOTEBOOKS = {"04": ("04_scout_real_slabs.py", "scout_real_outputs"),
             "05": ("05_tihan_hyderabad_multispectral.py", "scout_tihan_outputs"),
             "06": ("06_impact_multistage_paddy.py", "scout_impact_outputs")}
WRITES = re.compile(r"(savefig|to_csv|write_text|\.save)\(")
NAME = re.compile(r"""["']([\w\-. ]+\.(?:png|csv|md))["']""")
MAX_ROWS, MAX_PX = 25, 1500


def marimo_cells(src):
    """The notebook as Jupyter cells, top-down, via marimo's own exporter."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "nb.ipynb"
        subprocess.run([sys.executable, "-m", "marimo", "export", "ipynb", str(src), "--sort", "top-down", "-o", str(out)],
                       check=True, capture_output=True)
        return json.loads(out.read_text(encoding="utf-8"))


def png_output(path):
    from PIL import Image
    im = Image.open(path)
    if im.width > MAX_PX:                                  # keep the notebook light enough for GitHub to render
        im = im.resize((MAX_PX, round(im.height * MAX_PX / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "PNG", optimize=True)
    return {"output_type": "display_data", "metadata": {},
            "data": {"image/png": base64.b64encode(buf.getvalue()).decode(), "text/plain": [f"<figure {path.name}>"]}}


def csv_output(path):
    import pandas as pd
    df = pd.read_csv(path)
    more = f" (first {MAX_ROWS} of {len(df)} rows)" if len(df) > MAX_ROWS else ""
    df = df.head(MAX_ROWS).round(4)
    return {"output_type": "display_data", "metadata": {},
            "data": {"text/html": f"<p><code>{path.name}</code>{more}</p>" + df.to_html(index=False, border=0),
                     "text/plain": df.to_string(index=False)}}


def md_output(path):
    return {"output_type": "display_data", "metadata": {}, "data": {"text/markdown": path.read_text(encoding="utf-8")}}


def outputs_for(code, files, used):
    """Files this cell writes, in the order the code names them; each file is attached once."""
    out = []
    for line in code.splitlines():
        if not WRITES.search(line):
            continue
        for name in NAME.findall(line):
            if name in files and name not in used:
                used.add(name)
                p = files[name]
                out.append(png_output(p) if p.suffix == ".png" else csv_output(p) if p.suffix == ".csv" else md_output(p))
    return out


def run_note(res, nb_name, code_only, reason):
    if code_only:
        return (f"**Code only.** {reason} The code is `{nb_name}` (a marimo notebook): open it on molab and choose "
                "*Run all*, or run `python " + nb_name + "` in a terminal.")
    info = {}
    ri = res / "analysis" / "run_info.json"
    if ri.exists():
        info = json.loads(ri.read_text(encoding="utf-8"))
    when = info.get("finished", "?")
    gpu = info.get("gpu") or info.get("device", "?")
    mins = info.get("minutes_total", "?")
    return (f"**Saved outputs from the molab run that finished {when}** ({gpu}, {mins} min). Nothing here was re-run: "
            f"`tools/export_ipynb.py` attached each figure and table under the cell that wrote it, from that run's "
            f"results. The code is `{nb_name}` (a marimo notebook; on molab choose *Run all*). If the code changed after "
            "that run, a cell can show no output (new) or outputs can be missing (removed) until the next run.")


def export(key, code_only=False, allow_tihan=False, out_dir=None):
    nb_name, res_name = NOTEBOOKS[key]
    src, res = NB / nb_name, NB / "results" / res_name
    reason = ""
    if key == "05" and not allow_tihan:
        code_only, reason = True, ("The outputs come from TiHAN's flight, whose licence is not stated; they stay out of "
                                   "shared copies until TiHAN agrees.")
    if not code_only and not (res / "analysis").exists():
        code_only, reason = True, "This notebook has no results yet (it has not been run on molab)."
    nb = marimo_cells(src)
    files = {}
    if not code_only:
        for p in sorted(res.rglob("*"), key=lambda q: (q.parent.name != "analysis", str(q))):
            if p.is_file() and p.suffix in {".png", ".csv", ".md"}:
                files.setdefault(p.name, p)
    used, n_out = set(), 0
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    src_of = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    for c in nb["cells"]:
        c.setdefault("metadata", {})
        if c["cell_type"] == "code":
            c["outputs"] = outputs_for(src_of(c), files, used) if files else []
            c["execution_count"] = None
    for name in sorted(set(files) - used):                 # written through a variable: the first cell naming the file
        c = next((c for c in code_cells if f'"{name}"' in src_of(c)), None)
        if c is not None:
            used.add(name)
            p = files[name]
            c["outputs"].append(png_output(p) if p.suffix == ".png" else csv_output(p) if p.suffix == ".csv" else md_output(p))
    n_out = sum(len(c["outputs"]) for c in code_cells)
    if not code_only and (res / "ANALYSIS.md").exists():   # the write-up of that run, at the end
        nb["cells"].append({"cell_type": "markdown", "metadata": {},
                            "source": ["## Analysis of this run (written after it)\n\n"
                                       + (res / "ANALYSIS.md").read_text(encoding="utf-8")]})
        used.add("ANALYSIS.md")
    note = {"cell_type": "markdown", "metadata": {}, "source": [run_note(res, nb_name, code_only, reason)]}
    nb["cells"].insert(0, note)
    for i, c in enumerate(nb["cells"]):
        c["id"] = c.get("id") or f"cell-{i:03d}"
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb["metadata"].get("marimo", {}).pop("header", None)            # the uv header stays in the .py
    import nbformat
    nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))
    out_dir = Path(out_dir or NB / "ipynb")
    out_dir.mkdir(exist_ok=True)
    dst = out_dir / nb_name.replace(".py", ".ipynb")
    dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    left = sorted(set(files) - used)
    print(f"{dst.name}: {len(nb['cells'])} cells, {n_out} outputs attached"
          + (f"; {len(left)} result files not written by any cell (left out: {', '.join(left)})" if left else "")
          + (" [code only]" if code_only else "") + f", {dst.stat().st_size / 1e6:.1f} MB")
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="*", default=list(NOTEBOOKS), help="04, 05, 06 (default: all)")
    ap.add_argument("--code-only", action="store_true")
    ap.add_argument("--allow-tihan", action="store_true", help="include notebook 05's outputs (only with TiHAN's consent)")
    ap.add_argument("--out", default=None, help="output folder (default 08_Code_Notebooks/ipynb)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for k in a.which:
        export(k, a.code_only, a.allow_tihan, a.out)


if __name__ == "__main__":
    main()
