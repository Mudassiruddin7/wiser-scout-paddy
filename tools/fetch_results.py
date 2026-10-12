"""Unpack what a notebook's download buttons gave you after a molab run: results zips and model zips.

    python tools/fetch_results.py              # newest zips in 08_Code_Notebooks, WISER and your Downloads folder
    python tools/fetch_results.py --dry-run    # only say what it would do

Results zips are recognised by the analysis/run_info.json inside them, so the random names a browser gives the download
do not matter. For each notebook the newest GPU run goes to results/<its output folder>/ (scout_real_outputs = 04,
scout_tihan_outputs = 05, scout_impact_outputs = 06). Model zips (scout_*_models) go to 08_Code_Notebooks/<same name>/.
Whatever they replace moves to Documents/WISER_archive_<today>/ (outside WISER). Every unpacked file is checked against
the zip (CRC32). Then zips inside WISER are deleted; zips in Downloads are left alone. Results of CPU smoke tests are
not unpacked (and deleted if they sit inside WISER). Last, ipynb/<notebook>.ipynb is rebuilt for every notebook with a
new run (tools/export_ipynb.py: the code with this run's figures and tables saved under the cells, for GitHub).
"""
import argparse
import json
import re
import shutil
import sys
import time
import zipfile
import zlib
from pathlib import Path

NB = Path(__file__).resolve().parents[1]
W = NB.parent
ARCH = W.parent / f"WISER_archive_{time.strftime('%Y-%m-%d')}"


def crc(p):
    c = 0
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            c = zlib.crc32(chunk, c)
    return c & 0xFFFFFFFF


def members(z):
    with zipfile.ZipFile(z) as zf:
        return [i for i in zf.infolist() if not i.is_dir()]


def results_info(z):
    """(output folder, run_info) for a notebook's results zip, else None."""
    try:
        with zipfile.ZipFile(z) as zf:
            name = next((n for n in zf.namelist() if n.endswith("analysis/run_info.json")), None)
            return (name.split("/")[0], json.loads(zf.read(name))) if name else None
    except (zipfile.BadZipFile, OSError, ValueError):
        return None


def models_top(z):
    """'scout_real_models' etc. if every file in the zip sits in one scout_*_models folder, else None."""
    try:
        tops = {i.filename.split("/")[0] for i in members(z)}
    except (zipfile.BadZipFile, OSError):
        return None
    top = tops.pop() if len(tops) == 1 else None
    return top if top and re.fullmatch(r"scout_\w+_models", top) else None


def differs(z, root):
    """Files of zip z that are missing under root or differ from the zip."""
    return [i.filename for i in members(z) if not (root / i.filename).is_file() or crc(root / i.filename) != i.CRC]


def inside_wiser(p):
    return p.resolve().is_relative_to(W.resolve())


def place(z, root, top, label, tag, dry):
    """Unpack z (its files sit under top/) into root; archive what root/top held before."""
    folder = root / top
    if folder.exists() and not differs(z, root):
        print(f"{label}: {z.name} is already unpacked in {folder.relative_to(W)}")
    else:
        if folder.exists() and any(folder.rglob("*")):
            dst = ARCH / ("08_results_replaced" if root.name == "results" else "08_models_replaced") / f"{top}_{tag}"
            print(f"{label}: moving the previous {folder.relative_to(W)} to {dst}")
            if not dry:
                for f in sorted(x for x in folder.rglob("*") if x.is_file()):
                    t = dst / f.relative_to(folder)
                    t.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(f), str(t))
                shutil.rmtree(folder)
        print(f"{label}: unpacking {z} -> {folder.relative_to(W)}")
        if dry:
            return
        root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            files = [i for i in zf.infolist() if not i.is_dir()]
            for i in files:
                if not (root / i.filename).resolve().is_relative_to(root.resolve()):
                    sys.exit(f"{z.name}: unsafe path {i.filename}; nothing unpacked")
            zf.extractall(root, members=files)
        bad = differs(z, root)
        if bad:
            sys.exit(f"{z.name}: {len(bad)} unpacked files differ from the zip (e.g. {bad[0]}); zip kept")
        print(f"{label}: all {len(files)} files checked against the zip")
    if not dry and inside_wiser(z):
        z.unlink()
        print(f"{label}: deleted {z.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zips", nargs="*", help="zips to use (default: search 08_Code_Notebooks, WISER, Downloads)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")     # findings contain arrows; Windows consoles are cp1252
    if a.zips:
        zips = [Path(z) for z in a.zips]
    else:
        places = [NB, W, Path.home() / "Downloads"]
        zips = [p for d in places if d.exists() for p in d.glob("*.zip")]
    runs, models = {}, {}
    for z in zips:
        r = results_info(z)
        if r:
            top, info = r
            if info.get("device") == "cpu":
                gone = not a.dry_run and inside_wiser(z)
                print(f"{'deleted' if gone else 'skipped'} {z.name}: CPU smoke test ({info.get('finished')}), not a molab run")
                if gone:
                    z.unlink()
                continue
            runs.setdefault(top, []).append((info.get("finished", ""), z.stat().st_mtime, z, info))
        elif models_top(z):
            with zipfile.ZipFile(z) as zf:                    # models from a CPU smoke run use the 'tiny' encoder
                cfgs = [json.loads(zf.read(n)) for n in zf.namelist() if n.endswith("_config.json")]
            if any(c.get("encoder") == "tiny" for c in cfgs):
                gone = not a.dry_run and inside_wiser(z)
                print(f"{'deleted' if gone else 'skipped'} {z.name}: models of a CPU smoke test (tiny encoder)")
                if gone:
                    z.unlink()
                continue
            models.setdefault(models_top(z), []).append((z.stat().st_mtime, z))
    if not runs and not models:
        sys.exit("No results or model zips found in 08_Code_Notebooks, WISER or Downloads.")
    fresh = []
    for top, rs in sorted(runs.items()):
        fin, _m, z, info = max(rs, key=lambda r: (r[0], r[1]))
        cur = NB / "results" / top / "analysis" / "run_info.json"
        old = json.loads(cur.read_text(encoding="utf-8")).get("finished", "") if cur.exists() else ""
        if old > fin:
            print(f"{top}: results/ already holds a newer run ({old}); {z.name} ({fin}) left as it is")
            continue
        print(f"\n== {top}: run finished {fin} on {info.get('gpu') or info.get('device')}, {info.get('minutes_total')} min")
        place(z, NB / "results", top, top, (old or "earlier")[:10], a.dry_run)
        fresh.append(top)
        findings =NB / "results" / top / "analysis" / "findings.md"
        if findings.exists() and not a.dry_run:
            print(findings.read_text(encoding="utf-8"))
    for top, ms in sorted(models.items()):
        _m, z = max(ms)
        stamp = time.strftime("%Y-%m-%d", time.localtime((NB / top).stat().st_mtime)) if (NB / top).exists() else "earlier"
        print(f"\n== {top}")
        place(z, NB, top, top, stamp, a.dry_run)
    if fresh and not a.dry_run:                            # the shareable notebooks with the new outputs saved in them
        sys.path.insert(0, str(Path(__file__).parent))
        import export_ipynb
        for key, (_nb, top) in export_ipynb.NOTEBOOKS.items():
            if top in fresh:
                export_ipynb.export(key)
    if not a.dry_run:
        print(f"\nReplaced runs and models (if any) are in {ARCH}. Write the analysis next to the results "
              f"(results/<folder>/ANALYSIS.md).")


if __name__ == "__main__":
    main()
