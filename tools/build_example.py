"""Build and publish the data of an example locality (see openavmkit/examples.py).

    python tools/build_example.py build us-va-petersburgcity 2027-01 --source FOLDER --out FOLDER
    python tools/build_example.py publish us-va-petersburgcity 2027-01 --out FOLDER

`build` copies the files that RECIPES names, leaves out the columns listed there, checks that no owner's name is left in
any other column, and writes the manifest into the package. Commit that. FOLDER must have the original files, with the owner
columns still in. AGENTS.md has every step, under "Example localities". `publish` uploads the files with the key in
OPENAVMKIT_EXAMPLES_SAS. It never replaces a published file: changed data needs a new version, named by year and month.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import quote

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
CONTAINER = "https://landeconomics.blob.core.windows.net/openavmkit-examples"

RECIPES = {
    "us-nc-guilford": {
        "credit": "Data from Guilford County, NC, its cities and the state, and © OpenStreetMap contributors (ODbL). Owner details are left out.",
        "files": [
            "building.csv", "elevation.csv", "invalid_sales.csv", "noise.csv", "parcels.csv", "ref_zoning.csv", "sale.csv", "slope.csv",
            "geo/airport.parquet", "geo/census_block_groups.parquet", "geo/census_tracts.parquet", "geo/central_business_district.parquet",
            "geo/city.parquet", "geo/colleges.parquet", "geo/custom_neighborhoods.parquet", "geo/golf_courses.parquet", "geo/lakes.parquet",
            "geo/parcels.parquet", "geo/parks.parquet", "geo/school_district.parquet", "geo/streams.parquet", "geo/universities.parquet",
            "geo/zoning.parquet",
            "osm/streets.parquet", "osm/streets.signature.json",
        ],
        # owners, county staff, and legal descriptions, where some plats are named after their owner
        "drop": ["PROPERTY_OWNER", "property_owner", "OWNER_MAIL_*", "PROP_OWNER?_FULLNAME", "ELDERLY_EXCL", "VETRANS_EXCL", "COMMENTS", "PROPERTY_DESCR",
                 "EDITOR_NAME", "CREATED_BY", "created_user", "CREATED_USER", "last_edited_user", "LAST_EDITED_USER"],
        "owners": {"parcels.csv": ["PROPERTY_OWNER", "PROP_OWNER1_FULLNAME", "PROP_OWNER2_FULLNAME", "OWNER_MAIL_1"]},
    },
    "us-va-petersburgcity": {
        "credit": "Data from the City of Petersburg, VA, and © OpenStreetMap contributors (ODbL). Owner details are left out.",
        "files": [
            "inferred_teardown_sales.csv", "parcels.geoparquet", "petersburg-dbo-cama-fix.parquet", "redev_neighborhoods.csv",
            "zoning_affordances.csv", "geo/assessment-neighborhoods.geoparquet", "geo/downtown.parquet",
            "geo/elementary-school-zone.geoparquet", "geo/flooding-hazard.geoparquet", "geo/parks-conserved-areas.geoparquet",
            "geo/subdivisions.geoparquet", "geo/wards.geoparquet", "geo/zoning.geoparquet",
            "osm/streets.parquet", "osm/streets.signature.json",
            # how inferred_teardown_sales.csv and zoning_affordances.csv were made
            "derive_teardowns.py", "zoning.py", "zoning_table.csv",
        ],
        "drop": ["Owner", "Owner_2", "Owner_Ma*", "Grantor", "Previous_*", "Legal_Desc*"],  # Previous_O and so on in parcels.geoparquet
        "owners": {"petersburg-dbo-cama-fix.parquet": ["Owner", "Owner_2", "Grantor", "Previous_Owner", "Previous_Owner_2", "Previous_Owner_3",
                                                       "Owner_Mail_Street"]},
    },
}
# A column named like one of these must be dropped, or be listed here as harmless.
PERSONAL = re.compile(r"owner|mail|grantor|grantee|previous|buyer|seller|taxpayer|care_?of|editor|created_by|created_user|edited_user|phone|elder|vetr|veteran", re.I)
HARMLESS = {"ownership", "nconemap:OWNER", "phone"}  # of parks and universities


def _dropped(column: str, patterns: list[str]) -> bool:
    return any(re.fullmatch(re.escape(p).replace(r"\*", ".*").replace(r"\?", "."), column) for p in patterns)


def _read(path: Path) -> pa.Table:
    """A table with every column of a CSV as text."""
    if path.suffix == ".csv":
        with open(path, encoding="utf-8-sig", newline="") as f:
            head = next(csv.reader(f))
        return pacsv.read_csv(path, parse_options=pacsv.ParseOptions(newlines_in_values=True),
                              convert_options=pacsv.ConvertOptions(column_types={h: pa.string() for h in head}, strings_can_be_null=True))
    return pq.read_table(path)


def _copy(source: Path, target: Path, patterns: list[str]) -> list[str]:
    """Copy a file without the columns that match, and return their names."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".csv":
        with open(source, encoding="utf-8-sig", newline="") as f, open(target, "w", encoding="utf-8", newline="") as out:
            rows = csv.reader(f)
            head = next(rows)
            gone = [h for h in head if _dropped(h, patterns)]
            keep = [i for i, h in enumerate(head) if h not in gone]
            if gone:
                write = csv.writer(out, lineterminator="\n")
                write.writerow([head[i] for i in keep])
                for row in rows:
                    if len(row) != len(head):
                        sys.exit(f"{source}: a row has {len(row)} values, not {len(head)}")
                    write.writerow([row[i] for i in keep])
    elif source.suffix in (".parquet", ".geoparquet"):
        names = pq.read_schema(source).names
        gone = [n for n in names if _dropped(n, patterns)]
        if gone:
            table = pq.read_table(source).drop_columns(gone)
            meta = dict(table.schema.metadata or {})
            if b"pandas" in meta:  # it lists the columns too
                p = json.loads(meta[b"pandas"])
                p["columns"] = [c for c in p["columns"] if c["name"] not in gone]
                meta[b"pandas"] = json.dumps(p).encode()
            pq.write_table(table.replace_schema_metadata(meta), target, compression="zstd")
    else:
        gone = []
    if not gone:
        shutil.copyfile(source, target)
    return gone


def _names_left(source: Path, out: Path, files: list[str], owners: dict) -> dict:
    """Columns that still hold many of the owners' names or mailing addresses, with how many of them."""
    names = set()
    for file, columns in owners.items():
        table = _read(source / file)
        if gone := [c for c in columns if c not in table.column_names]:
            sys.exit(f"{source / file} has no {', '.join(gone)}. Build from the original files, with the owner columns still in: "
                     "without them there is no way to check that no names are left")
        for c in columns:
            names |= {str(v).strip().upper() for v in table[c].unique().to_pylist() if v}
    # people's names and street addresses have several words; a single word could be anything
    names = pa.array(sorted(n for n in names if len(n.split()) > 1), pa.string())
    found = {}
    for file in files:
        if not file.endswith((".csv", "parquet")):
            continue
        table = _read(out / file)
        for column in table.column_names:
            values = table[column]
            if not (pa.types.is_string(values.type) or pa.types.is_large_string(values.type)):
                continue
            values = pc.utf8_upper(pc.utf8_trim_whitespace(values.cast(pa.string()).combine_chunks().unique()))
            if n := pc.sum(pc.is_in(values, names)).as_py():
                found[f"{file}: {column}"] = f"{n:,} of {len(values):,}"
    return found


def build(slug: str, version: str, source: Path, out: Path):
    recipe = RECIPES[slug]
    out = out / slug / version
    if out.exists():
        sys.exit(f"{out} is already there")
    files = {}
    for name in recipe["files"]:
        gone = _copy(source / name, out / name, recipe["drop"])
        path = out / name
        if path.suffix == ".csv" or path.name.endswith("parquet"):
            head = pq.read_schema(path).names if path.suffix != ".csv" else next(csv.reader(open(path, encoding="utf-8-sig", newline="")))
            if left := [c for c in head if PERSONAL.search(c) and c not in HARMLESS]:
                sys.exit(f"{name} still has {left}: drop them, or say that they are harmless")
        with open(path, "rb") as f:
            files[name] = {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}
        print(f"{files[name]['bytes'] / 1e6:8.1f} MB  {name}" + (f"  without {', '.join(gone)}" if gone else ""))
    print("Owners' names or mailing addresses in the columns that are left (check each):")
    for where, n in _names_left(source, out, recipe["files"], recipe["owners"]).items():
        print(f"  {where}: {n}")
    signature = json.loads((out / "osm/streets.signature.json").read_text(encoding="utf-8"))
    manifest = {"version": version, "url": f"{CONTAINER}/{slug}/{version}", "credit": recipe["credit"],
                "streets_version": signature["version"], "files": files}
    target = ROOT / "openavmkit/resources/examples" / slug / "manifest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{sum(f['bytes'] for f in files.values()) / 1e6:,.0f} MB in all. Wrote {target}")


def publish(slug: str, version: str, out: Path):
    key = os.environ["OPENAVMKIT_EXAMPLES_SAS"].strip().strip('"').lstrip("?")
    manifest = json.loads((ROOT / "openavmkit/resources/examples" / slug / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != version:
        sys.exit(f"the manifest is for {manifest['version']}")
    for name, expected in manifest["files"].items():
        path = out / slug / version / name
        with open(path, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected["sha256"]:
                sys.exit(f"{path} isn't the file in the manifest")
            f.seek(0)
            url = f"{manifest['url']}/{quote(name)}"
            r = requests.put(f"{url}?{key}", data=f, timeout=600, headers={
                "x-ms-blob-type": "BlockBlob", "If-None-Match": "*", "Content-Length": str(expected["bytes"]),
                "x-ms-version": "2021-12-02", "Content-Type": "application/octet-stream"})
        if r.status_code not in (201, 409):  # 409: already there, and checked below
            sys.exit(f"{name}: {r.status_code} {r.headers.get('x-ms-error-code')}")
        # as a user gets it: without the key
        sha = hashlib.sha256()
        with requests.get(url, stream=True, timeout=600) as got:
            got.raise_for_status()
            for chunk in got.iter_content(1 << 20):
                sha.update(chunk)
        if sha.hexdigest() != expected["sha256"]:
            sys.exit(f"{name} was published before with other contents. Use a new version")
        print(f"{'uploaded' if r.status_code == 201 else 'already there'}  {name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("do", choices=["build", "publish"])
    p.add_argument("slug", choices=RECIPES)
    p.add_argument("version")
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not re.fullmatch(r"20\d\d-(0[1-9]|1[0-2])(\.\d+)?", a.version):
        sys.exit("name the version by year and month, such as 2027-01, or 2027-01.2 for the month's second")
    if a.do == "build":
        build(a.slug, a.version, a.source, a.out)
    else:
        publish(a.slug, a.version, a.out)
