# Advanced Settings Reference

`settings.json` is where almost every modeling, cleaning, and analysis decision in OpenAVMKit lives. This page documents features that are real and used but not covered in the introductory docs — the syntax of the settings preprocessor itself, plus a reference to high-impact keys you'd otherwise only discover by reading source.

If you haven't read [The Basics](the_basics.md) yet, do that first. For environment-level configuration (cloud credentials, `.env`, PDF generation), see [Configuration](config.md).

## How to read this page

Each setting entry follows the same shape:

- **Path** — the dotted path inside `settings.json`
- **Default** — what happens if you don't set it
- **Effect** — what changing it does
- **Source** — file (and function or class name) where the code reads it
- **When to use** — practical guidance

---

## 1. The settings.json preprocessor

Before any code reads `settings.json`, [openavmkit/utilities/settings.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/settings.py) runs your file through a preprocessor. These features are not standard JSON and are not interchangeable with raw JSON tools — but they're widely used in real settings files.

### 1.1 Comments via `__`-prefixed keys

JSON has no comment syntax. OpenAVMKit's preprocessor strips any key that starts with double underscore (`__`) before the settings dict is consumed.

```json
{
  "__comment": "Notes for humans, ignored by the loader",
  "__commented_out_field": { "old": "config" },
  "locality": { "name": "Example" }
}
```

You'll see this all over real settings files — `__comment`, `__comment1`, `__commented_out_characteristics`, `__notes`, etc. Use whatever name makes the surrounding section readable.

> **Single underscore is not the same.** A key like `"_run"` is *not* stripped. It's just a key that doesn't match `"run"`, so the loader won't find it. If you want to comment out a key, use double underscore.

### 1.2 Variable references via `$$path.to.value`

Any string value beginning with `$$` is replaced by looking up the dotted path inside the same settings tree. Resolution is recursive — chains of references work, until the tree stops changing.

```json
{
  "ref": {
    "default_dupes": ["key", "sale_date"],
    "valuation_year": 2026
  },
  "data": {
    "load": {
      "sales": { "dupes": "$$ref.default_dupes" },
      "parcels": { "dupes": "$$ref.default_dupes" }
    }
  }
}
```

Use this to keep one source of truth for repeated values — column lists, thresholds, valuation dates — instead of duplicating them across every section that needs them.

> **Tip.** If you see a `ref` block at the top of a real settings file, that's almost certainly a target for `$$` references elsewhere in the file.

### 1.3 Template merging

Your `settings.json` is *merged* with a built-in template at [openavmkit/resources/settings/settings.template.json](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/resources/settings/settings.template.json). You only need to specify keys you want to override.

The template defines defaults for things like:

- `data.process.fill.zero` — list of fields to fill with zero
- `modeling.instructions.feature_selection.thresholds` — variable selection cutoffs
- `analysis.ratio_study.look_back_years` — how far back to consider sales
- `analysis.horizontal_equity.fields_numeric` — default fields used in equity studies
- `field_classification` — categorical/numeric/boolean field lists

Read the template before assuming a key is missing or unsupported.

### 1.4 `!key` — stomp the template

By default, dicts are merged recursively. If you want to *replace* the template's value entirely, prefix your key with `!`:

```json
{
  "!field_classification": {
    "land": { "numeric": ["only_this_one"] }
  }
}
```

Without the `!`, your value would be merged into the template's much longer field list.

### 1.5 `+key` — extend a template list

By default, lists are *replaced* by your value. If you want to *append* your items to the template list (set-union — duplicates are skipped), prefix with `+`:

```json
{
  "+field_classification": {
    "+land": {
      "+numeric": ["my_extra_field", "another_one"]
    }
  }
}
```

The `+` flag must be on every level of the path that should extend rather than replace.

---

## 2. Data load: `data.load.<id>`

Each subkey under `data.load` declares one source file: where to read it, how to map source columns onto canonical OpenAVMKit field names, and what to do about duplicate rows. The basic mapping patterns (scalar rename, two-element list with dtype, three-element list with date format, plus the `calc` block) are introduced in [tutorial.md § B.4](tutorial.md#b4-author-a-minimum-viable-settingsjson). This section covers the parts that aren't there: the **`dupes` rule** and its full schema, which is how you handle source files where one parcel spans multiple rows.

### 2.1 The `dupes` rule

A `dupes` value goes alongside `filename` and `load`:

```json
"parcels": {
  "filename": "parcels.csv",
  "dupes": "auto",
  "load": { "key": ["REID", "string"], "...": "..." }
}
```

It can take these forms:

| Value | Meaning |
| --- | --- |
| `"auto"` | OpenAVMKit picks the first usable key column: `key_sale`, then `key`, `key2`, `key3` for non-geometry data, or `key`, `key2`, `key3` for geometry. Without one it uses the first column (the first besides `geometry`). Sorts ascending by that column and drops later duplicates. On a geometry layer with no key, such as flood zones or zoning, that keeps **one shape per value** of the first column, and warns how many it drops. |
| Omitted, for geometry | With a key column, the same as `"auto"`. Without one, only exact copies (every column and the shape itself) are dropped. |
| `"allow"` | Pass-through. No dedupe, no aggregation. Use when downstream code is supposed to see the duplicates (rare). |
| Object | Custom dedupe rule, with optional aggregation. Detailed below. |

For non-geometry dataframes, **omitting `dupes` entirely** is equivalent to `{}` — duplicates are *not* checked. That's almost never what you want; pick `"auto"` unless you're writing a custom rule.

- **Source** — `get_dupes` in [openavmkit/utilities/settings.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/settings.py), `_handle_duplicated_rows` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py).

### 2.2 Custom dedupe rules

The object form has four keys:

| Key | Type | Default | Effect |
| --- | --- | --- | --- |
| `subset` | string or list of strings | `"key"` | Columns whose combined value defines a duplicate. |
| `sort_by` | `[col, "asc"\|"desc"]` or list of such pairs | none | Sort applied **before** dedupe — controls which row "wins" when `drop: true`. |
| `drop` | `true`, `false`, `"all"` | `true` | `true` keeps the first row per group; `"all"` drops every row that has a duplicate; `false` keeps everything (use this when you only want aggregation). |
| `agg` | object | none | Per-field aggregation rules — see § 2.3. |

Subset names are matched against **canonical names** (the post-`load` names), not your source file's column headers, because the `load` mapping has already run by the time `dupes` is applied.

**Worked example.** A jurisdiction's parcels file uses `(REID, CARD_NUMBER)` to identify rows where one parcel has multiple buildings. Keep the lowest card number for each parcel:

```json
"parcels": {
  "filename": "parcels.csv",
  "dupes": {
    "subset": ["key"],
    "sort_by": [["card_number", "asc"]],
    "drop": true
  },
  "load": {
    "key": ["REID", "string"],
    "card_number": "CARD_NUMBER",
    "...": "..."
  }
}
```

This is fine when card 1 is the primary building and the per-card fields on cards 2+ are not needed. But if the parcel-level fields (e.g. `assr_market_value`) are repeated identically on every card while per-card fields (`HEATED_AREA`, `YEAR_BUILT`, `BATH_FIXTURES`) carry distinct values per building, plain dedupe throws away real information. That's where `agg` comes in.

### 2.3 Aggregation across duplicate rows — `dupes.agg`

The `agg` block tells OpenAVMKit to compute a per-group summary for one or more fields **before** dedupe-and-merge. The aggregated values overwrite whatever was in those columns on the surviving row.

```json
"parcels": {
  "filename": "parcels.csv",
  "dupes": {
    "subset": ["key"],
    "sort_by": [["card_number", "asc"]],
    "drop": true,
    "agg": {
      "bldg_area_finished_sqft":   { "field": "bldg_area_finished_sqft",   "op": "sum" },
      "bldg_year_built":           { "field": "bldg_year_built",           "op": "min" },
      "bldg_effective_year_built": { "field": "bldg_effective_year_built", "op": "max" },
      "bldg_rooms_bath_full":      { "field": "bldg_rooms_bath_full",      "op": "sum" },
      "bldg_units":                { "field": "bldg_units",                "op": "sum" }
    }
  }
}
```

How each agg entry resolves:

| Sub-key | Meaning |
| --- | --- |
| (the entry's name) | Output column. Usually identical to `field` so the aggregated value lands back in the canonical column. Make it different if you want both raw and aggregated values side-by-side — but note the merge step drops the original column when names collide and warns. |
| `field` | Source column to aggregate. Canonical name (post-`load`). |
| `op` | Pandas aggregation function — any string accepted by `DataFrame.groupby(...).agg({col: op})`. Common choices: `"sum"`, `"mean"`, `"median"`, `"min"`, `"max"`, `"first"`, `"last"`, `"count"`, `"nunique"`. |
| `sort_by` | Optional per-aggregation sort order (same shape as the outer `sort_by`). Only useful with `"first"` / `"last"`, where you want a different sort than the dedupe sort — for example, dedupe by `card_number asc` but pull `"first"` `bldg_quality_txt` from the row with the largest `bldg_area_finished_sqft`. |

Mechanics, in order:

1. The full pre-dedupe dataframe is sorted by the outer `sort_by`.
2. Duplicates are dropped per `drop`. The result is the **base** — one row per `subset` value.
3. For each `agg` entry, the **original** (pre-dedupe) dataframe is grouped by `subset` and aggregated. Result column is renamed to the entry's name.
4. All aggregated tables are merged together on `subset`, then merged onto the base with a left join.
5. Where aggregated column names collide with base column names, the base columns are dropped first (and a warning is emitted) so the aggregated values win.

**Picking the right `op` per field.** As a rough rule:

- **Building size, room counts, fixtures, units** → `"sum"` (totals across all buildings on the parcel).
- **Year built** → `"min"` (oldest building governs depreciation curves; a remodel addition shouldn't make a 1920 farmhouse look 1995).
- **Effective year built / remodel year** → `"max"` (most recent improvement).
- **Quality / condition / style** when stored as ordinal numerics → `"max"` if you want the best building to set the parcel level, `"first"` with a `sort_by` on building size if you want the largest building to set it.
- **Categorical fields** with no obvious total — quality letter grades, foundation type, style — usually take `"first"` and live with whatever card 1 reports, unless you're prepared to define a tie-break sort.
- **Parcel-level fields** that repeat identically across rows (assessed values, sale price, deeded acreage) don't need `agg` at all — `drop: true` will keep the surviving row's copy, which is correct.

### 2.4 Dedupe for sales

Sales tables follow the same shape, but the convention is to dedupe on `key_sale` (a synthesized per-transaction identifier) rather than `key`:

```json
"sales": {
  "filename": "sales.csv",
  "dupes": {
    "subset": ["key_sale"],
    "sort_by": [["key_sale", "asc"]],
    "drop": true
  }
}
```

If a sales dataframe ever lacks `key_sale` in its dedupe `subset`, OpenAVMKit emits a warning at load time — see `_handle_duplicated_rows` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py) — because deduping sales by parcel `key` alone collapses multiple legitimate transactions on the same parcel into one row.

### 2.5 `dupes` at the merged level too

`data.process.dupes.universe` and `data.process.dupes.sales` apply the same schema **after** all per-source tables are merged. This is the right place for cross-table rules — for example, deduping the joined universe by `key` once parcels and a separate building file have been combined. The Guilford locality file uses this pattern via `$$ref.dupes_universe` and `$$ref.dupes_sales`.

### 2.6 Discarding scratch columns — `drop_fields`

Some `calc` expressions need an intermediate column that has no business surviving into the modeling data. A common case is decomposing a coded field where the segment boundaries aren't at fixed offsets: you slice off a candidate prefix, test it, and use the result to decide how to slice the rest. The prefix itself is scaffolding.

`drop_fields` is a list of column names to delete, and it goes alongside `filename`, `load`, and `calc`:

```json
"parcels": {
  "filename": "parcels.csv",
  "load": { "key": ["REID", "string"], "neighborhood": "VCS" },
  "calc": {
    "vcs_pre4": ["substr", "neighborhood", {"left": 0, "right": 4}],
    "vcs_area": ["where", ["isin", "vcs_pre4", ["str:GOLF", "str:MHPK"]],
                 "vcs_pre4",
                 ["substr", "neighborhood", {"left": 0, "right": 2}]]
  },
  "drop_fields": ["vcs_pre4"]
}
```

`vcs_pre4` is computed, consumed by `vcs_area`, and then discarded. `vcs_area` survives.

**Ordering.** `drop_fields` participates in the same ordered operation queue as `calc` and `tweak`: operations run in the order their keys appear in the JSON object. Put `drop_fields` after the `calc` block that needs the scratch column. If you need to drop something mid-sequence, you can interleave — `calc`, `drop_fields`, `calc_2` — using the same suffixed-key convention that `calc` and `tweak` already support.

**Missing names are ignored.** Dropping a column that isn't there is a no-op, not an error, so the block is idempotent and safe to leave in place while you iterate on the `calc` above it. The trade-off is that a typo fails silently — if a column you expected to disappear is still present, check the spelling against the *renamed* (canonical) name, not the source column name. Names that don't match a current column are retried once through the rename map, so either spelling usually works.

**It also works at enrich time.** `data.process.enrich.drop_fields.universe` and `.sales` take the same list form and run after that stage's `calc` and `tweak`:

```json
"data": {
  "process": {
    "enrich": {
      "calc":        { "universe": { "_ratio_tmp": ["/", "a", "b"] } },
      "drop_fields": { "universe": ["_ratio_tmp"] }
    }
  }
}
```

**What it is not.** `drop_fields` is not a feature-selection mechanism. It deletes the column outright at load time, so anything downstream that expects it — `dupes.agg` fields, model variable lists, `field_classification` entries — will no longer find it. Use it for scaffolding you created yourself, and leave real columns to the modeling-side controls.

> **Why not just prefix scratch columns with `__`?** `calc` already auto-drops columns named `__temp_*`, but that hook is unreachable from settings: the preprocessor strips every `__`-prefixed key as a comment (§ 1.1) before `calc` ever runs. `drop_fields` is the settings-visible equivalent.

- **Source** — `_drop_fields` and `load_dataframe` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py).

---

### 2.7 A CSV's text encoding — `encoding`

A CSV is text, and text is written in an encoding. Excel's "CSV UTF-8" writes UTF-8 (with a byte-order mark); its
plain "CSV (Comma delimited)" writes the Windows code page (cp1252 on US and Western European Windows); some exports
are UTF-16. Without `encoding`, a CSV is read as UTF-8, and a file in another encoding with any accented letter in it
stops the load (`UnicodeDecodeError`).

```json
"parcels": {
  "filename": "parcels.csv",
  "encoding": "auto",
  "load": { "key": ["REID", "string"], "...": "..." }
}
```

| Value | Reads the file as |
|---|---|
| unset | UTF-8 (pandas' default), as before this setting |
| `"auto"` | worked out from the file: a byte-order mark says UTF-8 or UTF-16; otherwise UTF-8 if the whole file is valid UTF-8, else `cp1252` |
| any name Python knows (`"cp1252"`, `"utf-8-sig"`, `"latin-1"`, …) | that encoding |

`"auto"` reads the whole file once more to check it (fast: about a second for a few hundred MB). The same check is
`openavmkit.utilities.text.detect_encoding(path)`. Other formats ignore `encoding`: Parquet is UTF-8 by definition,
and GIS files are read through GDAL, which reads a shapefile's `.cpg`.

## 3. Time adjustment

Sale prices are brought to the **valuation date** (`modeling.metadata.valuation_date`): earlier sales forward, later ones back, and a sale on that day keeps its price. A valuation date outside a group's schedule takes its nearest day's level; no trend is carried past the data. With no valuation date set, it's January 1 of the current year, as in the rest of OpenAVMKit, so set one: otherwise the same data can give different values next year. This holds whether the schedule is worked out from the group's sales, read from a file or borrowed.

If you change the valuation date, or upgrade from a version that brought prices to each group's last sale (0.8.0 or earlier), re-run from `02-clean.ipynb` with its checkpoints cleared. Otherwise the old adjusted prices are loaded from the checkpoint.

### `data.process.time_adjustment.from_file.<model_group>`

Replace OpenAVMKit's built-in time-adjustment engine with a precomputed CSV for a specific model group.

- **Default** — not set; built-in engine runs
- **Effect** — when set, OpenAVMKit reads the CSV at the configured path and uses it instead of working the group's adjustment out from its sales. A file that can't be used is said why (a warning) and the group's own sales are used instead.
- **The file** — either of:
  - **a price index**: `period` and `index`. A period is a day (`2023-04-15`), a month (`2023-04`), a quarter (`2023-Q2` or `2023Q2`) or a year (`2023`), one row each; the index is the price level then, at any base (100, 1.0…), positive. Between periods it's interpolated day by day.
  - **a schedule as OpenAVMKit writes one** (`out/time_adjustment/<group>/time_adjustment_schedule.csv`): `period`, `start_indexed`, `end_indexed`, `correction_factor`. Only `period` and `start_indexed` (the index) are read; the other two are worked out again for the valuation date.

  Sales before the first period get the first period's correction, after the last the last period's: no trend is carried past what the file says.
- **Checking a file** — `read_schedule(path)` returns the daily schedule, or every problem found in words (a missing column, periods that aren't dates, levels that aren't positive numbers, a period twice, fewer than two periods).
- **Source** — `read_schedule`, `read_time_adjustment_from_file` in [openavmkit/time_adjustment.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/time_adjustment.py)
- **When to use** — your jurisdiction publishes its own time-adjustment factors; you want reproducible adjustments across runs; you're debugging modeling and want to hold time-adjustment constant.

### `data.process.time_adjustment.per.<model_group>`

What a group's index is of: `"impr"` (price per finished area) or `"land"` (price per land area). `"per": {"condos": "impr"}`.

- **Default** — unset: worked out from the group's sales (land when its price per land area is within 15% of its price per finished area and at least 30% of its sales are of vacant land, teardowns included; else finished area).
- **When to use** — when the automatic choice is wrong for a group. (Before 0.9.2, condo units, whose land is a small share of a shared parcel's, could be indexed on land and get a meaningless index.)

### `data.process.time_adjustment.borrow.<model_group>`

Use another model group's time adjustment: `"borrow": {"apartments": "small_multi_family"}`.

- **Default** — not set; each group works out its own
- **Effect** — the group's sales are adjusted with the other group's schedule (worked out from that group's sales, or from its file), held flat outside that schedule's dates. A group borrowing from one with no sales works out its own, with a warning.
- **When to use** — a group with too few sales for an index of its own (OpenAVMKit needs 5 in most periods) whose prices move like another's.

---

## 4. Data enrichment

Enrichment runs after data is loaded and before modeling. The orchestrator `_enrich_data` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py) calls each enrichment step in sequence. The presence (or `enabled` flag) of each subsection of `data.process.enrich` controls what runs.

### 4.1 Basic geometric enrichment — `data.process.enrich.basic`

Default-on. Computes from parcel geometry:

- **Lat/lon and normalized lat/lon** — `latitude`, `longitude`, `latitude_norm`, `longitude_norm` (parcel centroids in WGS84, plus min-max normalization)
- **GIS-derived land area** — `land_area_gis_<unit>`. When the assessor's `land_area_<unit>` is `0`, negative, or `NaN`, GIS area is automatically substituted; the original assessor value is preserved as `land_area_given_<unit>`, and the deviation is exposed as `land_area_gis_delta_<unit>` and `land_area_gis_delta_percent`. Assessor values are preferred by default — see the gotchas section in [AGENTS.md](https://github.com/larsiusprime/openavmkit/blob/master/AGENTS.md).
- **Shape metrics** — `geom_rectangularity_num`, `geom_aspect_ratio`, `geom_vertices`
- **Polar coordinates** — `polar_angle`, `polar_radius` (relative to the locality center)
  - The center is `locality.center` (`{"latitude": …, "longitude": …}`, in degrees) when it's set. Otherwise it's the middle of the parcels: the area-weighted mean of the distinct parcels' centroids. Where parcels don't overlap, that's exactly the centroid of all of them dissolved into one; exact duplicate shapes (condo units stacked on one footprint) count once; shapes that only partly overlap count their shared ground once each.

Sub-flags (all default `true`): `latlon`, `area`, `shape`, `polar`. Set to `false` to skip individual steps. Set the parent `basic.enabled = false` to skip the entire stage.

- **Source** — `_basic_geo_enrichment` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py)

### 4.2 Spatial joins — `data.process.enrich.geometry`

Joins user-provided shapefiles (neighborhoods, school districts, zoning, etc.) onto the universe by spatial intersection.

`geometry` is a list. Each entry is the ID of a dataframe loaded under `data.load.<id>`, or an object:

| Key         | Default             | Effect                                                                                               |
| ----------- | ------------------- | ---------------------------------------------------------------------------------------------------- |
| `id`        | (required)          | The loaded dataframe to join.                                                                        |
| `predicate` | `contains_centroid` | How a parcel is matched to a shape: the shape its centroid falls in (the only predicate so far). A parcel in no shape gets blanks; where shapes overlap, the first match wins. |
| `fields`    | every column        | Which of the layer's (loaded) fields to copy onto each parcel.                                       |

```json
"enrich": {
  "geometry": [
    "zoning",
    {"id": "school_zones", "predicate": "contains_centroid", "fields": ["school_zone"]}
  ]
}
```

- **Source** — `_enrich_df_spatial_joins` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py)
- **When to use** — your locality has area-based reference layers that aren't in the parcel data and you want them as parcel-level fields.

### 4.3 Overture building footprints — `data.process.enrich.overture`

Pulls building footprints from the Overture Maps dataset and aggregates them onto each parcel.

- **Source** — `_enrich_df_overture` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py)
- **When to use** — assessor data lacks building footprint counts/areas, or you want an external check on what's there.

### 4.4 Census enrichment — `data.process.enrich.census`

Spatial-joins parcels to US Census block groups and pulls demographic and income variables.

- **Activation** — set both the section and `census.enabled = true`
- **Requires** — a Census API key (see [config.md](config.md#configuring-us-census-api-access)), and the county's 5-digit `fips` code, in quotes
- **If the data can't be had** — a download that fails because the Census servers are busy or unreachable is tried 4 times, over about a minute. If it still fails, or there is no API key, the run stops and says why, because values modeled without these fields would differ from a run that has them. Two settings let it go on instead, with a message that is repeated at the end of the step:
    - `optional: true` — go on without Census data, whatever the reason it's missing.
    - `skip_without_key: true` — go on only if there is no API key. The example localities use this, so that they run before you have one. With a key, a failed download still stops the run.
- **Source** — `_enrich_df_census` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py)
- **When to use** — you want neighborhood demographics (median income, etc.) as model features.

### 4.5 Distance & proximity enrichment — `data.process.enrich.distances`

For each parcel, computes how close it is to features such as parks, water bodies, schools, transportation, the CBD, or individual landmarks. This is one of the most useful enrichments — and the most worth understanding in detail.

- **Activation** — presence of the `distances` key, **plus** `distances.enabled = true` (defaults to `false` at the inner level)
- **Source** — `_enrich_df_distances` and `_do_perform_distance_calculations_osm` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py)

#### Two ways to source the geometry

Each feature class gets its geometry from one of two sources, chosen per feature:

1. **OpenStreetMap (`osm: true`)** — OpenAVMKit downloads the feature geometries from OSM automatically, using the bounding box of your locality. Good for generic, well-tagged feature classes (parks, water bodies, schools, transportation networks, etc.) where OSM coverage is reliable.
2. **A user-supplied shapefile (`source: <id>`)** — Reference a dataframe you've already loaded under `data.load.<id>` (any GeoDataFrame with a `geometry` column will do). Use this when:
    - OSM coverage is poor or wrong for your locality
    - You have an authoritative jurisdiction-published shapefile (downtown polygons, school district boundaries, named landmarks)
    - The feature you care about isn't a standard OSM tag (specific employment centers, custom amenity zones, your own neighborhood polygons)

Set **either** `osm: true` **or** `source: "<id>"` per feature — they're alternatives, not combinable. If you provide neither, the enrichment will raise an error for that feature.

##### Worked example: mixing OSM and user shapefiles

```json
{
  "data": {
    "load": {
      "cbd": {
        "filename": "cbd_polygon.shp"
      },
      "employment_centers": {
        "filename": "employment_centers.shp"
      }
    },
    "process": {
      "enrich": {
        "distances": {
          "enabled": true,
          "__comment": "OSM-sourced features:",
          "parks": {
            "enabled": true,
            "osm": true,
            "max_distance": 2.0,
            "unit": "km",
            "store_top": true,
            "top_n": 3
          },
          "water_bodies": {
            "enabled": true,
            "osm": true,
            "max_distance": 5.0,
            "unit": "km"
          },
          "__comment2": "User-shapefile-sourced features:",
          "cbd": {
            "enabled": true,
            "source": "cbd",
            "max_distance": 8.0,
            "unit": "km"
          },
          "employment_centers": {
            "enabled": true,
            "source": "employment_centers",
            "max_distance": 5.0,
            "unit": "km",
            "store_top": true,
            "top_n": 5
          }
        }
      }
    }
  }
}
```

A real example of the user-shapefile pattern lives in [the us-nc-guilford settings](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/resources/examples/us-nc-guilford/settings.json) — Guilford County loads local shapefiles for `golf_courses`, `lakes`, `parks` and others, and references them via `source`.

#### What gets produced

For each configured feature class (e.g. `parks`), every parcel gets **three** columns:

| Column                         | Meaning                                                                                                                                |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| `dist_to_<feature>`            | Raw distance to the nearest instance, in the configured unit (default `km`). Past `max_distance` it is `NaN` (no measured distance) — regress on `proximity_to_` instead, which is defined everywhere. |
| `within_<feature>`             | Boolean: is the parcel within `max_distance` of any instance?                                                                          |
| `proximity_to_<feature>`       | `max(dist_to_<feature>) - dist_to_<feature>`. Past `max_distance`, falls to `0.0`. **Higher value = closer.**                          |

Plus a corresponding `log_dist_to_<feature>` (log transform of the raw distance) for use in models that benefit from log-distance.

> **OSM-sourced features get an `osm_` prefix.** When `osm: true`, the column names are `dist_to_osm_<feature>`, `within_osm_<feature>`, `proximity_to_osm_<feature>`, `log_dist_to_osm_<feature>`. Only `source:`-supplied features get the bare name. Reference the prefixed names in your models when the feature was pulled from OSM.

#### Distance vs. proximity — which to regress on?

**Prefer `proximity_to_<feature>` over `dist_to_<feature>` for regression.** Two reasons:

1. **Direction matches intuition.** A higher proximity means the parcel is closer to the feature. A higher distance means the parcel is farther. Most "amenity" effects (parks, transit, water) move *with* proximity and *against* distance, so the sign of the regression coefficient on proximity is positive in the natural direction. Easier to read, easier to debug.
2. **Built-in saturation past the "I no longer care" threshold.** With `max_distance` set, proximity falls to `0.0` for any parcel beyond that distance — but distance keeps climbing. In real markets, a park 50 ft away matters a lot; a park 5 miles away does not — and the *difference* between 5 miles and 10 miles matters even less. A linear regression on distance has to fit that flat tail; a regression on proximity gets it for free because the tail is already clipped to zero.

You can use either column (or both, or `log_dist_to_*`) in your modeling — the choice is yours. But proximity is almost always the better default.

#### Per-feature options

| Key            | Default          | Effect                                                                                                          |
| -------------- | ---------------- | --------------------------------------------------------------------------------------------------------------- |
| `enabled`      | `true`           | Toggle this specific feature.                                                                                   |
| `name` column  | (optional)       | For a `source` file: names the features, for `store_top` columns. Without one they're named `unnamed_<feature>`. A source file that fails stops the run with the reason; OSM features only warn. |
| `osm`          | `false`          | **Geometry source — option A.** Pull this feature's geometry from OpenStreetMap automatically.                  |
| `source`       | (none)           | **Geometry source — option B.** Reference the ID of a dataframe you've loaded under `data.load.<id>` (must contain a `geometry` column). Use this for jurisdiction-supplied shapefiles or anything OSM doesn't cover well. Mutually exclusive with `osm`. |
| `max_distance` | (none)           | Beyond this distance (in `unit`): `dist_to` is `NaN`, `proximity_to` falls to `0.0`. Strongly recommended — sets the "no longer care" threshold, and (see note below) lets the enrichment **skip the nearest-neighbor join entirely for parcels beyond range**, which is a large speed-up for sparse features. |
| `unit`         | `km`             | Distance unit. Affects every `dist_to` / `proximity_to` value for this feature.                                 |
| `store_top`    | `false`          | If `true`, also compute distances to the **top N individual named instances** (see below).                      |
| `top_n`        | `0`              | How many top instances to single out when `store_top` is true.                                                  |
| `sort_field`   | feature-specific | Field used to rank instances when picking the top N (e.g. `area` for parks, `length` for transportation).       |
| `type_field`   | feature-specific | Field used as a fallback name when an OSM feature has no `name` tag.                                            |

> Specify **either** `osm: true` **or** `source: "<id>"` per feature — not both, and not neither.

#### Performance — set `max_distance`

The cost of a distance feature is the nearest-neighbor spatial join over every parcel. When `max_distance` is set, the enrichment first finds the parcels that intersect the features buffered by `max_distance` and runs the join on **only those**; every other parcel is assigned `proximity 0` / `within False` without a join. For a *sparse* feature (e.g. rivers, with most of the jurisdiction beyond range) and especially for `store_top` named-feature columns (each named feature is tiny), this skips the vast majority of the work. So always set `max_distance` — it's both a modeling threshold and the main performance lever. (Parcels are also projected to the distance CRS once and reused across all features, so adding more feature classes is comparatively cheap.)

#### Distance to specific named features — `store_top` + `top_n`

By default, `dist_to_parks` is the distance to the *nearest* park — any park. But often you want to know about specific parks individually: "how far to Central Park" is a very different signal from "how far to the nearest pocket park."

Set `store_top: true` and `top_n: N` to additionally produce **per-named-feature** columns:

```json
"parks": {
  "enabled": true,
  "osm": true,
  "max_distance": 5.0,
  "store_top": true,
  "top_n": 3
}
```

This produces, in addition to the standard `dist_to_osm_parks` / `within_osm_parks` / `proximity_to_osm_parks` (note the `osm_` prefix because `osm: true`):

- `dist_to_osm_parks_<name>` and `proximity_to_osm_parks_<name>` for each of the top 3 parks (ranked by `sort_field`, default `area` for parks, so largest first). For `source:`-supplied features the prefix is omitted (e.g. `dist_to_parks_<name>`).

Names come from the OSM `name` tag when present (cleaned for use as a column name); otherwise they fall back to `<type_field_value>_<index>` (e.g. `park_5`).

Use this when individual landmarks are likely to drive value differently from each other — flagship parks, major employers, named transit stations — and you want the model to fit a separate coefficient per landmark.

#### Default feature classes

Six feature classes ship with sensible defaults baked in (you can still override). When you list one of these names, you don't need to specify `sort_field` or `type_field`:

| Feature        | `sort_field` | `type_field` | `store_top` default |
| -------------- | ------------ | ------------ | ------------------- |
| `coastline`    | `length`     | `natural`    | `false`             |
| `water_bodies` | `area`       | `water`      | `true`              |
| `transportation` | `length`   | `highway`    | `false`             |
| `educational`  | `area`       | `amenity`    | `true`              |
| `parks`        | `area`       | `leisure`    | `true`              |
| `golf_courses` | `area`       | `leisure`    | `true`              |

Any other feature name (e.g. `cbd`, `airport`, `university`) is also supported — just provide the configuration explicitly.

#### When to use

- Your value model treats proximity to landmarks (parks, water, transit, the CBD) as a real driver of price.
- You have a small set of known specific landmarks that matter individually (use `store_top` + `top_n`).
- You want a regression-friendly proximity feature that saturates past a sensible "I no longer care" threshold (set `max_distance`).

### 4.6 Building permits — `data.process.enrich.permits`

Joins permit records onto parcels and sales to detect (a) teardown sales — sales where the buyer demolishes the existing structure shortly after — and (b) recent renovations that explain otherwise-anomalous prices. Solves a class of outliers no model-side trick can: an old small house in an expensive area selling for "land + future construction" money rather than "house" money.

- **Activation** — `data.process.enrich.permits.sources` is a non-empty list, AND each named source must be present in `data.load`.
- **Source** — `_enrich_permits` / `_process_permits_sales` / `_process_permits_univ` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py).

#### Required columns in each permits source

The dataframe loaded under `data.load.<source_id>` (after column renaming) must contain:

| Field | Type | Meaning |
| --- | --- | --- |
| `key` | string | Parcel key — must match the universe `key`. |
| `date` | datetime | Permit issue date. Must be a real datetime dtype, not a string. |
| `is_teardown` | bool | True for demolition permits. |
| `is_renovation` | bool | True for additions / alterations / major remodels. |
| `renovation_txt` | string (optional) | Human-readable label for the renovation (logged for diagnostics). |
| `renovation_num` | int (optional) | Severity score for the renovation. **`3` = major** (significant enough to reset effective year built); lower values mean less. |

Multiple sources can be listed under `sources`; they're concatenated before processing.

#### What it produces

Sales-side fields (added to the sales dataframe):

| Field | Type | Set by |
| --- | --- | --- |
| `is_teardown_sale` | bool | True if a demolition permit was issued within `max_days_to_demo` (default 365) **after** the sale date — i.e. the buyer purchased the parcel and then demolished. |
| `demo_date` | datetime | The matched demolition date (must be *after* the sale). |
| `days_to_demo` | int | Days from sale to demolition (positive). |
| `vacant_sale` | bool | **Automatically set to True for `is_teardown_sale` rows.** This is the key behavior — teardown sales get reclassified as vacant-land sales for training, since the buyer paid for the lot, not the house. |

Sales of *already-demolished* parcels (sale_date > demo_date) are intentionally **not** flagged here — those are pre-cleared lot sales, which most jurisdictions already label as `Land` or `Vacant` in their sale-type field. They reach `vacant_sale=True` through that path, not through this enrichment.

Universe-side fields (added to the universe dataframe):

| Field | Type | Set by |
| --- | --- | --- |
| `last_permit_was_teardown` | bool | True if the parcel's most recent permit (before the valuation date) was a demolition. |
| `demo_date` | datetime | Date of that demolition. |
| `reno_date` | datetime | Date of the most recent significant renovation before the valuation date. |
| `days_to_reno` | int | Days from valuation date back to that renovation (negative). |
| `renovation_num` | int | Severity of that renovation. |
| `renovation_txt` | string | Label of that renovation. |

If `calc_effective_age: true`, the universe-side step ALSO recomputes `bldg_effective_year_built`: parcels with a `renovation_num == 3` (major) renovation have their effective year set to the renovation year. Use this when you trust the permit data more than the assessor's effective-year field.

#### Settings

| Key | Default | Meaning |
| --- | --- | --- |
| `sources` | `[]` | List of dataframe IDs (must each be loaded under `data.load`). |
| `max_days_to_demo` | `365` | A sale is flagged as a teardown only if a demolition permit follows within this many days. Loosen for slow markets, tighten if you have lots of demos that aren't sale-related. |
| `calc_effective_age` | `false` | Recompute `bldg_effective_year_built` from major renovations. |

#### Worked example

```json
{
  "data": {
    "load": {
      "permits": {
        "filename": "permits.csv",
        "dupes": "auto",
        "load": {
          "key": "REID",
          "date": ["ISSUE_DATE", "datetime", "%Y-%m-%d"],
          "is_teardown": "is_teardown",
          "is_renovation": "is_renovation",
          "renovation_txt": "WORK_CLASS",
          "renovation_num": "renovation_num"
        }
      }
    },
    "process": {
      "enrich": {
        "permits": {
          "sources": ["permits"],
          "max_days_to_demo": 540,
          "calc_effective_age": true
        }
      }
    }
  }
}
```

#### Common pitfalls

- **PIN ≠ REID.** Many jurisdictions key permits on `PIN` (the parcel identifier number) but assessor data on `REID` (a sequential real-estate ID). You'll likely need to join PIN → REID via your parcels file before producing the permits CSV. Once produced, the `key` field in the permits dataframe must match whatever your universe uses.
- **`is_teardown` / `is_renovation` are NOT in raw permit data.** Your jurisdiction publishes `PERMIT_TYPE`, `WORK_CLASS`, or text descriptions. You must classify these into the booleans before loading. A small preprocessor that reads the raw permits and emits a clean CSV is the path of least resistance.
- **Date alignment.** `date` must be parsed as a real datetime by pandas before reaching the enricher. Spell out the format string in `data.load.<source>.load.date` (e.g. `["ISSUE_DATE", "datetime", "%Y-%m-%d %H:%M:%S"]`) — incorrect parsing silently produces `NaT` and the enricher will skip those rows.
- **Effective age leakage risk.** If you set `calc_effective_age: true` AND your training data already had `bldg_effective_year_built` from the assessor, you may be replacing one signal with another — verify the new field is sensibly distributed before keeping the override.

- **When to use** — your jurisdiction publishes a permit feed and (a) you want to detect teardown sales for training, or (b) you want to control for permitted renovations.

### 4.7 OpenStreetMap streets — `data.process.enrich.streets.enabled`

Adds OSM-derived street-network features to each parcel: frontage broken down by street class (motorway, primary, residential, …), street speed limits, lane counts, plus a Somers-unit-normalized land area derived from frontage and depth.

- **Default** — `false`
- **Source** — `enrich_df_streets` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py)
- **Performance** — this step is **computationally expensive**. It can take a long time to run on a large locality the first time. However, the result is cached and does not need to be regenerated unless the locality's parcel geometry changes. Plan accordingly: budget time for the first run, and don't worry about subsequent runs.

### 4.8 Spatial lag — `data.process.enrich.spatial_lag`

For each parcel, computes neighborhood averages of selected fields (sale price, building age, floor-area ratio, bedroom density, etc.). Produces dozens of `spatial_lag_*` columns that capture local context not encoded in categorical location fields.

- **Source** — `enrich_sup_spatial_lag` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py)
- **When to use** — when you want models to see neighborhood smoothing of key signals, especially price.

#### Number of nearest neighbors (`k`)

The neighborhood average is over the parcel's **k nearest training-set sales**. Two knobs control `k`, depending on which family of spatial-lag column is being computed:

- **`data.process.enrich.spatial_lag.sale_price`** — `k` for the sale-price-flavor lags (`spatial_lag_sale_price`, `spatial_lag_sale_price_vacant`, plus the per-land and per-improvement variants). Default `5`.
- **`data.process.enrich.spatial_lag.fields`** — dict mapping field name to its own `k` for the non-price lags (building age, finished area, quality/condition num, FAR, bedroom density, etc.). Anything not listed uses the built-in default of `5`.

```json
{
  "data": {
    "process": {
      "enrich": {
        "spatial_lag": {
          "sale_price": 10,
          "fields": { "bldg_age_years": 7 }
        }
      }
    }
  }
}
```

Increasing `k` smooths more (broader neighborhood); decreasing it sharpens (more local). If a model group has `k+1` or fewer training sales, its sale-price lags are written as `0` for every parcel (with a warning) rather than failing; a model would read that `0` as a real neighborhood price, so leave such lags out of that group's models or let it sample from another group (`model_groups.<group>.sample_from`).

#### Computing only the lags you list (`only`)

By default every spatial lag is computed: the four sale-price lags (the price, and per area of building, per area of land, and for vacant land) and the built-in characteristic lags (finished area, land area, floor area ratio, bedroom density, age, effective age, quality and condition num), plus anything in `fields`. Set `only: true` to compute exactly the ones you list, and no other:

- **`data.process.enrich.spatial_lag.only`** — `true`: only the lags named in `sales` and `fields`. Default `false` (every lag, as above).
- **`data.process.enrich.spatial_lag.sales`** — with `only: true`, which sale-price lags to compute: any of `"price"`, `"price_impr"`, `"price_land"`, `"price_vacant"`. The names don't include the price field, so they read the same with or without time adjustment; the columns are named as always (`spatial_lag_sale_price_time_adj_impr_sqft`…), each with its `_confidence` column. Absent with `only: true`: none. Ignored without `only`. An unknown name stops the run, listing the four.
- **`fields`**, with `only: true`, is then the complete list of characteristic lags; the built-in ones aren't added. `floor_area_ratio` and `bedroom_density` are worked out only if listed. A listed field the data doesn't have is warned about and skipped.

```json
{
  "data": {
    "process": {
      "enrich": {
        "spatial_lag": {
          "only": true,
          "sales": ["price", "price_impr"],
          "fields": { "bldg_age_years": 5, "land_area_sqft": 5, "bldg_quality_num": 5 },
          "model_groups": { "single_family": { "sample_from": ["single_family"] } }
        }
      }
    }
  }
}
```

The `spatial_lag` model needs `"price"` (`"price_vacant"` for vacant models) and `spatial_lag_area` needs `"price_impr"` and `"price_land"`: with `only: true` and those left out, the model stops with an error naming what to add to `sales`.

### 4.9 Spatial inference (gap fill) — `data.process.enrich.infer`

Fills missing values for selected fields using geospatial patterns from nearby parcels. Runs after all other enrichments so it can use enriched fields as predictors.

- **Activation** — presence of the `infer` key
- **Source** — `_enrich_spatial_inference` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py); model orchestration in [openavmkit/inference.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/inference.py)
- **When to use** — you have systematically missing data on subsets of parcels and "this parcel probably looks like its neighbors" is a defensible assumption.

#### Per-field model config

Each entry under `infer` is keyed by the field to be filled, and its value is the model config for that field. The supported sub-keys are:

| Key | Type | Effect |
| --- | --- | --- |
| `model.type` | string | Required. One of `ratio_proxy`, `random_forest`, `lightgbm`, `xgboost`, `ensemble`. |
| `model.proxies` | list of strings | Predictor fields used by the inference model. |
| `model.locations` | list of strings | Location fields to group by (e.g. `["neighborhood", "market_area"]`). If omitted, OpenAVMKit emits a warning and runs inference as a single global group. To run global-only without the warning, set this to `[]` explicitly. |
| `model.group_by` | list of strings | (`ratio_proxy` only) Additional grouping fields combined with each location. |
| `model.interactions` | list | (tree-based and ensemble) Variable-interaction config. |
| `filters` | list | Filter expressions limiting which rows to predict for. |
| `fill` | list | List of follow-up fields to fill from the inferred values. |

```json
{
  "data": {
    "process": {
      "enrich": {
        "infer": {
          "bldg_area_finished_sqft": {
            "model": {
              "type": "lightgbm",
              "proxies": ["bldg_area_footprint_sqft", "land_area_sqft"],
              "locations": ["neighborhood", "market_area"]
            }
          }
        }
      }
    }
  }
}
```

### 4.10 Reference table joins — `data.process.enrich.ref_tables`

Joins a separately-loaded "reference" dataframe onto your universe (or sales) by a key match. Unlike a spatial join, this is a plain SQL-style left join on a column you specify on each side. Use it when one of your loaded `data.load.<id>` files is a small lookup table — code → description, code → category, zoning short-name → long-name — and you want to add one or more of its columns to every parcel that matches.

- **Activation** — presence of the `ref_tables` key with a non-empty `universe` or `sales` list. No `enabled` flag.
- **Source** — `_perform_ref_tables` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py); invoked from `_enrich_df_basic` for both the universe and sales dataframes.
- **When to use** — your assessor data uses coded values (1-character `LAND_CLASS`, numeric `TYPE_AND_USE`, jurisdiction-specific zoning codes) and you want a readable label or a higher-level category as a separate column, especially when the lookup adds **more than one field per code** (where a `calc` block's `map` operator would need one calc per added field). Also when the same lookup is shared between universe and sales.

#### Schema

```json
{
  "data": {
    "process": {
      "enrich": {
        "ref_tables": {
          "universe": [
            {
              "id": "ref_land_class",
              "key_ref_table": "land_class_code",
              "key_target": "land_class",
              "add_fields": ["land_class_desc", "land_class_category"]
            }
          ],
          "sales": []
        }
      }
    }
  }
}
```

The `universe` and `sales` keys are **lists** of ref-table entries — one entry per join you want to perform — applied to the universe and sales dataframes respectively. Either or both may be present; an empty/missing list means "no ref-table joins for that side." Each list element has these keys:

| Key | Required | Effect |
| --- | --- | --- |
| `id` | yes | The `data.load.<id>` key of the reference dataframe. The dataframe must already be loaded. |
| `key_ref_table` | yes | Column in the reference dataframe to match on. |
| `key_target` | yes | Column in the universe (or sales) dataframe to match on. May be the same as `key_ref_table` (in which case the join is on a single shared column name). |
| `add_fields` | yes | List of column names from the reference dataframe to add. Must be non-empty. None of these names may already exist in the target — this is enforced and raises a `ValueError`. |

#### Mechanics

1. The reference dataframe is loaded like any other through `data.load.<id>` — give it a `filename`, `dupes`, and `load` mapping. It does not need a `key` column; it only needs `key_ref_table` and the `add_fields`.
2. During basic enrichment, OpenAVMKit pulls just `[key_ref_table] + add_fields` from the reference frame and does a left merge onto the target on `key_target == key_ref_table`. When the two key column names match, a single-column merge is used; when they differ, the `key_ref_table` column is dropped from the result so only the renamed `key_target` remains.
3. Unmatched rows in the target keep `NaN` in the new `add_fields` columns. Decide a fill rule for them in `data.process.fill` if those fields will feed modeling.

#### Worked example

A jurisdiction's parcels file uses 1-character land class codes (`R`, `V`, `N`, `C`, …). You want both a readable description and a higher-level category for filtering and reporting. Build a small CSV at `in/ref_land_class.csv`:

```csv
land_class_code,land_class_desc,land_class_category
R,Residential <10ac homesite,Residential
V,Vacant,Vacant
N,Condo,Residential
C,Commercial,Commercial
```

Load it as a regular table and reference it:

```json
{
  "data": {
    "load": {
      "parcels": {
        "filename": "parcels.csv",
        "load": {
          "key": ["REID", "string"],
          "land_class": "Land_classification"
        }
      },
      "ref_land_class": {
        "filename": "ref_land_class.csv",
        "dupes": "auto",
        "load": {
          "land_class_code": "land_class_code",
          "land_class_desc": "land_class_desc",
          "land_class_category": "land_class_category"
        }
      }
    },
    "process": {
      "enrich": {
        "ref_tables": {
          "universe": [
            {
              "id": "ref_land_class",
              "key_ref_table": "land_class_code",
              "key_target": "land_class",
              "add_fields": ["land_class_desc", "land_class_category"]
            }
          ]
        }
      }
    }
  }
}
```

Every parcel now gets `land_class_desc` and `land_class_category` filled in from the matching ref row.

#### `ref_tables` vs `calc` `map`

These overlap: both can convert a code to a label. Pick by table size and number of added fields.

- **`calc` with `map`** ([calc_reference.md](calc_reference.md)) is best when the mapping is small and inline-readable, and you only need *one* derived column. Each `map` invocation adds one column; doing several requires several `calc` entries that all repeat the same mapping dictionary.
- **`ref_tables`** is best when the lookup is large enough that a CSV is more maintainable than inline JSON, when **multiple columns** come from the same lookup (e.g. both `_desc` and `_category` from the same code), or when the same mapping needs to apply to both `universe` and `sales`.

The two mechanisms are not mutually exclusive — use whichever fits per case in the same settings file.

#### Common errors

| Error | Cause |
| --- | --- |
| `ValueError: No 'id' / 'key_ref_table' / 'key_target' / 'add_fields' found in ref table.` | One of the four required entry keys is missing from a list element. |
| `ValueError: Ref table '<id>' not found in dataframes.` | The `id` doesn't match any loaded `data.load.<id>` entry. Check spelling and that the table is actually being loaded. |
| `ValueError: Key field '<col>' not found in ref table '<id>'.` | `key_ref_table` doesn't exist in the loaded reference dataframe. Likely you didn't map it through that table's `load` block. |
| `ValueError: Target field '<col>' not found in base dataframe` | `key_target` doesn't exist on the universe/sales after merge. Common cause: the field is created later by enrichment or `calc`, but `ref_tables` runs *first* during basic enrichment, so the column has to exist by load-and-merge time. |
| `ValueError: Field '<col>' already exists in base dataframe.` | One of `add_fields` collides with an existing column. Either remove the conflict from `add_fields` or rename it in the reference table's `load` block. |

### 4.11 USGS elevation (DEM) — `data.process.enrich.dem`

Fetches USGS 3DEP digital-elevation-model tiles for the locality's bounding box, mosaics and reprojects them to a local UTM CRS, derives a slope raster, and computes per-parcel zonal statistics (mean/stdev elevation, mean slope).

- **Activation** — presence of the `dem` key, **plus** `dem.enabled = true` (defaults to `false`).
- **Requires** — `rasterio` and `seamless-3dep` (both in `requirements.txt`). These are imported lazily, so a stale environment that hasn't been synced will produce **no** elevation columns. The step now warns loudly and tells you to run `pip install -r requirements.txt` rather than failing silently.
- **Coverage** — USGS 3DEP covers CONUS, AK, HI, and PR. Parcels whose bounding box falls outside that footprint warn-and-skip.
- **Source** — `_enrich_df_dem` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py); `DEMService` in [openavmkit/utilities/dem.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/dem.py).
- **When to use** — terrain plausibly drives value (hillside views, flood-prone lows vs. ridges, buildable vs. steep lots) and isn't already captured by your assessor fields. Pairs well with a flood-hazard `spatial_join` layer.

#### Settings

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Master switch for the step. |
| `resolution_m` | `10` | 3DEP resolution in meters; one of `10`, `30`, or `60`. |

```json
{
  "data": {
    "process": {
      "enrich": {
        "dem": {
          "enabled": true,
          "resolution_m": 10
        }
      }
    }
  }
}
```

#### Fields added

The unit suffix is `ft` for imperial localities and `m` for metric (driven by `locality.units`).

| Field | Meaning |
| --- | --- |
| `elevation_mean_<unit>` | Mean parcel elevation. |
| `elevation_stdev_<unit>` | Within-parcel standard deviation of elevation ("bumpiness"). |
| `slope_mean_deg` | Mean parcel slope, in degrees. |

These auto-classify as **land-numeric** via the settings template's `field_classification`, so they're available to models without adding `field_classification` entries yourself. The first run downloads and caches the DEM tiles under the locality's `cache/dem/` folder; subsequent runs reuse them.

---

### 4.12 Condo resolution — `data.process.condos`

OpenAVMKit models **one row per parcel**, and every row must have geometry or it is dropped. Condominium units break this: the assessment unit (the condo account) usually has **no polygon of its own** — it physically sits inside a shared building/land parcel. This step brings condo units into the universe by *borrowing* their building's footprint polygon, so they enrich, group, and model like any other parcel.

- **Activation** — `data.process.condos.enabled: true`. No-op otherwise.
- **Source** — `resolve_condos` in [openavmkit/condos.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/condos.py), called at the top of `process_data` **before** the universe merge / geometry attach.

It does four things, all reusing existing machinery:

1. **Link** each condo unit to a building/shared parcel.
2. **Borrow geometry** — append a row to `geo_parcels` keyed by the unit, with the building's polygon as its geometry. Because the universe geometry attach de-dupes by *key, not geometry*, many units can share one polygon. And because every spatial enrichment (DEM, census, distances, basic-geo, Overture) is centroid-derived, **all units in a building inherit identical "shared-parcel" amenities for free** — no copy step.
3. **Group** — write `condo_group` (the building id), analogous to a neighborhood. It's auto-registered as a categorical location, so it works in ratio-study breakdowns, equity/sales-scrutiny clustering, and local-ensemble selection. Tame its cardinality with `collapse_sparse_categories` + `output_field` (see §5.4).
4. **Allocate land** — write a per-unit `land_area_alloc_sqft` (and overwrite condos' `land_area_sqft` with it, so the standard land feature is per-unit rather than the whole footprint).

#### Schema

```json
"data": {
  "process": {
    "condos": {
      "enabled": true,
      "select": ["isin", "bldg_type", ["CONDOMINIUM", "Commercial Condo"]],
      "link": { "method": "id_prefix", "id_field": "parcel_num", "prefix_len": 9, "from": "geo_parcels" },
      "group_field": "condo_group",
      "borrow_geometry": true,
      "land_share": { "method": "field", "field": "land_area_sqft" },
      "inherit": ["zoning", "school_district"]
    }
  }
}
```

| Key | Meaning |
| --- | --- |
| `select` | A filter expression (same DSL as `modeling.model_groups.*.filter`) selecting which universe rows are condo units. |
| `link.method` | How to find each unit's building polygon. `id_prefix`: units whose `id_field` (e.g. `parcel_num`) share a prefix of length `prefix_len` belong to one building; the largest polygon with that prefix in `from` is the representative. `parent_id`: `link.parent_field` names the building/shared-parcel key directly. `spatial`: point-in-polygon (not yet implemented). |
| `group_field` | Output column holding the building id. Default `condo_group`. |
| `borrow_geometry` | If true, inject the building polygon as the geometry of units that lack one. |
| `inherit` | Optional. Fields each unit takes from the parcel it's on, after the universe merge, where its own is blank: the land's and the location's (zoning, a school district, a neighborhood column), which the shape doesn't bring. The unit's own value wins. A field no parcel has is skipped with a warning. Unset: nothing is copied. |
| `land_share.method` | `field`: copy a legible per-unit land field. `floor_area`: pro-rate — `alloc = (unit_floor / building_total_floor) × building_polygon_area`, summing the building's units back to the parcel. |

#### Fields added

| Field | Meaning |
| --- | --- |
| `condo_group` | Building/shared-parcel id (the resolved link target). |
| `land_area_alloc_sqft` (`_sqm`) | Per-unit allocated land area; also written to `land_area_sqft` for condos. |
| `geometry_borrowed` | `True` on rows whose geometry was borrowed (audit flag). |

These three default field names ship in the settings template's `field_classification`, so default-named condo jobs need **no** per-jurisdiction `field_classification` entries (they auto-classify across all notebooks). Whether `condo_group` is also a *location* stays a per-jurisdiction choice — add it to `field_classification.important.locations` to use it in breakdowns/ensembles. If you rename `group_field`, declare the custom name in your `settings.json` `field_classification` yourself (the affordance auto-registers it in-memory and warns, but settings reload fresh each notebook, so the in-memory registration does not persist).

> **Cache note:** Adding or removing condos changes the universe row set, which invalidates the enrichment cache (it hard-errors on mismatch rather than silently recomputing). Clear the locality's `cache/` folder after first enabling/disabling condos — see §8.5.

#### Beyond condos — the sub-parcel pattern

Condos are one instance of a more general situation: **the valuation unit is finer than the geometry.** The same shape recurs with timeshare interests, leasehold/ground-lease units, mobile-home pads in a park, and any "many assessment accounts on one physical parcel" arrangement. The coherent way to model these in a one-row-per-parcel framework is always the same three moves — and they're exactly what `data.process.condos` does, so reach for it (with the appropriate `link.method`) rather than dropping the rows or inventing a bespoke script:

1. **Borrow** the parent/shared parcel's geometry so the unit survives and inherits its location-based amenities.
2. **Group** the units with a shared id (`condo_group`) so they can be analyzed and modeled as a cohort.
3. **Allocate** the shared land to each unit (legible per-unit field, else floor-area pro-rate) so land size is per-unit, not the whole parcel.

What you generally *cannot* recover this way is **within-structure vertical position** (which floor a unit is on, view): borrowed geometry is the ground footprint, identical for every unit in the building, and most assessor extracts have no floor field. That's usually an acceptable loss — the dominant locational signal is *which building / where on the map*, which the borrowed footprint captures — but be explicit about it rather than assuming a floor effect is in the data.

### 4.13 Frontage along shapes — `data.process.enrich.frontage`

Tags every parcel with **how much of it fronts on a set of shapes**: a waterbodies layer, a coastline, a golf course, a park, a greenbelt. The shapes can be your own file, or OpenStreetMap's — including a built-in **waterfront** entry that sorts OpenStreetMap's water into ocean, bay, canal, river and lake ([below](#built-in-openstreetmap-waterfront)). Where the distance enrichment (§ 4.5) answers "how far is this parcel from water?", this answers "how many feet of water does this parcel actually sit on?" — a waterfront lot and the lot behind it are a few feet apart in distance, and worlds apart in value.

- **Activation** — presence of the `frontage` key, **plus** `frontage.enabled = true` (defaults to `false`)
- **Source** — `_enrich_df_frontage` / `enrich_df_frontage` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py); the geometry is `calc_shape_frontage` in [openavmkit/utilities/frontage.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/frontage.py)
- **Performance** — a minute or so for 560,000 parcels against a county's open-water polygons; about seven for the same parcels against everything OpenStreetMap has there, ditches included. Cached per entry; the cache is rebuilt when the entry's settings or its shapes change.

#### How it works

It is the street-frontage algorithm (§ 4.7), pointed at arbitrary shapes instead of road centerlines:

1. Sample points are laid along the **perimeter** of every shape, one every `spacing` meters.
2. From each point a ray of `max_ray_length` meters is cast **away from the shape**: outward from a polygon (including outward from its holes, so the lots on an island front on the lake around it), and to both sides of a line.
3. Each ray credits **the first parcel it meets**. A parcel's frontage is the length of perimeter credited to it. (Two exceptions, for [shore strips](#lots-behind-a-shore-strip) and [condominiums](#condominiums-and-other-overlapping-parcels), are described below.)

What follows from that:

- **The lot behind a waterfront lot gets nothing**, however close it is: the ray stops at the first parcel, unless that parcel is only a strip (`through_depth`).
- **A gap between the shape and the parcel is bridged** as long as it is shorter than `max_ray_length`: a seawall, a beach, a strip of unparcelled right-of-way, a shoreline drawn a few meters off. If a *parcel* fills that gap (a common-area strip along the bank, say), that parcel gets the frontage and the lots behind it do not — which is true to the ground, but worth knowing.
- **A lot platted out into the water** (to the canal's centerline, as many canal lots are) is credited directly, wherever the shape's edge crosses it.
- **A parcel that *is* the water** — a canal right-of-way parcel, a submerged lot — would otherwise be the first thing every ray meets and swallow all the frontage. Any parcel more than `max_overlap_frac` inside the polygon shapes is treated as part of the shape instead: it gets no frontage and rays pass through it.
- **One body mapped as several polygons** (a long canal in sections, a river meeting a bay) has seams where the pieces touch. Seams are not shore, and cast no rays; `close_gaps` extends that to pieces that almost touch.
- **Lines and polygons can be mixed.** A stretch of line lying inside or along a polygon is dropped as a duplicate of the polygon's edge, and a line running through a parcel counts that stretch once, not once per side.

#### Settings

Each key under `frontage` other than `enabled` is one set of shapes. Its id names the output columns.

```json
{
  "data": {
    "load": {
      "waterbodies": {
        "filename": "waterbodies.shp",
        "load": { "WB_TYPE": "WB_TYPE", "WB_NAME": "WB_NAME" }
      },
      "golf": { "filename": "golf_courses.parquet" }
    },
    "process": {
      "enrich": {
        "frontage": {
          "enabled": true,
          "waterfront": {
            "source": "waterbodies",
            "type_field": "WB_TYPE",
            "type_map": { "GULF OF MEXICO": "gulf", "SALTWATER CANAL": "canal", "FRESHWATER CANAL": "canal" },
            "name_field": "WB_NAME"
          },
          "golf_course": { "source": "golf" }
        }
      }
    }
  }
}
```

| Key | Default | Meaning |
|---|---|---|
| `source` | — | Id of a dataframe loaded under `data.load.<id>` holding the shapes: any file with geometry (shapefile, GeoPackage, GeoParquet), polygons and/or lines, in any CRS. Set either this or `osm`. |
| `osm` | `false` | `true` to take the shapes from OpenStreetMap instead of a file. The id `waterfront` is built in ([below](#built-in-openstreetmap-waterfront)); any other id also needs `osm_tags`. Output columns are prefixed `osm_`. |
| `osm_tags` | none | With `osm`: the OpenStreetMap tags to fetch, e.g. `{"leisure": ["golf_course"]}`. The features' `name` becomes the `name_field`. |
| `enabled` | `true` | Set `false` to skip this entry. |
| `type_field` | none | A column of the shapes saying what kind each is (gulf / bay / canal / lake …). Frontage is then also broken out per type. Values are turned into column-safe slugs (`"Lake / Pond"` → `lake_pond`); missing values become `other`. |
| `type_map` | none | Renames or merges raw `type_field` values before they are slugged, e.g. to fold several canal codes into one `canal` type. Values not listed are kept as they are. |
| `name_field` | none | A column of the shapes holding each one's name. The parcel is then tagged with the name of the shape it fronts on most. |
| `review_field` | none | A column of the shapes saying why a shape's type is in doubt (any text; blank where it is not). Parcels that mostly front on such shapes carry the reason in `<id>_review`: see [Flagging doubtful parcels](#flagging-doubtful-parcels-for-review). |
| `review_share` | `0.5` | Share of a parcel's frontage on its main type that must come from doubtful shapes for the parcel to be flagged. |
| `mixed_share` | `0.333` | A parcel is flagged `mixed_types` when types other than its main one make up at least this share of its frontage. |
| `min_frontage` | `3.0` | **Meters.** A parcel with less total frontage than this is treated as having none: it discards lots that merely touch the shape at a corner. |
| `max_ray_length` | `25.0` | **Meters.** The widest gap between the shape's edge and a parcel that still counts as fronting. Raise it where the shapes are loosely drawn or a wide beach lies between the two; lower it to be stricter. |
| `spacing` | `1.0` | **Meters** between sample points. Frontage is accurate to roughly one spacing per corner; smaller is slower. |
| `max_overlap_frac` | `0.5` | Parcels with more than this share of their area inside the shapes are treated as part of the shape (a parcel that *is* the canal, a lot platted out into the lake): they are credited with the shore that lies inside them, and rays pass through them to the parcels behind. `1.0` turns the rule off. |
| `through_depth` | `15.0` | **Meters.** A ray that enters a parcel no deeper than this also credits the parcel behind it: see [Lots behind a shore strip](#lots-behind-a-shore-strip). `0` makes every ray stop at the first parcel. |
| `share_common_land` | `true` | Give a parcel with no frontage of its own the frontage of the larger parcel it lies inside: condominium units on their common land. See [Condominiums](#condominiums-and-other-overlapping-parcels). |
| `close_gaps` | `0.5` | **Meters.** Shapes closer together than about twice this are treated as touching. |
| `line_sides` | `"both"` | For line shapes: cast rays to `"both"` sides, or only to the `"left"` or `"right"` of the direction each line is drawn in. Use one side when your lines are drawn with a known side facing the parcels, so a ray is not cast across a narrow channel onto the far bank's lots. Coincident lines (the same line listed twice) are counted once either way. |
| `ray_length_field` | none | A column of the shapes giving each shape its own ray length in meters, overriding `max_ray_length` for it: for when some shapes sit further from their parcels than others. |
| `line_sides_field` | none | A column of the shapes giving each line its own `line_sides` (`"both"`, `"left"` or `"right"`), for a file that mixes one-sided lines (a shoreline) with two-sided ones (the centerline of a ditch). Shapes with no value use `line_sides`. |
| `share_field` | none | A true/false column of the shapes saying whether frontage on each shape is passed on by `share_common_land`, for when units should share some shapes' frontage and not others'. Shapes with no value are shared. The built-in waterfront sets this itself, from `share_types`. |

Lengths in the *settings* are always meters, as for street frontage. The *output* is in your locality's unit (`locality.units`): feet for imperial, meters for metric.

#### What you get

For an entry with id `<id>` (shown for `waterfront`, imperial):

| Column | Kind | Meaning |
|---|---|---|
| `<id>_frontage_ft` | numeric | Total frontage. `0` for parcels with none. |
| `is_<id>` | boolean | Whether the parcel fronts on the shapes at all (`is_waterfront`). |
| `<id>_<type>_ft` | numeric | Frontage on each type (`waterfront_canal_ft`, `waterfront_gulf_ft`, …). One column per type present in the shapes, `0` where the parcel has none. Only with `type_field`. |
| `<id>_type` | categorical | The type the parcel has the most frontage on; `NONE` for parcels with no frontage. Only with `type_field`. |
| `<id>_name` | categorical | Name of the shape the parcel has the most frontage on; `UNNAMED` if that shape has no name, `NONE` for parcels with no frontage. Only with `name_field`. |
| `<id>_review` | categorical | Why the parcel deserves a second look, or `NONE`: see [Flagging doubtful parcels](#flagging-doubtful-parcels-for-review). |

Nothing is ever left missing, so these need no `data.process.fill` rule. All of them are **classified automatically as land fields** (numeric / boolean / categorical as above): the column names depend on your ids and your shapes' types, so they are derived from the `frontage` settings rather than listed in `field_classification`. Add them to a model's `ind_vars` like any other field.

An id that would produce a column the data already has is an error; pick another id.

#### Lots behind a shore strip

The lots that look onto a lake are very often not the first parcel back from the water. Between them and it lies a strip a few meters deep — a lake bank or drainage easement owned by the homeowners' association, a seawall, a beach or a boardwalk held in common — and a ray that stopped at the first parcel would give the whole shore to that strip and nothing to the lots. So a ray that enters its first parcel **carries on for up to `through_depth` meters** (15 by default), and if it enters a second parcel in that distance, credits that one too. Both get the frontage. Only one parcel is ever passed through, and the second must still lie within `max_ray_length` of the shape.

This is deliberately generous: the aim is that no parcel that fronts on the shape is left without frontage. The price is that some second-row parcels get in — behind a strip that really is someone's narrow lot, or the corner of one — so every parcel that got most of its frontage this way is marked `behind_parcel` in `<id>_review`, to be checked or filtered out. On Lee County, FL it raised the share of the assessor's lake-front lots that were found from 59% to 78%. Of the `behind_parcel` lots there that the assessor records no water for, a check against aerial photographs found about three in four to be on the water or to have only open common ground between them and it.

#### Condominiums and other overlapping parcels

Parcel layers draw condominiums in ways that defeat a ray looking for "the first parcel": the units of a tower are **stacked** on one footprint, a dozen or a hundred parcels with the same shape; and the footprints usually sit **inside** a larger parcel, the condominium's common land, which is the thing that actually touches the water. Three rules deal with it, and they apply to any parcels that overlap this way:

1. **Stacked parcels are reached together.** Parcels a ray enters at the same place are not in each other's way; every unit on the footprint is credited.
2. **A parcel is not in the way of the parcels inside it.** A ray crosses the common land to the footprints within it, however deep the land in front of them is (up to the ray's length). The common land is credited too. "Inside" means at least 90% within a parcel at least half as large again.
3. **Units share in their common land's frontage** (`share_common_land`). A parcel with no frontage of its own, inside a parcel that has some, is given that parcel's: the building at the back of the complex, 200 m from the beach, is on a beachfront property. This is how the Lee County assessor treats them — where a condominium's common land fronts the Gulf, a bay, a river or a canal, 78–99% of the units in it carry that water as an amenity, with no relation to how far from the shore the building stands. Such parcels are marked `common_land` in `<id>_review`. Set `share_common_land` to `false` to credit only what rays reach. With `share_field`, only the frontage on shapes marked true is passed on; the built-in waterfront uses it to share every type but `lake` (`share_types`), because the larger parcel a lot lies inside is as often a subdivision's common tract with a retention pond somewhere in it as a condominium on a lake.

**Each unit gets the whole frontage, not a share of it**: every unit of a 100-unit tower with 200 ft on the Gulf shows 200 ft, the same figure as the common land. That makes the frontage columns a property of the *site*, which is what they can honestly measure; do not sum them across units, and in a model prefer the flag and the type for condominiums, or divide by the number of units yourself.

On Lee County, these rules raised the share of the assessor's water-amenity condominium units that were found from 13% to 77% (to 88% with lake frontage shared as well). Sharing lake frontage is off in the built-in waterfront because of what else it brought in: about 16,700 parcels the assessor records no water for, of which a check against aerial photographs found fewer than one in five to be on the water. The parcels that do share frontage were right no more often in that check, on a small sample, but most of them are ones the assessor also counts as waterfront; they are flagged all the same.

#### Flagging doubtful parcels for review

`<id>_type` is one answer per parcel, and some answers are shakier than others. `<id>_review` says which, and why:

- **`common_land`** — at least `review_share` of the parcel's frontage is not its own but that of the parcel it lies inside ([above](#condominiums-and-other-overlapping-parcels)). The site is on the shape; whether that matters to this unit is a judgment.
- **`behind_parcel`** — at least `review_share` of the parcel's frontage was reached through another parcel ([above](#lots-behind-a-shore-strip)). It is near the shape, but may not be on it.
- **`mixed_types`** — the parcel fronts on more than one type, and the others together make up at least `mixed_share` of its frontage: a corner lot with a canal on one side and a bay on the other. Its `<id>_type` is only the larger part of the story; the per-type columns tell the rest.
- **A reason from your shapes** — with `review_field`, at least `review_share` of the parcel's frontage on its main type comes from shapes you marked as doubtful, and the column holds the reason those shapes give (the one with the most frontage, if several). Use it to carry your own uncertainty through: a `review` column in your waterbodies file reading `"unverified"` on the polygons nobody has checked.
- **`NONE`** — none of these, or no frontage at all.

Where several apply, the first in this list that does is the one reported.

It is meant for people, to steer a review to the parcels most likely to be wrong, rather than as a model variable. The built-in OpenStreetMap waterfront fills it in by itself: see [which calls are flagged](#which-calls-are-flagged-for-review).

#### Built-in: OpenStreetMap waterfront

```json
"frontage": {
  "enabled": true,
  "waterfront": { "osm": true }
}
```

That is the whole configuration. It downloads the water around your parcels from OpenStreetMap, works out what kind of water each stretch of shore is, and writes:

| Column | Meaning |
|---|---|
| `osm_waterfront_frontage_ft` | Total water frontage. |
| `osm_is_waterfront` | Whether the parcel fronts on water. |
| `osm_waterfront_ocean_ft` | Frontage on open sea (the Gulf, the Atlantic). |
| `osm_waterfront_bay_ft` | Frontage on sheltered tidal water: bays, sounds, harbors, tidal rivers. |
| `osm_waterfront_canal_ft` | Frontage on canals, tidal or inland. |
| `osm_waterfront_river_ft` | Frontage on inland rivers. |
| `osm_waterfront_lake_ft` | Frontage on lakes, ponds, reservoirs. |
| `osm_waterfront_ditch_ft` | Frontage on ditches, drains, and canals too narrow to have been mapped with banks. |
| `osm_waterfront_type` | Whichever of those six the parcel has most frontage on (`NONE` if none). |
| `osm_waterfront_name` | OpenStreetMap's name for the water it has most frontage on, lower-cased with underscores (`orange_river`); `UNNAMED`, or `NONE`. |
| `osm_waterfront_review` | Why the type is a close call and worth checking, or `NONE`: see [below](#which-calls-are-flagged-for-review). |

All six per-type columns are always present, `0` where a place has no such water. (`_m` instead of `_ft` for metric localities.)

##### How the type of water is decided

OpenStreetMap maps water in three unlike ways, and each needs its own treatment.

**Inland water** is polygons tagged `natural=water`, and the `water=*` tag says what each is: `canal` is a **canal**; `ditch` or `drain` is a **ditch**; `river` (also `stream`, `oxbow`, `rapids`) is a **river**; any other value — `lake`, `pond`, `reservoir`, `lagoon`, `basin` — is a **lake**. Polygons smaller than `min_area` are ignored.

A great many water polygons carry **no `water` tag at all** (about half of them in Lee County, FL, including most of its canals), so those are typed **by shape**: long and thin is a **canal**, anything else a **lake**. "Long and thin" has to survive canals that branch — a whole system of finger canals is often one polygon, shaped like a comb, whose outline is as wide as it is long — so it is measured two ways, neither of which looks at the outline, and both must agree:

1. **Perimeter against area** (`canal_min_aspect`). Take the rectangle with the polygon's area and perimeter; it must be at least 15 times longer than it is wide. Every branch adds perimeter, so a comb counts by the total length of its teeth. On its own this is fooled by a lake with a very ragged shore or many islands, which also has a lot of perimeter for its area.
2. **Area against the widest point** (`canal_min_slenderness`). Take the largest circle that fits inside the polygon; the area must be at least 8 times the square of its diameter. A canal system is nowhere wide, however far it sprawls; a ragged lake still has a wide middle, and fails.

On Lee County's untagged polygons the two together typed 92% of lots correctly against the assessor's records, a little better than either alone, and where they disagreed the lot was right barely more often than a coin toss — so those are [flagged](#which-calls-are-flagged-for-review). An explicit tag is always believed over shape — including a canal system someone tagged `water=lake`, which will come out `lake`.

**Tidal water has no polygon at all.** The sea is simply whatever lies on the water side of the `natural=coastline` line — and that one line runs unbroken along the open beach, around every bay, up the tidal rivers, and in and out of every saltwater canal dredged in from them. Nothing in its tags says which is which. So the coastline is cut into pieces about 20 m long, and each piece is typed by **how open the water in front of it is**. A fan of seven rays is cast seaward from the piece, across 120°, and each is followed until it meets land (another stretch of coastline):

1. **canal** — the far shore straight ahead (the median of the three central rays) is no more than `canal_max_width` away.
2. **ocean** — otherwise, if at least `ocean_share` of the seven rays travel `ocean_min_fetch` without meeting land.
3. **bay** — everything else.

Which side is seaward comes from OpenStreetMap's rule that a coastline is drawn with land on its left. The coastline is downloaded `ocean_min_fetch` beyond your parcels on every side, since a ray that runs off the end of the data counts as open water.

**Narrow water is only a line.** A drainage ditch, a small canal or a creek is usually mapped as a `waterway=*` centerline and nothing else: nobody has drawn its banks. Waterway lines are fetched too, and wherever one runs more than 10 m outside every water polygon and more than half of `canal_max_width` from the coastline — wherever the line is all there is — rays are cast from it to both sides. `waterway=canal`, `ditch` and `drain` become **ditch**; `river`, `stream` and `tidal_channel` become **river**. Culverts and other tunnels are left out. A `waterway=canal` comes out `ditch` here on purpose: a canal wide enough to matter as one has banks someone has mapped, and what is left is drainage. (In Lee County these lines are the drainage canals of Lehigh Acres, and 16,600 of the 23,400 parcels typed `ditch` are ones the assessor records as "drainage ditch".) Frontage is measured along the centerline, which for a ditch is the same as along the bank.

`natural=bay` and `natural=strait` polygons, where OpenStreetMap has them, add two things: coastline inside one takes its **name**, and is a **bay** even if open enough to pass for ocean (a large, wide-mouthed bay). They never turn a canal into a bay.

Know what the three tidal types do and do not mean:

- They describe **geometry, not names or navigability.** A lot on a 60 m-wide saltwater canal is `canal` whether or not a sailboat can reach the Gulf from it; a tidal river 1 km wide is `bay`, because in OpenStreetMap it is coastline and from the bank it looks like one.
- The boundaries are the thresholds below, and they are judgment calls. A 90 m channel is a canal and a 110 m one is a bay, by default. If your market draws the line elsewhere, move it.
- A piece is judged by the water directly in front of it, so the mouth of a canal, where the view opens onto a bay, is typed `bay` for its last few meters.

| Key | Default | Meaning |
|---|---|---|
| `canal_max_width` | `100` | **Meters.** Widest tidal water that is still a canal. |
| `ocean_min_fetch` | `20000` | **Meters** a ray must cross without meeting land to count as facing the open sea. Raise it if a large bay is being called ocean; lower it if a coast sheltered by distant islands is being called bay. Also how far beyond the parcels the coastline is downloaded. |
| `ocean_share` | `0.5` | Share of a piece's seven rays that must be open for it to be ocean. |
| `ocean_ray_length` | `100` | **Meters.** Ray length for ocean frontage, in place of `max_ray_length`: an open coast usually has a beach between the mapped waterline and the first lot, wider than the gap along a canal or a bay. |
| `canal_min_aspect` | `15` | How many times longer than wide an untagged inland water polygon must be to be a canal rather than a lake, going by its perimeter and area. Lower it if canals are coming out as lakes; raise it if long, narrow lakes are coming out as canals. |
| `canal_min_slenderness` | `8` | The second test for the same polygons: area divided by the square of the widest point. Raise it if ragged-shored lakes are coming out as canals; lower it if canal systems with a wide basin somewhere in them are coming out as lakes. |
| `min_area` | `500` | **Square meters.** Smallest inland water polygon used. |
| `waterway_ray_length` | `30` | **Meters.** Ray length for waterway centerlines, in place of `max_ray_length`. It is measured from the middle of the water, so it has to cover half the water's width as well as its bank. |
| `share_types` | every type but `lake` | The types whose frontage the parcels inside a fronting parcel share in (`share_common_land`). Lakes are left out because a subdivision's common tract with a retention pond in it would make every lot inside it lakefront. Add `"lake"` to share those too. |

The general keys in the table above (`min_frontage`, `max_ray_length`, `spacing`, …) apply as well.

##### Which calls are flagged for review

Every rule above has a threshold, and water near a threshold could have gone either way. `osm_waterfront_review` names the parcels whose type rests on such a call:

| `osm_waterfront_review` | The type is… | Because |
|---|---|---|
| `untagged_shape` | `canal` or `lake` | The water has no `water` tag and its shape is not decisive: the two measures of thinness disagree, or one of them is within a factor of 1.5 of its threshold. |
| `tag_vs_shape` | `lake` | The water is tagged as a lake of some kind (`lake`, `reservoir`, `pond`…) but passes both tests for a canal. The tag was believed; it may be wrong. |
| `canal_width` | `canal` or `bay` | Tidal water within a factor of 1.5 of `canal_max_width` across (67–150 m by default). |
| `openness` | `ocean` or `bay` | The share of open rays is within 0.15 of `ocean_share` — one ray either way. |
| `bay_polygon` | `bay` | The shore is open enough to be ocean, and is `bay` only because OpenStreetMap maps a bay there. |
| `mixed_types` | any | The parcel fronts on more than one type ([above](#flagging-doubtful-parcels-for-review)). |
| `common_land` | any | The frontage is that of the condominium's common land, not the unit's own ([above](#condominiums-and-other-overlapping-parcels)). |
| `behind_parcel` | any | The parcel was reached through a shore strip ([above](#lots-behind-a-shore-strip)): the doubt is whether it is waterfront at all, not which kind. |

A parcel is flagged when at least `review_share` (half) of its frontage on its main type is on such water. On Lee County, 8% of the waterfront parcels the assessor also types were flagged for their type; it agreed with the assessor's for 70% of them, against 88% of the rest. The flag does not catch water that is confidently wrong — a canal system tagged `water=lake` that is too wide to look like one, or a pond nobody mapped.

To settle a flagged parcel for good, fix the tag in OpenStreetMap, or override it with your own shapes.

##### Limits

- **It is only as good as OpenStreetMap's water** for your area. Canals and ponds that nobody has mapped give no frontage. If the result looks thin, check coverage first, and consider supplying your own shapes (`source`) for what is missing — a second entry under another id, or instead.
- **Condominium units** are given frontage through their footprint or their common land ([above](#condominiums-and-other-overlapping-parcels)). Units that are in the roll but have no shape in the parcel layer get nothing.
- The download happens once and is cached; so is the result. To re-fetch after OpenStreetMap changes, delete the locality's `cache/` folder.
- OpenStreetMap's public servers are often overloaded for a minute or two ("502 Bad Gateway", "504 Gateway Timeout"). Downloads — these, and those of the distance and street enrichments — are retried up to five times, waiting 15, 30, 60 and 120 seconds in between, before giving up.

#### Checking the result

If the assessor already records waterfront footage or a waterfront flag, compare. On Lee County, FL, frontage computed this way matched the assessor's recorded water length to within a few percent at the median for canal, Gulf, lake and river lots, both from the county's own open-water polygons and from OpenStreetMap. The OpenStreetMap waterfront entry found 171,000 waterfront parcels among 560,000 (47,000 of them condominium units), in about seven minutes. Of the lots for which the assessor records a length of water frontage it found 89%: 97% of those on canals, 95% on rivers, 93% on drainage ditches, 92% on bays, 84% on the Gulf and 78% on lakes. Of the parcels it found that the assessor also assigns a kind of water, the type agreed for 87%: canal lots 90–92% `canal`, lake lots 93% `lake`, Gulf lots 93% `ocean`, ditch lots 92% `ditch`, but bay lots only 34% `bay` and lots on the tidal Caloosahatchee 17% `river` — the assessor's bays and tidal rivers are names on a map, and openness does not recover them. Typing inland water by tag alone, without the shape rule, got half of the canal and lake lots right.

A check of 900 parcels against 2025 aerial photographs put the two lists side by side. Counting a parcel as waterfront if it touches water or has only open common ground between it and the water, 92% of the parcels this entry found were waterfront and it found 84% of those there are (leaving aside parcels more than 60 m from any mapped water); the assessor's amenity records scored 94% and 78%. The photographs were labelled by eye and the figures are good to a few points either way. Start a review with the parcels `osm_waterfront_review` flags. Where frontage itself disagrees, look first at `max_ray_length` (shapes drawn too far from the parcels) and at whether the water is in the shapes at all.

---

## 5. Data cleaning & validation

### 5.1 Filling missing values — `data.process.fill.<method>`

`data.process.fill` is a dict whose **keys are fill methods** and whose **values are lists of fields** to apply that method to. The cleaner walks each method/field-list pair and applies the named method to each field's missing values. See `_fill_unknown_values` in [openavmkit/cleaning.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/cleaning.py).

Available fill methods:

| Method      | Replaces missing with                                | When to use                                                                 |
| ----------- | ---------------------------------------------------- | --------------------------------------------------------------------------- |
| `zero`      | `0`                                                  | Building area on vacant parcels; count fields where missing means absent    |
| `unknown`   | `"UNKNOWN"`                                          | Categorical fields with a meaningful "data not provided" bucket             |
| `none`      | `"NONE"`                                             | Categorical fields where missing means "this attribute does not apply"      |
| `false`     | `False` (or `"False"` for string columns)            | Boolean attributes where missing means "not present"                        |
| `mode`      | The modal value of that field (most-common non-null) | Categorical fields where missing should default to the population mode      |
| `median`    | The median of non-null values                        | Numeric fields with skewed distributions (more robust than mean)            |
| `mean`      | The mean of non-null values                          | Numeric fields with roughly symmetric distributions                         |
| `max`       | The maximum non-null value                           | Rare; use when "missing should not penalize relative to peers"              |
| `min`       | The minimum non-null value                           | Rare; mirror case of `max`                                                  |
| `custom`    | A user-specified value                               | One-off field/value pairs that don't fit a standard method                  |

For `custom`, the list contains dicts instead of plain field names:

```json
{
  "data": {
    "process": {
      "fill": {
        "custom": [
          { "field": "bldg_style", "value": "single_family" }
        ]
      }
    }
  }
}
```

> **Critical: every field in a model's `ind_vars` must be NaN-free, or the linear models crash.** `mra` / `multi_mra` go through `statsmodels` OLS, which raises `MissingDataError: exog contains inf or nans` on the first NaN/inf in the design matrix. Tree engines (LightGBM / XGBoost / CatBoost) tolerate NaN, so a missing fill rule only surfaces when a *linear* model runs. This bites most often with **enrichment-derived fields that have partial coverage** — `census` (block-group misses), `dem` (coverage gaps / parcels outside the tile footprint), `ref_tables` (unmatched keys) — because `data.process.fill` only fills the fields you explicitly list. **Rule of thumb: whenever you add an enrichment numeric to `ind_vars`, add it to `data.process.fill` too** (usually `median` for continuous). `proximity_to_*` (0-filled by the distance enricher) and the basic-geo fields are already safe. Because fill runs in the **clean** stage, fixing a missed field requires re-running notebook 2 — not just the modeling notebook.

#### Conditional suffixes — `_impr` and `_vacant`

Any fill method can be scoped to improved or vacant parcels by suffixing the method name. The cleaner strips the suffix and applies the underlying method to the matching subset only:

| Method key       | Applied to                              |
| ---------------- | --------------------------------------- |
| `zero_vacant`    | Only parcels where `is_vacant == True`  |
| `zero_impr`      | Only parcels where `is_vacant == False` |
| `unknown_vacant` | Only vacant parcels                     |
| `unknown_impr`   | Only improved parcels                   |
| `mode_impr`      | Only improved parcels                   |
| (etc.)           | (same pattern for any method)           |

Example — fill `bldg_style` with the modal value, but only for improved parcels (vacant parcels keep their NaN, which other logic handles):

```json
{
  "data": {
    "process": {
      "fill": {
        "mode_impr": ["bldg_style", "bldg_exterior"]
      }
    }
  }
}
```

#### Automatic post-fill cleanup

After your configured fills run, the cleaner does a few things automatically:

1. **Year-built / age-years reconciliation.** If `bldg_year_built` exists, `bldg_age_years` is recomputed as `valuation_year - bldg_year_built` (and clamped to `0` for non-positive year-built values). If only `bldg_age_years` exists, `bldg_year_built` is derived from it. The same logic applies to `bldg_effective_year_built` / `bldg_effective_age_years`. After reconciliation, all four year/age fields get a final `zero` fill.
2. **Categorical auto-fill.** Any categorical field configured via `field_classification.categorical` that still has NaN after all explicit fills is filled with `"UNKNOWN"`. Boolean fields are similarly normalized.
3. **Per-model-group execution (universe only).** Universe fills are applied per model group, so a `mode` or `median` fill uses the model group's distribution rather than the global one — see `_fill_unknown_values_per_model_group` in [openavmkit/cleaning.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/cleaning.py). **Sales-side fills are restricted to sale-metadata fields** (sale price, sale date, sale conditions, etc.) and applied globally — characteristic blanks on sales rows are deliberate overlays on top of the universe and are left alone, so they don't go through per-model-group fills either. See `fill_unknown_values_sup` for the universe-vs-sales split.


**Recording what was filled** — `data.process.write_filled: true` (default `false`) writes `out/filled.parquet`: `key`, then one column per field that had any values filled, true where that parcel's value was filled rather than found in the data. (A key beside `fill`, not inside it: `fill`'s keys are fill methods.)

### 5.2 `data.process.reconcile`

Post-merge reconciliation rules. After sales and universe data are merged, these rules let you resolve conflicts (e.g. when both sides have a value for the same field) by ID.

- **Default** — empty dict `{}`
- **Source** — `_merge_dict_of_dfs` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py)
- **When to use** — your sales and universe both carry overlapping fields and you need deterministic precedence rules.
- **Which merges it applies to** — both the universe merge and the sales merge. A rule is skipped in a merge that doesn't have its field or its dataframes. A field or dataframe that wasn't loaded at all is an error.

### 5.3 `data.process.invalid_sales.enabled`

Filter out non-arms-length sales after data processing, using the conditions defined in `data.process.invalid_sales.filter`.

- **Default** — `false`
- **Effect** — when `true`, sales matching the filter are excluded. When `false`, the step is skipped silently.
- **Source** — `filter_invalid_sales` in [openavmkit/cleaning.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/cleaning.py)
- **When to use** — if you have a set of sales you know are invalid and can exclude by rule, that aren't covered by your existing sales validity codes

The filter runs on the **hydrated** sales frame, so it can reference universe (parcel/CAMA) fields such as `assr_market_value` alongside the raw sale fields.

#### `data.process.invalid_sales.calc` — derived fields for relative rules

The filter DSL compares a field to a scalar or to another field, but it cannot do inline arithmetic (you can write `["<", "sale_price", "assr_market_value"]` but not `["<", "sale_price", ["*", 0.5, "assr_market_value"]]`). To express a **relative** rule, precompute the needed column with an optional `calc` block (same expression DSL as `data.process.calc` / `enrich.*.calc`, including the zero-safe `/0` divide). `calc` runs on the hydrated frame immediately before the filter resolves, so the derived column is available to the filter.

Example — drop any improved sale closing below half the assessor's fair-market total (a strong distressed / non-arms-length signal that the validity code missed), while exempting vacant land and parcels with no assessed total:

```json
{
  "data": {
    "process": {
      "invalid_sales": {
        "enabled": true,
        "calc": {
          "sale_to_assr_ratio": ["/0", "sale_price", "assr_market_value"]
        },
        "filter": [
          "or",
          ["<", "sale_price", 1000],
          ["and", ["==", "vacant_sale", false], ["<", "sale_price", 5000]],
          ["and", ["==", "vacant_sale", false], [">", "assr_market_value", 0], ["<", "sale_to_assr_ratio", 0.5]]
        ]
      }
    }
  }
}
```

The `["/0", ...]` divide yields `0` when the denominator is `0`/blank; the `[">", "assr_market_value", 0]` guard then keeps those parcels out of the relative clause so they're judged only by the absolute floors.

### 5.4 `data.process.collapse_sparse_categories`

Per-field rare-category collapse. For each configured categorical field, any value whose row count falls below `sales_min` in the hydrated sales set **OR** below `univ_min` in the universe is replaced with a per-field `replacement_value` (default `"Other"`). The same mapping is applied to both the sales and universe DataFrames so the model and downstream artifacts see a single consistent vocabulary.

- **Default** — `{}` (feature is opt-in; absent block is a no-op)
- **Source** — `collapse_sparse_categories_sup` in [openavmkit/cleaning.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/cleaning.py)
- **Runs** — last step in `notebooks/pipeline/02-clean.ipynb`, after fill, time adjustment, invalid-sales filtering, and sales scrutiny. Counts therefore reflect what the model will actually see.
- **When to use** — to keep tree-based models from memorizing rows by branching on near-unique category values (the same failure mode that excludes ID columns from the feature set). Useful for any high-cardinality categorical with a long tail of single-row values: parcel sub-type codes, free-text exterior finishes, hand-entered styles, etc.

Settings shape:

```json
{
  "data": {
    "process": {
      "collapse_sparse_categories": {
        "strict": false,
        "roof_material": { "sales_min": 2, "univ_min": 5 },
        "roof_shape":    { "sales_min": 2, "univ_min": 5, "replacement_value": "Other Shape" },
        "neighborhood":  { "sales_min": 5, "univ_min": 25, "output_field": "neighborhood_collapsed" }
      }
    }
  }
}
```

Per-field config:

| Key                 | Required | Description                                                                                         |
| ------------------- | -------- | --------------------------------------------------------------------------------------------------- |
| `sales_min`         | yes      | Minimum row count in the hydrated, valid sales set for a category to be kept as-is.                 |
| `univ_min`          | yes      | Minimum row count in the universe for a category to be kept as-is.                                  |
| `replacement_value` | no       | The label used for the catch-all bucket. Defaults to `"Other"`.                                     |
| `output_field`      | no       | Write the collapsed result to this **new** column and leave the source field untouched. The variant column is always created (a copy of the source) even when nothing collapses. **This is how you collapse a location field safely** — see the footgun box below. You must classify the variant in `field_classification.*.categorical` and reference it in your model `ind_vars` yourself. |

There is also one **reserved, non-field key**: `strict` (boolean, default `false`). It is *not* a field config — when `true`, the location-collapse guard (below) raises a `ValueError` instead of warning. (Use `strict`, not `__strict` — double-underscore keys are stripped as comments.)

Behavior:

- A category is **sparse** if it fails either threshold. Union semantics — failing one is enough.
- If fewer than **two** categories would be collapsed for a field, the field is **left untouched** (or, with `output_field`, the variant is created as an exact copy of the source). Renaming a single category to `"Other"` would only mask its label without buying any generalization benefit. A one-line note is printed in that case.
- The field must appear in `field_classification.*.categorical` — otherwise the step raises `ValueError`. This catches misspellings and prevents accidental collapse of numeric columns.
- Missing `sales_min` or `univ_min` raises `ValueError`; there are no silent threshold defaults.
- `"UNKNOWN"` (the post-fill sentinel for missing categoricals) is treated like any other value and can itself be collapsed if rare.

> #### ⚠ Footgun: never collapse a location field *in place*
>
> Collapsing replaces a field's rare values with one `"Other"` bucket. That's fine for a generic model feature, but **a location field is assumed to be a geographically coherent category** throughout the codebase — equity clustering (`analysis.*.location`), ratio-study breakdowns (`<loc_*>`), local-ensemble model selection (`...ensemble.locations`), and sales-scrutiny clusters all *group by* it. Collapsing it in place silently glues unrelated zones into one `"Other"` bucket and corrupts every one of those analyses.
>
> A field counts as a location if it appears in `field_classification.important.locations` / `.fields.loc_*`, any `analysis.*.location`, a ratio-study `<loc_*>` breakdown, a model/ensemble `locations` list, or `land.lycd.*.location`.
>
> **Best practice — make a modeling variant:** if you want a cardinality-reduced location for tree models, collapse it **into** a `<field>_collapsed` variant via `output_field`, classify that variant categorical, and use it **only** as a model feature. Leave the raw location field intact everywhere it's used as a location:
>
> ```json
> "collapse_sparse_categories": {
>   "neighborhood": { "sales_min": 5, "univ_min": 25, "output_field": "neighborhood_collapsed" }
> }
> ```
>
> If you instead collapse a location **in place** (no `output_field`), OpenAVMKit emits a loud `UserWarning` at collapse time and again at each grouping site (equity, ratio study, ensemble, scrutiny). Set `"strict": true` in the collapse block to turn those warnings into hard errors. Detection is config-based — `get_collapsed_fields` / `get_location_fields` / `is_field_collapsed` / `warn_if_location_collapsed` in [openavmkit/utilities/settings.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/settings.py).

A typical run prints:

```text
collapse_sparse_categories: roof_material
  thresholds: sales_min=2, univ_min=5
  3 categories collapsed into 'Other' (12 sales rows, 47 universe rows affected)
  collapsed: ['Cinnamon Butt', 'Giraffe Sauce', 'Vorpal Cherry']
```

---

## 6. Modeling control

> For the **full catalog of model engines** (XGBoost, LightGBM, CatBoost, MRA, GWR, kernel, baselines, etc.), the **model-name-vs-engine dispatch** mechanism, and how to run **multiple variants of the same engine** (e.g. two XGBoost configurations side-by-side), see **[Models reference](models_reference.md)**. The settings on this page are the orchestration layer; that page documents each model.

### `modeling.metadata.use_sales_from` — how far back to reach for sales

Controls the **training lookback window**: how old a sale may be and still be used to *calibrate* the models. (This is distinct from the *evaluation* window — see `analysis.ratio_study.look_back_years` in § 7 — which governs which sales the IAAO ratio study scores against. Training reach and evaluation window are set independently.)

Older sales add data but are less representative of the current market (time adjustment compensates only so far), so this is the main lever for trading data quantity against recency. It takes four forms:

| Form | Example | Meaning |
| --- | --- | --- |
| (omitted) | — | No cutoff; falls back to `valuation_year − 5` at the cleaning stage. |
| Scalar year | `"use_sales_from": 2021` | One cutoff for all sales, both improved and vacant. |
| Per-type | `{"improved": 2023, "vacant": 2020}` | Different cutoffs for improved vs vacant sales (e.g. a tight improved window for the ratio study, a looser vacant window to feed a thin land-sale pool). Missing keys fall back to `valuation_year − 5`. |
| **Per-model-group** | see below | A `default` plus per-group overrides. Each entry is itself a scalar **or** a per-type `{improved, vacant}` dict. |

- **Source** — `resolve_use_sales_from` and `use_sales_from_floor` in [openavmkit/utilities/settings.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/settings.py).

#### Per-model-group windows

Different model groups often have opposite needs: a data-rich group (a big residential class) floods and wants a *recent* window for fast, current calibration, while a data-starved group (commercial in a small county) needs to reach *further back* just to assemble enough sales. Set them independently:

```json
"modeling": {
  "metadata": {
    "use_sales_from": {
      "default": 2022,
      "by_model_group": {
        "residential_single_family_suburban": 2023,
        "commercial": 2016
      }
    }
  }
}
```

- A group listed in `by_model_group` uses its own window; every other group (and any global context) uses `default`.
- Each value may be a scalar year or a `{"improved": …, "vacant": …}` dict, so the per-type axis composes with the per-group axis.

**How it's applied (two layers).** The cleaning and clipping stages permanently *drop* too-old sales, and they run **before** the per-group train/test split. If they dropped down to a narrow group's window, a longer-reach group would lose its older sales before it was ever modeled. So those stages keep the **floor** — the widest (oldest) window across `default` and all per-group entries (here, `2016`, driven by commercial). The per-group narrowing then happens at the train/test split, where each group is restricted to its own window. Net effect for the example above: commercial trains on sales back to 2016, the big suburban group trains on 2023+, everything else on 2022+, and none of them lose sales they were entitled to.

> **Tip.** Set `default` to your common window and override only the groups that genuinely differ. The floor widens automatically to accommodate the longest-reaching group — you don't set it yourself.

### `modeling.instructions.<main|vacant>.run`

Explicit list of model names to run for the main or vacant stages. Without it, all models defined under `modeling.models.<main|vacant>` are run.

- **Source** — `_run_models` in [openavmkit/model_runner.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/model_runner.py)
- **When to use** — you want a fast iteration on a single model, or you want to skip slow models (e.g. `gwr`) for a quick run.

### `modeling.instructions.<main|vacant>.skip.<model_group>`

Per-model-group skip list. For the named model group, the listed models are skipped even if they're in `run`.

- **Source** — `_run_models` in [openavmkit/model_runner.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/model_runner.py)
- **When to use** — a particular model is unstable on a particular model group (low sample count, rank-deficient features) and you want to exclude it from that group only.

### `modeling.models.<main|vacant>.<model_group>` — per-model-group overrides

The entries under `modeling.models.<main|vacant>` can be **overridden per model group** by nesting a block keyed on the model-group id. When present, the override block replaces the top-level entries wholesale for that group (no merge). Use this when one model group needs a different set of `ind_vars`, `n_trials`, or even a different list of models entirely. See [models_reference.md § 1.5](models_reference.md#15-per-model-group-overrides) for the resolution rule and a worked example.

### `log` — train a linear model on log(price) (per-model)

Linear models (`mra`, `multi_mra`) fit price additively, so for expensive or atypical parcels they can extrapolate **negative** predictions. Setting `"log": true` on the model's entry under `modeling.models.<main|vacant>.<model_group>.<model>` fits that model on the natural log of the target instead; `exp()` of a linear prediction is always positive and the log scale tames tail regressivity.

- **Source** — `run_mra` / `run_multi_mra` in [openavmkit/modeling.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/modeling.py), via `entry.get("log")` in `run_one_model`.
- **Scope** — read **only** by `mra` and `multi_mra`. Other engines ignore the flag. It is deliberately *not* a `dep_var` change: the model log-transforms its target internally and **exponentiates its own predictions back to price space**, so everything downstream (metrics, ratio study, ensemble) sees ordinary price-space predictions and needs no log awareness. Zero blast radius.
- **Requirement** — the target must be strictly positive (the invalid-sales scrub already removes non-positive sales); `run_mra(log=True)` raises if it finds a value `<= 0`.

```json
{
  "modeling": {
    "models": {
      "main": {
        "residential_single_family_suburban_prewar": {
          "mra":       { "log": true },
          "multi_mra": { "log": true },
          "default":   { "ind_vars": ["...", "..."] }
        }
      }
    }
  }
}
```

The `mra` / `multi_mra` entries above carry no `ind_vars`, so they inherit the group's `default` (or auto-selected) feature list — `log` is the only override. Leave it off (the default) for tree and nearest-neighbor models, which don't extrapolate negative and don't need it.

**Contributions & params for log models.** A log model's coefficients are log-space (semi-elasticities, not $/unit) and its per-feature contributions are additive in **log** space (they sum to `log(prediction)`, not to the dollar prediction). To keep these from being misread as dollars — and to keep them out of the price-space consumers that would otherwise mix incommensurable units — `write_mra_params` / `write_multi_mra_params` write a log model's artifacts under a `log_` prefix: `log_params.csv`, `log_params_global.csv`, `log_contributions_<subset>.csv` (with a `log_prediction` column, reconciled in log space). The ordinary `params.csv` / `contributions_*.csv` are therefore absent for that model, which means:

- the per-model `contributions_map.parquet` is not built for it (the builder finds no `contributions_universe.csv` and skips), and
- the **ensemble contribution builder excludes it** — `_write_ensemble_contributions` detects the log member and warns (`'<model>' is log-transformed … cannot be meaningfully combined with price-space members`); the member's *prediction* still folds into the ensemble base, so the ensemble **valuation** is unchanged, but the log member contributes no per-feature attribution.

None of this affects the model's predictions, the benchmark metrics, the ratio study, or the published `market_value` — those are all price-space and consume neither contributions nor params.

### `clamp` — don't extrapolate past the training data (per-model)

A model values a parcel unlike any sale (a building 20 times bigger than any that sold, a land area entered in the wrong unit) from whatever it learned, with no evidence behind the result. Linear models are the worst case: they extend the fitted line, and with `"log": true` that grows **exponentially**, giving values around $10^15 to $10^18 on real county data, which a median ensemble passes on whenever two of its three members are linear models that both blew up. Tree models can't go past their sales, but they can still predict below zero. `clamp` keeps a model inside the data it was fit on, whatever its engine. It's **on by default for `mra` and `multi_mra` with `"log": true`**, and off for everything else; set `"clamp": true` or `false` on a model's entry to choose. It does three things:

- **Variables** — before predicting, each numeric variable is capped at the lowest and highest value it had in that model's training data, so such a parcel is valued as the most extreme sale like it. 0/1 variables are left alone.
- **Values** — each prediction is kept between half the lowest and twice the highest sale price the model was fit on. Capping variables one at a time isn't enough on its own: in a regression with many variables and few sales the coefficients can be large and offset each other, and an unusual mix of values that are each inside the range still adds up to an absurd value (a commercial parcel at $6 × 10^31 on county data).
- **Multi-MRA** — also caps a parcel valued by a location's own regression near that location's sales: no further past either end of their range than the range is wide (sales from 1,000 to 1,500 sq ft: up to 2,000). The room is so that an ordinary house in an area where only small ones sold isn't valued as a small one. A local line can be steep, and a parcel inside the range of all the sales but far outside its location's (a condo's allocated land area) came out around $10^31. The ranges are kept on the fitted `MultiMRAModel` (`local_bounds`).

Details:

- **Source** — read by `run_one_model` in [openavmkit/model_runner.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/model_runner.py), which sets `DataSplit.clamp`; `DataSplit.split` caps the variables (every engine re-splits its data) and records `DataSplit.price_range`, and `SingleModelResults` caps the values. `run_mra` and `run_multi_mra` also take `clamp=` directly.
- **Inheritance** — set it in the `default` entry to turn it on for every model in the block; an entry's own `clamp` (including `false`) wins.
- **Never clamped** — `assessor`, `pass_through` and `ground_truth` report values instead of working them out, so `clamp` is ignored for them, wherever it's set.
- **Scope** — parcels inside the training range get the same value either way, and what the model is fit on doesn't change. It applies to the model's own values only: land values and ensembles built from them afterwards aren't capped again at the sale prices.
- **Engines** — every engine predicts from the variable tables, so the variable caps reach all of them. Anything an engine reads straight from the data tables instead isn't capped (`gwr`, `kernel`, `local_area` and `naive_area` read some), but the value cap still holds.
- **Contributions** — for MRA and Multi-MRA, where the value cap applied, the contributions file has a `clamp` column holding what it took off (in log space for a log model), so `contribution_sum` still adds up to the prediction and the capped parcels are easy to find (`clamp` ≠ 0). The range is kept on the fitted model (`target_range`). Other engines' explanations (SHAP) are of the uncapped prediction.
- **Finding the capped parcels** — `pred_universe` and `pred_sales` get two columns: `clamped_variables` (the variables that were capped, comma-separated; blank if none) and `clamped_value` (true where the prediction itself was). The run also prints how many parcels were capped. `pred_test` has them too, except under cross-validation, where several fold models predict the holdout.
- **What it doesn't do** — a capped value isn't an estimate, and it can be far too low (a big campus is valued like the largest building that sold) or too high (a vacant lot valued by a model fit on houses is given the smallest house that sold). Look at the capped parcels and value them another way if they matter. A variable that is only ever 0 or 1 in the sales isn't capped even if it's really a count, so a parcel with 12 fireplaces where no sale had more than one is valued on all 12, up to the value cap. A real parcel worth more than twice any sale is held at that ceiling.

```json
{
  "modeling": {
    "models": {
      "main": {
        "mra":       { "log": true },
        "multi_mra": { "log": true, "clamp": false },
        "lightgbm":  { "clamp": true }
      }
    }
  }
}
```

Here `mra` is clamped by default, `multi_mra` isn't, and `lightgbm` is because it says so.

**When to use it.** These are typical values as a share of the true value, from a made-up county where the true values are known (1.00 is right; medians over 12 runs of 450 sales). `tests/test_clamp_scenarios.py` checks the same patterns on a smaller version.

| Parcel | `mra`, log: off | on | `mra`, not log: off | on | `lightgbm`, either way |
|---|---|---|---|---|---|
| Ordinary | 0.99 | 0.99 | 1.03 | 1.02 | 1.01 |
| Wrong record: land area × 100 | 7,000 | 1.27 | 11.4 | 1.29 | 1.12 |
| Wrong record: building area × 10 | 300 | 2.66 | 8.35 | 2.30 | 1.62 |
| Wrong record: year built 0 | 0.00 | 0.80 | −9.16 | 0.70 | 0.81 |
| Real house, 1.3 × the biggest sold | 1.65 | 1.02 | 1.10 | 0.87 | 0.61 |
| Real house, 2.5 × the biggest sold | 7.79 | 0.66 | 0.96 | 0.45 | 0.29 |
| Real campus, 20 × the biggest sold | 10^13 | 0.09 | 1.23 | 0.07 | 0.05 |
| Real estate, 20 × the most land sold | 200 | 0.55 | 3.56 | 0.58 | 0.48 |
| Vacant lot, in a model fit on houses | 3.01 | 3.92 | 2.23 | 3.78 | 3.85 |

- **Log models: leave it on.** Past the sales they're far too high without it, for real parcels as well as wrong records.
- **Linear models that aren't log: it depends on your data.** It rescues wrong records, but a straight line is often a fair guide to a big property, and clamping cuts those to about half. Turn it on if you can't clean the records first, or if you see negative values.
- **Tree models: it makes almost no difference.** They already stop at their sales, so they undervalue big properties with or without it. It still stops values below half the lowest sale price.
- **It doesn't replace cleaning sales.** One wrong $50M sale raises the ceiling to $100M, and misleads the model whatever `clamp` is.
- **Ratio studies won't show a problem.** They only see parcels that sold, and those are mostly inside the range. Check `clamped_variables` and `clamped_value` instead.

**Showing it in an app.** Show how many parcels were capped in each model, and list them with the variables that were capped, the biggest first, so someone can tell a wrong record (fix it and run again) from a real outlier (value it another way). Say that a capped value is a limit, not an estimate.

### Train / test split rules

> **Note:** By default (`modeling.instructions.cv_folds = 5`) models are evaluated with **nested cross-validation** — see the [Cross-validation](#cross-validation-nested-holdout) section below. This single-split path applies only when `cv_folds <= 1` (and always for the user-provided `test_keys_file` assessor case). The stratification rules described here are still used to build the CV folds, so they remain relevant either way.

The single train/test split lives in `_perform_canonical_split` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py). It splits each model group's valid sales into a test set (default 20%) and a training set (default 80%), maintaining vacant/improved balance and respecting three constraints:

1. **No leakage.** Post-valuation-date sales never appear in the training set.
2. **Sufficient lookback representation in test, without overrepresentation.** The lookback period (sales within `analysis.ratio_study.look_back_years` of the valuation date) gets a hard floor in the test set so the resulting ratio study has a defensible IAAO-aligned sample size, and a cap that prevents the lookback period from dominating the test set when other years are available.
3. **Stratified random sampling** within each tier. Vacant sales are stratified by `sale_year` only; improved sales are stratified by age, finished area, and `sale_year` (user-configurable). Stratification uses `sklearn.model_selection.train_test_split` with graceful fallback when strata are too thin.

### Cross-validation (nested holdout)

When `modeling.instructions.cv_folds > 1` (default **5**), each model group is evaluated with **nested cross-validation** instead of a single 20% holdout. This produces two prediction streams from the same model:

- **Holdout / test scores** (`benchmark_holdout`): the model is run once per fold — each fold trains on the other folds and predicts its own held-out slice. Stitched together, this gives an out-of-fold (OOF) prediction for **every** sale (100% coverage), so the reported COD/PRD/PRB/ratio study have the same *n* as the study set instead of a noisy ~20% slice. Because each fold **re-tunes hyperparameters from scratch on its own training data**, the held-out slice is leakage-free with respect to both training *and* hyperparameter selection (genuine nested CV).
- **Study scores + shipped values** (`benchmark_study`, `universe`): the model is refit on **all** trainable sales; its predictions on all sales (study, optimistic) and on the universe (the values that ship) come from this refit. Leakage is irrelevant here — this model is shipped, not evaluated.

**Folds are grouped by parcel (`key`), not by sale.** All sales of one parcel land in the same fold (`StratifiedGroupKFold`, degrading to `GroupKFold` when strata are thin — grouping is never dropped). This prevents a repeat-sale parcel from appearing in both a fold's training set and its holdout, an entity-level leak that would otherwise be worst exactly in small localities with wide sale windows.

**Interpretation contract:**

- Holdout scores are an **interpolation** estimate (predict a randomly-missing sale from neighbors on both sides in time), not a forecast. Random folds are defensible here because sale prices are time-adjusted to the valuation date upstream, which removes the dominant temporal leak (the price level).
- **Post-valuation sales** remain the pristine **forecast** number — they never train under any scenario, so their holdout predictions come from the full-refit model and are broken out separately.
- The study−holdout gap is a **direction** sanity check for overfitting, not a calibrated optimism measure.
- *Known caveats (out of scope):* the time-adjustment index is fit per-group on all sales including held-out ones (small, low-dimensional preprocessing leak); and random folds leak mildly via spatial autocorrelation.

#### `modeling.instructions.cv_folds`

Number of cross-validation folds *N*. Each fold holds out ~`1/N` of sales.

- **Default** — `5` (20% held out per fold; the conventional COD-stable choice)
- **`1` or less** — disables CV; reverts to the single stratified split documented above.
- **Source** — `_perform_canonical_folds` / `_read_fold_keys` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py), orchestrated by `run_one_model_cv` in [openavmkit/model_runner.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/model_runner.py).

#### `modeling.instructions.cv_inner`

Controls the **inner** hyperparameter-tuning validation used inside each fold (and in the production refit). Only active when `cv_folds > 1`; in single-split mode the tuners keep their historical shuffled 5-fold inner CV unchanged.

- **Default** — `"auto"`: a single grouped holdout split when the training set is large (≥ 2500 rows), else **3** grouped folds. This spends more inner folds exactly where fits are cheap (small localities) and single-split HP noise bites hardest.
- **An integer** — use that many grouped inner folds (`1` = single grouped holdout split).
- The inner split is parcel-grouped for XGBoost / LightGBM / NGBoost. CatBoost uses its built-in `cv()` (ungrouped inner) — a small HP-selection optimism only; the outer holdout stays parcel-grouped.
- **Source** — `_resolve_cv_inner` / `_cv_index_splits` in [openavmkit/tuning.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/tuning.py).

#### `modeling.instructions.cv_production_params`

How the **production** model (Phase 2, refit on all trainable sales) gets its hyperparameters. Only relevant for tunable engines under `cv_folds > 1`; non-tunable models are unaffected.

- **`aggregate`** (default) — reuse the per-fold tuned HPs instead of running a separate production study: **median** for continuous HPs, **mode** for categorical and discrete/multimodal HPs (tree depth, leaf/round counts). This skips the extra production tune (≈ today's tuning budget rather than one study more) and is a robust, variance-reduced estimate of what tuning on all data would pick. Because the reported metrics come entirely from the OOF holdout, the production HPs affect only the shipped values' quality, never a statistic — so a slightly-suboptimal aggregate can't corrupt anything.
- **`refit`** — run a fresh Optuna study on all trainable sales (maximally tuned production model, one extra study's worth of compute).
- **`best_fold`** — use the hyperparameters of the fold with the best holdout score. *Discouraged*: selecting on the best of N noisy per-fold scores courts winner's-curse; `aggregate` pools all folds and is more robust.
- The chosen HPs are written to `cv_prod/{model}_params.json` with a `__CV_AGGREGATE__` sentinel fingerprint so `_get_params` reuses them without a fingerprint match.
- **Source** — `_aggregate_fold_params` / `run_one_model_cv` in [openavmkit/model_runner.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/model_runner.py).

#### `modeling.instructions.cv_max_workers`

How many folds run in parallel (each fold is an independent tune + fit, so they parallelize cleanly). Only relevant under `cv_folds > 1`.

- **Default** — `min(cv_folds, cores − 2)`, i.e. parallel by default.
- Each parallel worker is pinned to **single-threaded math** (`OMP_NUM_THREADS=1`, etc.) and a **fixed `PYTHONHASHSEED`**. The thread pin prevents CPU oversubscription (parallelism comes from the fold axis, not from stacking each fold's internal threads); the hash-seed pin is essential for **reproducibility** — without it, loky workers would order features via a randomized hash and XGBoost/LightGBM column subsampling would then pick different features per run. With both pinned, parallel runs are bit-reproducible run-to-run.
- **Biggest speedups** are for the serial-tuning engines (CatBoost, NGBoost), which otherwise leave most cores idle, and scale with core count. XGBoost/LightGBM already parallelize across trials, so the fold-parallel gain there is more modest.
- **Memory** scales with the worker count (each worker holds a copy of the model group's data) — lower this on very large localities (e.g. metros with >1M parcels) if memory-constrained.
- **`1`** disables fold parallelism (each fold keeps full trial-level parallelism instead). Results at `cv_max_workers=1` may differ slightly from the parallel path (different thread/hash environment); each setting is internally reproducible.
- **Source** — `run_one_model_cv` in [openavmkit/model_runner.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/model_runner.py).

The **ensemble** is CV-aware for all types (`median`, `mean`, and `local`): under `cv_folds > 1` it combines the base models' full-coverage OOF predictions, so the ensemble's holdout covers the same sales the base models do rather than a base model's fold slice. (The `local` per-location ensemble still selects its per-location winner on the in-sample training predictions — as it does in single-split mode — but now reports on the full out-of-fold holdout.)

A `log_`-prefixed `dep_var_test` is handled uniformly under CV as well: the out-of-fold stitch re-applies the same log back-transform the single-split path does, so no special fallback is needed.

#### `modeling.instructions.test_train_frac`

Fraction of total sales that go to **training** (the test set is the complement).

- **Default** — `0.8` (80% train, 20% test)
- **Source** — `_write_canonical_splits` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py)

#### `modeling.instructions.test_lookback_cap_ratio`

The lookback period's test-share is capped at this multiple of the non-lookback test-share. Prevents the test set from being dominated by lookback sales when there are also older sales available to draw from.

- **Default** — `2.0` (lookback can be at most 2× overrepresented in test relative to the rest)
- **Set to `null`** to disable the cap.
- **Worked example** — with `test_count=53`, `lookback_size=75`, `non_lookback_size=188` (the Petersburg single-family-suburban shape), the cap allows at most `2 × 53 × 75 / (188 + 150) = 23` lookback sales in test. Training keeps the remaining 52 lookback sales — substantially more recent training signal than the legacy "fill test first" approach would give.
- **Disabled when there is no non-lookback** — if all sales are inside the lookback window there's nothing to overrepresent against, so the cap is silently disabled and the function falls back to filling the test set from lookback.
- **Source** — `compute_lookback_test_size` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py)

#### `modeling.instructions.test_lookback_floor`

Hard floor: never put fewer than this many lookback sales in the test set (subject to availability — if lookback only has 10 sales, the floor is silently 10). When the cap above would push the lookback count below the floor, the cap is overridden — the floor is treated as a hard requirement for a usable ratio-study sample, and a slight overrepresentation is preferred to a too-thin holdout.

- **Default** — `15` (rule-of-thumb minimum for IAAO-style COD confidence intervals)
- **Set to `null`** to disable the floor.

The floor doesn't act as a ceiling: when the cap allows more lookback than the floor (the common case), the function takes as much lookback as cap and availability allow — well above the floor.

#### `modeling.instructions.test_strat_fields_improved`

List of fields to stratify improved-sales splits by. `sale_year` is always appended automatically. Numeric continuous fields are quantile-binned to 4 strata before being used as labels.

- **Default** — `null`, which auto-resolves to:
  - `bldg_effective_age_years` if the column exists, otherwise `bldg_age_years`
  - `bldg_area_finished_<unit>` where `<unit>` is `sqft` or `sqm` per the locality's `units` setting
- **User override example** —

  ```json
  "test_strat_fields_improved": ["neighborhood", "bldg_quality_num"]
  ```

  The defaults are *not* added when an explicit list is provided. `sale_year` is still appended.

- **Source** — `_resolve_strat_fields_improved` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py)

#### Disabling the rule entirely

To revert to the pre-rule behavior ("test set is filled from the lookback period first, then from older sales") for a single jurisdiction, set both knobs to `null`:

```json
"modeling": {
  "instructions": {
    "test_lookback_floor": null,
    "test_lookback_cap_ratio": null
  }
}
```

This is rarely useful in production but is the right setting for synthetic-data tests where there are no non-lookback sales to draw from.

### `modeling.instructions.feature_selection.thresholds` and `.weights`

Fine-tune the variable-selection scoring used during model setup. The thresholds gate inclusion (correlation, VIF, p-value, t-value, ENR coefficient, adjusted R²); the weights control how each test contributes to the composite score.

- **Default** (from template) —

  ```json
  {
    "thresholds": {
      "correlation": 0.1, "vif": 10, "p_value": 0.05,
      "t_value": 2, "enr_coef": 0.01, "adj_r2": 0.05
    },
    "weights": {
      "vif": 3, "p_value": 3, "t_value": 2,
      "enr_coef": 2, "corr_score": 2, "coef_sign": 2, "adj_r2": 1
    }
  }
  ```

- **Source** — `modeling.instructions.feature_selection` in [openavmkit/resources/settings/settings.template.json](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/resources/settings/settings.template.json), consumed in `model_runner.py`.
- **`correlation_strength`** (optional, no default) — a first pass of the correlation test: a variable whose correlation with price is weaker than this, in absolute value, is dropped right away, before the combined score (strength × clarity²) is worked out, so it neither gets a score nor lowers the other variables' clarity. Unset, there's no first pass.
- **`correlation_overlap`** (in `feature_selection`, default `true`) — whether the correlation test counts a variable's overlap with the others: its clarity in the combined score, and the second pass that drops a variable more correlated with a stronger one than with price. `false`: the score is the correlation with price alone and nothing is dropped for overlapping, so overlap is left to the VIF test.
- **When to use** — your standard variable-selection results don't reflect domain knowledge. Loosen `correlation` to keep weak-but-meaningful features, or tighten `vif` to drop more multicollinear ones.

### `modeling.instructions.<main|vacant>.ensemble`

Configure how individual model predictions get combined into an `ensemble` prediction. Three types are supported.

#### `type: "median"` (aka `"default"`) — global greedy ensemble

```json
"main": {
    "run": ["mra", "multi_mra", "local_area", "lightgbm"],
    "ensemble": { "type": "median" }
}
```

`"default"` is an alias for `"median"` (and is the value used when `type` is omitted entirely) — both behave identically.

Runs a greedy backward-elimination over the candidate models: starts with all of them combined via per-row **median**, then drops the model whose removal *improves* (lowers) the test MAPE, and repeats until removing any further model would only hurt. The surviving subset is combined element-wise via median (not mean — median is robust to a single model going wild on a particular parcel) and the result is named `ensemble`. Useful when one or two models are weakening the combination and you want them auto-pruned.

- **Optional** `models` — explicit list of models to ensemble. **By default this is treated as a whitelist: exactly these models are combined, with no greedy pruning.** Defaults to all models that ran except `assessor` and `ground_truth`. Any listed model that produced no results for a given model group is dropped with a warning.
- **Optional** `optimize` (bool) — whether to run greedy backward-elimination. Its default depends on `models`:
  - `models` omitted → `optimize` defaults to **`true`** (optimize over every model that ran — the historical default).
  - `models` given → `optimize` defaults to **`false`** (use the listed models exactly).
  - Set `"optimize": true` *with* a `models` list to optimize *from* that whitelist (treat it as a candidate pool to prune).
  - Set `"optimize": false` *without* a `models` list to combine every model that ran with no pruning.
- **Source** — `_perform_default_ensemble` in [openavmkit/model_runner.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/model_runner.py)

```json
"main": {
    "run": ["mra", "multi_mra", "local_area", "lightgbm", "xgboost"],
    "ensemble": { "type": "median", "models": ["mra", "lightgbm", "xgboost"] }
}
```

The example above ensembles *exactly* `mra`, `lightgbm`, and `xgboost` (no pruning). Add `"optimize": true` to instead greedily prune that three-model pool down to its best-MAPE subset.

#### `type: "mean"` — global greedy ensemble (mean aggregation)

```json
"main": {
    "run": ["mra", "multi_mra", "local_area", "lightgbm"],
    "ensemble": { "type": "mean" }
}
```

Identical to `median` — same `models` whitelist and `optimize` semantics — except component predictions are combined element-wise via **mean** instead of median. Use this when you want every surviving model to pull on the result proportionally (no robustness clipping); prefer `median` when you want a single model going wild on a particular parcel to be ignored.

- **Optional** `models` — explicit list of models to ensemble (whitelist by default). See `median` above.
- **Optional** `optimize` (bool) — whether to greedily prune. See `median` above for the default rules.
- **Source** — `_perform_default_ensemble` (with `agg="mean"`) in [openavmkit/model_runner.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/model_runner.py)

#### `type: "local"` — best-model-per-location

```json
"main": {
    "run": ["mra", "multi_mra", "local_area", "lightgbm"],
    "ensemble": {
        "type": "local",
        "locations": ["neighborhood_filled", "city"]
    }
}
```

For each unique value of each location field, finds the single best-MAPE model on the **training** set and assigns that model's prediction to parcels in that location. When a parcel matches multiple location levels (e.g. a specific neighborhood AND a city), the more specific match wins. Parcels whose location values weren't seen in training fall back to a global best-model pick.

This is **not averaging** — at each parcel, exactly one model's prediction is used. The choice varies across the locality.

- **`locations`** — list of categorical fields to partition by, ordered specific → general (the painter walks the list and the *most specific* match wins). If omitted, falls back to `field_classification.important.locations`.
- **Only valid for `main`** — the vacant stage supports `median`/`mean` but not `local`.
- **Source** — `_perform_local_ensemble` and `_run_local_ensemble_test_and_paint` in [openavmkit/model_runner.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/model_runner.py)
- **When to use** — different sub-markets favor different models (e.g. tree-based dominates dense urban neighborhoods where it has plenty of sales, but multi-MRA wins in rural areas where signals are sparser). Local ensemble lets each neighborhood pick its own winner. Avoid when (a) you have very few sales per location (many locations will pick a model based on noise), or (b) you want a single coherent global prediction for explainability.
- **Pairs naturally with** — model engines that themselves vary by location (`multi_mra`, `local_area`, `gwr`), since they often dominate in different parts of the locality.

#### Ensemble interpretability output

All three types reassemble the ensemble's own `params_<subset>.csv` / `contributions_<subset>.csv` (and a `contributions_map.parquet`) from the member models, plus an `ensemble_meta.json` recording the resolved type and member list. Because each strategy is a per-row convex combination of members, the decomposition reconstructs the ensemble prediction exactly: `mean`/`median` average the members' per-feature contributions for the row, `local` passes through the selected model's. Members that don't emit per-feature contributions (e.g. `local_area`, naive baselines) fold into the ensemble's base term rather than breaking the reconstruction. `weights_<subset>.csv` records each member's weight in every row, one column per member: a `median` can take neighboring rows from different models, and this shows which. Each row sums to 1 (0 if no member had a prediction). See [models_reference.md § 3.4](models_reference.md) and `_write_ensemble_contributions` in [openavmkit/model_runner.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/model_runner.py).

### `modeling.try_variables.variables`

Run a dedicated variable-importance experiment over a custom set of candidate variables before main modeling. Surfaced via [openavmkit.pipeline.try_variables](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/pipeline.py).

- **Source** — `try_variables` in [openavmkit/model_runner.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/model_runner.py)
- **When to use** — you have hypotheses about which variables matter and want a slower, more thorough comparison than the auto-reduction step does inline.

---

## 7. Analysis & QA

### `analysis.sales_scrutiny` — drops, keeps, passes and the flags file

Sales scrutiny (`run_sales_scrutiny`, notebook 2) flags sales by heuristic (same deed and date, same date and price, sold vacant but the building is older than the sale) and as outliers among clusters of similar sales.

- **`drop.clusters`**, **`drop.heuristics`** — whether the flagged sales are dropped. Explicit `drop_cluster_outliers` / `drop_heuristic_outliers` arguments win; without either, `run_sales_scrutiny` defaults to `false` / `true` and `headless.run_stage("clean")` to `true` / `true`.
- **`heuristics`** — turn single checks off: `{"dupe_deed_date": false}`, `dupe_date_price`, `bulk_deed`, `false_vacant` (all on by default; `heuristics_enabled: false` turns them all off).
- **Newer checks, off unless turned on** (`heuristics.<name>: true`):
  - `nominal_price` — a price above zero but under `nominal_price.below` (default 1,000): a nominal deed ($10), not a price. The flag's `detail` is the price.
  - `built_after_sale` — sold as improved, but the building was built after the sale year: likely land when sold.
  - `vacant_priced_improved` — sold as vacant for at least half the median improved sale in its model group and location: likely had a building. `vacant_priced_improved: {"share": 0.5, "location": "neighborhood", "min_sales": 3}` (location defaults to sales scrutiny's `location`; compared only with at least `min_sales` improved sales there).
  - `same_surname` — buyer and seller share a surname: possibly a sale between family. Surnames come from `deed_grantor_surname` / `deed_grantee_surname` where filled, else from `deed_grantor` / `deed_grantee` read with `same_surname.pattern`, a regular expression with a `surname` group (default: the first word, "SMITH JOHN A"; `^\s*(?P<surname>[^,]+),` reads "Smith, John"). A name with several people ("SMITH JOHN & MARY JONES") is split on `&`, `;`, `/` and `AND`; a one-word part is a given name sharing another part's surname ("SMITH JOHN & MARY", "JOHN & MARY SMITH"). A name with any of `same_surname.skip_words` (default `SURNAME_SKIP_WORDS`: LLC, INC, TRUST, BANK, COUNTY…) is not a person and has no surname. `surnames(name, pattern)` shows what a name gives. If the names are too irregular to read, provide the surname fields from your own cleanup.
- **`patterns`** (default `"classic"`) — how a flagged cluster outlier is diagnosed. With `"strict"`, each of its price, price per area and size is rated against its cluster by the thresholds sales are flagged at (`low`: more than 2 standard deviations below the median, or 0.35× the median or less and more than one deviation below; `high`: more than 2 above, or 4× the median or more; else `in` range: the ratios matter in a small cluster, whose spread the outlier itself stretches) and it gets exactly one of the five patterns: 1 size low or high with price per area low or high; 2 low price, low price per area; 3 high, high; 4 price in range, price per area high; 5 price in range, price per area low (2–5 with size in range). A flagged sale that fits none is pattern `other`: flagged, never dropped. Classic reads "low price" as any price under the median and its size test always passes, so a sale can show several patterns.
- **`keep_file`** — a CSV with a `key_sale` column: sales you've looked at and kept. They are still flagged, but never dropped by scrutiny. (`invalid_key_file` is the opposite: sales always dropped.)
- **`passes`** (default `1`) — with `2` or more, each cluster that had a sale flagged is compared again without it. One far-off sale stretches its cluster's spread, which can hide another (a sale at 1% of the median with a sale at 10× the median in the same cluster of eight). Later passes use the ratio thresholds only (4× the median or more; 0.35× or less and more than one deviation below), because a small cluster without its outlier has a narrow spread and 2 deviations would set aside ordinary sales.
- **`fields_categorical`**, **`fields_numeric`**, **`location`** — what makes sales "similar" (see `make_clusters`). (The template's former `fields_categorical_improved` key was never read.)

- **`write_flags`** (default `false`) — write the flags file below. Off, the checks run and drop exactly as with it on; nothing is written (and an earlier run's flags file is removed, so none is left out of date).

**The flags file**, `out/sales_scrutiny/flags.parquet` (with `write_flags: true`): every sale a check flagged, one row per sale and check, whether it was dropped or not — `key_sale`, `key`, `model_group`, `check` (`dupe_deed_date`, `dupe_date_price`, `false_vacant`, `built_after_sale`, `vacant_priced_improved`, `same_surname`, `excluded` for `invalid_key_file`, or `cluster`), and for cluster flags `vacant`, `ss_id`, `count` (sales it was compared with), `price`, `price_per_area`, `area`, `median`, `stdev`, `relative_ratio`, `med_dist_stdevs`, `rules` (the thresholds crossed: `below_2sd`, `above_2sd`, `4x_median`, `0.35x_median`), `pattern` (which of the five anomalies, e.g. `"2"`, or `"other"`), `scrutiny_pass`, `bimodal`, `price_rating`, `per_area_rating`, `size_rating` (`low`, `in`, `high`), `price_median`, `price_dist`, `size`, `size_median`, `size_dist` (the cluster's median price and size, and the sale's distance from them in standard deviations), `flag_only` (shown, never dropped); for the newer heuristics `detail` (e.g. `"built 2023"`, the shared surname); then `kept` and `dropped`. Each part also writes its own (`out/sales_scrutiny/<model_group>/flags.parquet`, `heuristics/`, `excluded/`).

- **Source** — `run_sales_scrutiny` in [openavmkit/pipeline.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/pipeline.py), [openavmkit/sales_scrutiny_study.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/sales_scrutiny_study.py)

### `analysis.outliers.skip`

List of model groups to exclude from outlier analysis entirely.

- **Source** — `identify_outliers` in [openavmkit/pipeline.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/pipeline.py)
- **When to use** — small or unusual model groups where the outlier heuristics generate too many false positives.

### `analysis.outliers.model_groups.<id>` and `analysis.outliers.default`

Per-model-group outlier detection config; if no entry exists for a model group, `default` is used. Each entry can specify which model type's predictions to use for each of `main`, `vacant`.

- **Source** — `identify_outliers` in [openavmkit/pipeline.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/pipeline.py)

### `analysis.sales_scrutiny.deed_id` and `analysis.sales_scrutiny.jurisdiction`

Settings for the multi-parcel ("bulk") deed heuristics in `run_heuristics`. A bulk deed conveys several parcels for one price, and that one price usually ends up on every parcel's sales record, so none of those sales is a usable per-parcel price. They're flagged and, by default, dropped:

| Flag | Fires when | Report in `out/sales_scrutiny/` |
|---|---|---|
| `flag_dupe_deed_date` | Two or more sales share a deed and a sale date. Needs `deed_id`. Sales with a blank deed are never matched to each other. | `duplicated_deeds_and_dates.xlsx` |
| `flag_dupe_date_price` | Two or more sales share a sale date and sale price. **Without `deed_id`**, every such sale is flagged: it's the only bulk-deed signal available. **With `deed_id`**, a sale is flagged only if it shares its deed with another sale in the group, a sale in the group has a blank deed, or the same parcel appears twice; sales on separate, known deeds are kept. | `duplicated_dates_and_prices.xlsx` |
| `flag_bulk_deed` | The sale's deed covered more than one parcel when the sales were loaded (`sale_parcel_count` > 1, counted in `process_data` before invalid sales are removed). Catches a bulk deed whose other rows were invalid and so left nothing for the duplicate checks to match. | `multi_parcel_bulk_deeds.xlsx` |

- **`deed_id`** — name of the sales column holding the deed or document number (e.g. `"deed_num"`). Deeds are matched on this plus `sale_date`, since some systems reuse numbers across years. Set it if your data has one: it's what lets `flag_dupe_date_price` spare coincidental same-price sales, and it makes `sale_parcel_count` work when `key_sale` is per parcel (the usual convention). Without it, deeds are identified by `key_sale`, which only finds bulk deeds if your `key_sale` is the deed number.
- **`jurisdiction`** — optional column name (e.g. a city or township field). When set, matches only happen within the same jurisdiction, for jurisdictions that reuse deed numbers or where same-day, same-price coincidences across towns are common. It's only applied where the column exists: `sale_parcel_count` is computed before sales are joined to the universe, so a universe-only jurisdiction field isn't used for that count.
- **If `key_sale` is your deed number,** don't dedupe sales on `key_sale` alone at load time: that collapses a bulk deed's rows into one before they can be counted. Include `key` in the dedupe `subset`.
- **Source** — `run_heuristics` in [openavmkit/sales_scrutiny_study.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/sales_scrutiny_study.py); helpers in [openavmkit/utilities/sales_scrutiny.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/sales_scrutiny.py)

### `analysis.ratio_study.trim.<model_group>.max_percent`

Maximum fraction of records the ratio study is allowed to trim as outliers when computing trimmed statistics (COD-trim, PRD-trim, etc.).

- **Default** — `0.1` (10%)
- **Source** — `get_max_ratio_study_trim` in [openavmkit/utilities/settings.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/settings.py)
- **When to use** — your sales data is unusually noisy and the default 10% trim is masking real volatility, or unusually clean and a tighter cap is appropriate.
- **Diagnostic** — if your **untrimmed COD is several multiples of your trimmed COD** (5×–20×), you have a small number of extreme sale-vs-prediction mismatches dragging the means. Don't just raise `max_percent` to silence them — that hides bad data and can mask sales-chasing in the assessor baseline. See [tutorial.md → "When untrimmed COD is much worse than trimmed COD"](tutorial.md#when-untrimmed-cod-is-much-worse-than-trimmed-cod) for the full diagnostic flow including the sales-chasing sub-check.

### `analysis.ratio_study.breakdowns`

A list of extra ways to slice the ratio study, each reported alongside the overall results. Each entry names a field with `by` (a field name, or `"<loc_neighborhood>"`-style important-field reference). Categorical fields get one slice per value. Numeric fields are sliced by **one** of:

| Option | Slices | Example |
|---|---|---|
| `quantiles: N` | N equal-count bins, labeled by percentile and value range (e.g. `" 20th %ile<br>(127,000 - 159,000)"`). Ties collapse, so you can get fewer than N. | `{"by": "sale_price", "quantiles": 10}` |
| `bins: [edges]` (+ optional `bin_labels`) | Bins between the edges you give, `(a, b]` with the lowest edge included. One label per bin; default labels are `"a - b"`. Edges must be strictly increasing numbers, and labels must be unique. Sales outside the edges are left out with a warning. | `{"by": "pct_vacant", "bins": [0, 0.1, 0.25, 0.5, 1.0], "bin_labels": ["0-10%", "10-25%", "25-50%", "50-100%"]}` |
| `slice_size: S` | Fixed-width bins of width S, labeled as whole numbers. | `{"by": "bldg_age_years", "slice_size": 10}` |

If a numeric entry has none of these, each distinct value gets its own slice. If `bins` is given, it takes precedence over `quantiles`.

- **Default** — `[{"by": "sale_price", "quantiles": 10}]` (from template)
- **Missing values** — sales with a missing value in the `by` field are left out of that breakdown (they still count in the overall results). A field with no numeric values is skipped with a warning.
- **Small slices** — slices with too few sales for a reliable ratio study are pooled into one "N other groups with count < 15" row.
- **Source** — `_run_ratio_study_breakdowns` and `_compute_breakdown_edges` in [openavmkit/ratio_study.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/ratio_study.py)

### `analysis.ratio_study.look_back_years`

How many years before the valuation date to include sales from when running the ratio study.

- **Default** — `1` (from template)
- **Source** — `get_look_back_dates` in [openavmkit/utilities/settings.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/settings.py)
- **When to use** — your jurisdiction expects a multi-year ratio-study window, or you want to widen the sample for low-volume model groups.

### Value-field studies: `run_value_field_studies`

Ratio, vertical-equity and horizontal-equity studies on any value field (the assessor's market value, say), every model group and overall, with no modeling, written to `out/studies/<field>.json`. Arguments beyond the window and fields, all optional:

- **`sale_field`** (`"sale_price"`) — the price values are compared with: as sold (the formal ratio study), or e.g. `sale_price_time_adj`.
- **`trim_outliers`** (`False`), **`iqr_factor`** (`1.5`), **`trim_share`** (`0.10`) — also study each model group without its outlying ratios: outside the IQR fences, the quartiles located as the Standard does (Appendix C.4: positions 0.25n + 0.25 and 0.75n + 0.75), at most `trim_share` of the group, the furthest out first (Appendix C.5: no more than 10% under 30 sales, 20% in the most extreme cases; 5 to 10% for larger). `trimmed_study` sits beside the study of every sale — the Standard says trimmed and untrimmed statistics can't be compared or read the same way (C.6), so both are kept — with the trimmed sales listed per group under `trimmed`; the overall study's `count_trimmed`. Each sale studied, its ratio and whether it was trimmed, goes to `out/studies/<field>.sales.parquet`.
- **`median_ci`** (`"bootstrap"`) — `"iaao"`: the median's order-statistic interval of the Standard's Appendix D.2 (as the VEI uses, and openratiostudy.com).
- **`standards`**, **`classes`** — judge each model group against the Standard on Ratio Studies exposure draft (May 2026): `IAAO_STANDARDS` or your own, and each group's property category (`residential` 5–15, `residential_homogeneous` 4–10, `residential_rural` 10–20, `apartments` 7–20, `commercial` 10–25, `vacant` 10–20, `agricultural` 10–25: Table 7's COD ranges; or none: not judged). Adds `verdict` per group (`true` met, `false` missed, `null` neither): **level** met with the median in 0.90–1.10, missed only when its whole confidence interval is outside (11.1); **COD** met within the range, missed above it, `cod_low` below it (suspect, possibly sales chasing: 11.2.5); **PRB** met within ±0.05, missed outside ±0.10 (glossary); **VEI**, the primary vertical test, missed only when significantly outside ±10% (`vei_verdict`: `compliant`, `not_significant` — beyond ±10% but the end groups' intervals overlap, or the significance is within 10% — `regressive`, `progressive`, `insufficient`: Appendix E steps 5–7). The **PRD** is reported but not judged: the draft no longer uses it for compliance (Table 4). The vertical study also carries the **MKI** (Modified Kakwani Index; 1 is equitable, some consider 0.95–1.05 or 0.90–1.10 optimal: Appendix F), reported, not judged.
- **`region`** — a location field (a neighborhood): adds `regions`, the median ratio by the price level of the region each sale is in (the region's median market value proxy), regions grouped as the VEI groups sales, with the same index, significance (the highest- and lowest-median groups) and reading — openratiostudy.com's "neighborhood price level" statistics, not an IAAO test. Where the VEI by sale finds low-priced sales over-assessed but this is flat, the cause may be invalid sales at low prices in dear areas rather than real inequity. The per-sale table then carries the region (and latitude and longitude where the sales have them).
- The vertical study now carries `vei_strata` (each percentile group's sales, median and interval).

### `analysis.ratio_study.sales_chasing`

Optional thresholds for the **sales-chasing check** in the ratio study report (see [tutorial.md](tutorial.md)). The check probes whether the assessor's values look suspiciously tight on *sold* parcels relative to how uniformly they treat *similar* parcels — the signature of pushing assessed value toward sale price. It runs three signals: a ratio spike at 1.0, a COD-CHD divergence (mirrors the model utility scorer's `sales_chase_score`), and a pre- vs. post-valuation COD gap.

- **Default** — empty `{}` (uses built-in thresholds)
- **Source** — `detect_sales_chasing` in [openavmkit/sales_chasing.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/sales_chasing.py)
- **Keys** (all optional) — `spike_eps` (default `0.02`), `spike_min_share` (`0.10`), `spike_ratio_vs_ref` (`1.5`), `cod_ratio_max` (`0.7`), `chd_ratio_min` (`0.9`), `oos_cod_jump` (`1.5`). Each key is forwarded directly as a keyword argument to `detect_sales_chasing`.
- **When to use** — the defaults flag tight-to-moderate chasing while leaving honest rolls alone; loosen `cod_ratio_max` / raise `spike_min_share` if you get false positives in a jurisdiction with genuinely excellent assessments, or tighten them to catch subtler chasing.

> **Note** — the check compares the assessor (`assr_market_value`) against our own model (`prediction`) as a baseline, so it only runs when both are present. The post-valuation signals assume `valuation_date` is aligned with the assessor's roll-close date.

### `analysis.ratio_study.assessor_holdout`

Declares how the assessor's values relate to openavmkit's test holdout, controlling whether the assessor is shown head-to-head on the **random pre-valuation "Test" holdout** (it is always shown on the post-valuation holdout and the full study set).

- **Default** — `"unknown"` — we can't know the holdout status of values we didn't generate, so the assessor is left off the random holdout to avoid a comparison that isn't like-for-like. (This is not a judgment on the assessor; see [the basics → comparing against the assessor](the_basics.md#comparing-against-the-assessor).)
- **`"shared"`** — you certify the assessor's values honor this same test holdout, so the assessor **is** shown on the random holdout. Use this when *you* are the assessor (or know the holdout status). See [the basics → when you are the assessor](the_basics.md#when-you-are-the-assessor).
- **Source** — `get_assessor_holdout_mode` in [openavmkit/utilities/settings.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/settings.py)

### `analysis.ratio_study.outside_models`

Models whose values were made outside openavmkit: a vendor's AVM or last year's values, run as `pass_through` models. Like the assessor's, their holdout status is unknown, so they're left off the random pre-valuation holdout whenever the assessor is (that is, unless `assessor_holdout` is `"shared"`); they're still shown on the post-valuation holdout and the study set.

- **Default** — none: every model is shown on the holdout, as before.
- **Source** — `get_outside_models` in [openavmkit/utilities/settings.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/settings.py)

### `analysis.ratio_study.study_set_predictions`

Which predictions the models are judged by on the **study set** (the sales in the `look_back_years` before the valuation date, where the assessor is audited).

- **Default** — `"all"` — each model's predictions on every sale, most of which it trained on: right for auditing the values a model writes, but they flatter the models when set beside the assessor's.
- **`"holdout"`** — each model's holdout predictions, every sale valued by a model that never saw it. Under cross-validation every sale has one, so the study set keeps all its sales; with a single split, only the study-set sales drawn into the holdout are left. The assessor's figures don't change (its values are the same either way), nor does the CHD (on every parcel).
- **Source** — `get_study_set_predictions` in [openavmkit/utilities/settings.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/settings.py)

### `modeling.instructions.test_keys_file`

Optional. Supply your own holdout instead of openavmkit's randomly-drawn one: a CSV in your `in/` folder listing the `key_sale` values that should form the **test set**. openavmkit uses them as the canonical split (training on everything else for each model group, never on post-valuation sales). Useful when your assessment roll was built holding out a known set of sales and you want both your roll and openavmkit's models scored on exactly those sales.

- **Default** — unset (openavmkit draws the split per `test_train_frac` / `random_seed`)
- **Format** — path relative to `in/` (e.g. `"my_holdout_keys.csv"`); CSV with a `key_sale` column (or a single-column file)
- **Source** — `_read_provided_test_keys` / `_do_write_canonical_split` in [openavmkit/data.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/data.py)
- **When to use** — you are the assessor and know your roll's holdout; typically paired with `analysis.ratio_study.assessor_holdout: "shared"`.

---

## 8. Caching & checkpoints

### 8.1 Three cache layers

OpenAVMKit caches expensive intermediate results in three places:

- **Notebook checkpoints** at `<locality>/out/checkpoints/` — per-notebook intermediate state, written by every `from_checkpoint(...)` call.
- **Enrichment cache** at `<locality>/cache/` — used internally by enrichment steps that pull from remote sources (OpenStreetMap, Census, Overture) or do heavy local computation (street networks, distance calculations).
- **Saved model parameters** at `<locality>/out/models/<model_group>/.../` — tuned hyperparameters and bandwidths from previous model runs (XGBoost / LightGBM / CatBoost Optuna results, GWR bandwidth, kernel regression bandwidth).

The first two layers are *designed* to self-invalidate when the relevant inputs or settings change. The third layer (saved model parameters) has different semantics — see § 8.4 below.

### 8.2 The notebook checkpoint system

Every cell that wraps a function call in `from_checkpoint(...)` saves its result to disk:

```python
sup = from_checkpoint(
    "1-assemble-02-process_data",
    process_dataframes,
    {"dataframes": dataframes, "settings": settings}
)
```

On re-run, the cell reads `out/checkpoints/1-assemble-02-process_data.parquet` (or `.pickle`) and **skips the function call entirely**. This is the mechanism that lets you stop and resume between notebooks.

**Public API:**

- `from_checkpoint(path, func, params, use_checkpoint=True)` — load if cached, otherwise run and save. Pass `use_checkpoint=False` to bypass the cache (always re-run and overwrite the saved result).
- `delete_checkpoints("<prefix>")` — delete all checkpoints starting with the given prefix (e.g. `delete_checkpoints("1-assemble")` clears all of notebook 1's intermediate state)
- `clear_checkpoints = True` at the top of a notebook — convention used in the pipeline notebooks; combined with a `delete_checkpoints("<this_notebook>")` call, gives you a one-flag "start fresh" toggle

**Source** — [openavmkit/checkpoint.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/checkpoint.py).

### 8.3 The enrichment cache

Enrichment steps that pull from remote sources or do heavy computation (streets, OSM features, Census joins, Overture footprints, distance calculations) cache their intermediate results under `<locality>/cache/`. Each cached entry is written alongside a "signature" — typically the relevant settings subtree — and the cache is invalidated automatically when the signature changes.

Cost characteristics:

| Enrichment | Cold-cache cost |
| --- | --- |
| OSM streets | Minutes to **hours** for a large bbox |
| Overture footprints | Minutes |
| Distance / proximity (per feature) | Seconds to minutes |
| OSM feature pulls (parks, water, transit, etc.) | Seconds to minutes |
| Census | Seconds |

Streets in particular benefit from caching — a fresh run on a large jurisdiction can take hours, but cached re-runs complete in seconds.

**Source** — [openavmkit/utilities/cache.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/cache.py).

### 8.4 Saved model parameters — different semantics

This is a separate concern from the other two layers. Tunable models (XGBoost, LightGBM, CatBoost via Optuna; GWR via bandwidth search; kernel regression via bandwidth search) can save their tuned parameters to disk after a successful tuning run, so subsequent runs can skip the (expensive) parameter search.

**Files written** (under `<locality>/out/models/<model_group>/<subdir>/`):

| File | Produced by | Contains |
| --- | --- | --- |
| `<slug>_params.json` | XGBoost / LightGBM / CatBoost / NGBoost (Optuna) | Best tuned hyperparameters from the last *completed* search |
| `<slug>_study_<fingerprint>.journal` | XGBoost / LightGBM / CatBoost / NGBoost (Optuna) | **Transient** incremental trial log for crash-resume; deleted on a clean finish (see below) |
| `<model_name>_bw.json` | GWR | Optimal bandwidth from the last search |
| `kernel_bw.pkl` | Kernel regression | Optimal per-variable bandwidth from the last search |

**Mechanism** — controlled by two flags passed to the model runners (`run_xgboost`, `run_lightgbm`, `run_catboost`, `run_gwr`, `run_kernel`):

- `save_params=True` — write the tuned params after a successful tuning run
- `use_saved_params=True` — on a re-run, read the saved file and skip the tuning search

**The trade-off** — different from the other two cache layers:

- **Delete the file → forces a fresh hyperparameter search.** The next run re-tunes from scratch. Slow, but adapts to changes in your training data.
- **Keep the file → skips the parameter search.** The next run uses the saved hyperparameters and trains the model with them. Fast, but the model is constrained by the *previous* run's tuning even if your training data has shifted.

> **In other words**: the saved params don't cache *predictions*. The model still re-fits on whatever training data it sees. They cache the *tuning step* — the search for which hyperparameters to use. That's a much bigger deal for tree-based models with deep search spaces (Optuna trials can take minutes to hours) than for fast-fitting linear models.

**Crash-resume during tuning** (Optuna tree models, when `save_params=True`) — the parameter search itself can take a long time, so it is made resumable. While a study runs, each completed trial is appended to a journal file `<slug>_study_<fingerprint>.journal` next to the eventual `<slug>_params.json`. If the run is interrupted (crash, `Ctrl-C`, OOM, killed job), the next run **reattaches to that journal and continues from the last completed trial** rather than restarting at trial 0; it runs only the *remaining* trials needed to reach `n_trials`. On a clean finish, `<slug>_params.json` is written and the journal is **deleted** — so a leftover `*_study_*.journal` file always means "the last tuning run was interrupted and will be resumed."

The `<fingerprint>` is a short hash of the feature columns, training-row count, and `n_trials`. It scopes the journal to its exact search context: if you change `ind_vars`, the sales window, or the trial budget, the fingerprint changes, the old journal no longer matches, and it is discarded (not resumed) — so you never silently mix trials scored against a different objective. Implementation: `_resumable_study` / `_study_fingerprint` in [tuning.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/tuning.py), driven by `_get_params` in [modeling.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/modeling.py). When `save_params=False` tuning stays fully in-memory (no journal). GWR/kernel bandwidth searches are single-shot and are not journaled.

**When to delete saved params:**

- You've meaningfully changed the training data (different sales, different features, different model group definitions, different fill rules) and want the tuning to adapt.
- You suspect the previous tuning was over-fit to a transient quirk of the data.
- Your jurisdiction-specific characteristics changed in a way that should affect which hyperparameters are best.

**When to keep them:**

- You want fast, reproducible re-runs (e.g. for iterating on downstream analysis without paying the tuning cost again).
- You're confident the previous tuning is still appropriate — incremental data changes that aren't likely to shift the optimal hyperparameters.

### 8.4.1 Reproducibility — `modeling.metadata.seed`

The tree-based models (XGBoost, LightGBM, CatBoost, NGBoost, lcomp) involve randomness in both the Optuna hyperparameter search and the model fit; MRA does not. To make their output reproducible, all of that randomness is fed from a single seed at `modeling.metadata.seed`.

- **Default** — `42`. Modeling is **always deterministic**; there is no nondeterministic mode. Change the integer to vary the seed; a `null`/absent value falls back to `42`.
- **Effect** — the seed is threaded into the Optuna TPE sampler, the cross-validation folds, and the final model fits (`get_model_seed` in [utilities/settings.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/utilities/settings.py); `_seeded_sampler` in [tuning.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/tuning.py)). Two runs on the same data produce identical hyperparameters and identical predictions.

```json
{ "modeling": { "metadata": { "seed": 42 } } }   // default
{ "modeling": { "metadata": { "seed": 12345 } } } // a different reproducible run
```

**Determinism does NOT cost parallelism.** A naive seeded search would have to run serially, because Optuna's TPE sampler proposes each trial from the results of *completed* trials — so under `n_jobs=-1` the racing completion order makes the search non-reproducible even with a seeded sampler. OpenAVMKit sidesteps this for XGBoost and LightGBM with **synchronous batched ask-and-tell** (`_run_batched` in [tuning.py](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/tuning.py)):

1. A batch of trials is *asked sequentially* — parameters are sampled in a deterministic order (never inside the parallel section, which would race on the sampler RNG).
2. The batch is *evaluated in parallel*; each fit is single-threaded so it is itself bit-reproducible and doesn't oversubscribe cores.
3. Results are *told back in ask order*, so the study's state after each generation is identical run-to-run regardless of who finished first.

You get reproducibility **and** up to batch-width parallelism. The only cost is that TPE adapts once per batch instead of once per trial — a minor sample-efficiency nuance, not a speed or correctness one. CatBoost and NGBoost tune serially (CatBoost's pruning is hard to parallelize deterministically; NGBoost isn't thread-safe) but are still fully reproducible via the seeded sampler.

> **Interaction with the tuning journal (§8.4).** The seed is part of the resume-journal fingerprint, so changing the seed starts a fresh study rather than resuming one tuned under a different seed. A study that is interrupted and *resumed* is not guaranteed bit-identical to a single-process run (the sampler re-seeds on reattach); clean start-to-finish runs are reproducible.

### 8.5 When self-invalidation isn't enough

The notebook checkpoint and enrichment cache layers are *designed* to invalidate automatically, but it isn't perfect. Edge cases happen:

- A signature comparison can miss a subtle change in inputs
- A partial write (interrupted run, full disk) can leave a corrupt cache file
- A remote source can change shape without changing what the local signature sees

**If you're getting weird behavior — your settings change doesn't seem to do anything, output looks suspiciously similar to a previous run, or an enrichment is missing fields you know it should have — nuke the cache to be safe.**

Symptoms to watch for:

- You changed a value in `settings.json` and the next run produced identical output
- A model group's predictions look identical to the last run despite settings changes
- An enrichment step says it "found cached data" when you expected it to re-fetch
- Distance / proximity columns are missing for features you've added

**How to nuke** (mostly harmless; you'll just pay re-run cost):

| Command | Effect |
| --- | --- |
| `delete_checkpoints("<prefix>")` from a notebook | Clear specific notebook checkpoints (e.g. `"1-assemble"` clears all of notebook 1's state) |
| Set `clear_checkpoints = True` at top of notebook | Convention in pipeline notebooks; clears that notebook's checkpoints on re-run |
| `rm -rf <locality>/out/checkpoints/` | Wipe all notebook checkpoints for the locality |
| `rm -rf <locality>/cache/` | Wipe the enrichment cache entirely |
| Delete `<outpath>/<slug>_params.json`, `<model_name>_bw.json`, or `kernel_bw.pkl` | Force a fresh hyperparameter search on next model run (see § 8.4) |

**Don't nuke prophylactically.** OSM streets and Overture pulls are expensive on a fresh cache — clearing them every run will cost you hours over a project. Hyperparameter searches can also be expensive (Optuna with 100+ trials on a tree-based model can take a long time). Nuke when something feels off, then re-run.

---

## See also

- [Models reference](models_reference.md) — full catalog of model engines, invocation patterns, multi-variant runs
- [The `calc` expression language](calc_reference.md) — the full operator reference for `calc` blocks (used in `data.load.<id>.calc`, `data.process.enrich.calc`, etc.)
- [Configuration](config.md) — `.env`, cloud storage, PDF generation
- [The Basics](the_basics.md) — locality folder structure, terminology
- [Recipe](recipe.md) — public function reference and notebook map
- Real settings examples: `notebooks/pipeline/data/<locality>/in/settings.json`
- The settings template: [openavmkit/resources/settings/settings.template.json](https://github.com/larsiusprime/openavmkit/blob/master/openavmkit/resources/settings/settings.template.json)
