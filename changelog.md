# Changelog
All notable changes to this project will be documented in this file.

## [Unreleased]

### ⚠️ Behavior changes

- **Time adjustment no longer picks land for groups with few vacant sales.** A model group's index is of price per land area when that's close to its price per finished area and at least 30% of its sales are of vacant land. The second test counted every sale with a land area, which is nearly all of them, so a group of condos could be indexed on its units' small shares of land by coincidence, and get a meaningless index. It now counts vacant sales (`vacant_sale`, teardowns included). **What changes:** only groups that were indexed on land with fewer vacant sales than that; they're now indexed on finished area. On OAK box's synthetic Guilford sample, the average error in condos' time-adjusted prices falls from 27% to 4%. Groups with `data.process.time_adjustment.per`, `from_file` or `borrow` set stay as they are. To pick this up in an existing project, re-run from `02-clean.ipynb` with its checkpoints cleared.

## [0.9.1] - 2027-01-02

### ⚠️ Behavior changes

- **A run stops if it can't get its Census data.** With `data.process.enrich.census` on, a failed download or a missing API key only gave a warning, and the run went on without `median_income`, `median_g_rent`, `median_c_rent`, `total_population`, `census_tract` and `census_block_group`, so two runs of the same locality could give different values. A download that fails because the Census servers are busy or unreachable is now tried 4 times, over about a minute, and gives up on a server that doesn't answer. If it still fails, or there is no key, the run stops and says why. **What to do:** if you have Census data on and no `CENSUS_API_KEY`, add the key or set `"enabled": false`. To go on without the data as before, set `"optional": true`, or `"skip_without_key": true` to allow it only when there is no key, as both examples now do; the run then says so, and again at the end of the step. A missing or wrong `fips` or `year` is an error even then.

### New features

- **The Guilford example comes with the county's streams**, in `geo/streams.parquet`. Its settings don't use them yet; add them under `data.load` to try them, for distances say. `get_example("us-nc-guilford")` downloads the file, and keeps the rest of what you have.

### Fixed

- **Census error messages no longer show your API key.** A failed download's message could hold the web address it asked for, key included.
- **OpenAVMKit's warnings show again.** Working out a map projection (`get_crs`), which every run does early on, turned off ordinary warnings (`UserWarning`) for the rest of the session, when it meant to hide one of its own. Messages such as a column's values not converting to numbers, or sales that couldn't be time-adjusted, never appeared. You may see warnings that are new to you; no values change.

## [0.9.0] - 2027-01-01

### ⚠️ Behavior changes

- **Time-adjusted sale prices are brought to the valuation date, not to the last sale.** Each model group's time-adjustment schedule was based at its own last day (its latest sale), so time-adjusted prices, and every value modeled from them, were at that day's price level, a different day for each group, and never read `modeling.metadata.valuation_date`. The schedule is now based at the valuation date: a sale on that day keeps its price, earlier sales are brought forward and later ones back; a valuation date outside the schedule takes its nearest day's level. With no valuation date set, it's January 1 of the current year, as in the rest of OpenAVMKit; that changes values only where sales run past January 1. Where sales stop at the valuation date, values barely move; where the data runs past it, values come down (or up) to the valuation date's market level. On Berks County, PA (sales to June 2026, valuation date 2026-01-01), the estimated effect is commercial values -18%, residential -3%. To pick this up in an existing project, re-run from `02-clean.ipynb` with its checkpoints cleared.
- **Sales with no year built take the building's age from the parcel record.** In 0.8.0, if the sales table had no year built, or left it blank, `bldg_age_years` (and `bldg_effective_age_years`) was 0 on those sales, as if each building was new when it sold, and the parcel's own year never replaced it. Linear models learned the wrong effect of age: on one county, 95% of sales were affected, and the residential median ratio was 0.64. The age is now left blank and filled from the parcel. A recorded year built of 0 or less still gives an age of 0. To pick this up in an existing project, re-run from `01-assemble.ipynb` with its checkpoints cleared.
- **Street frontage on two-way streets is no longer doubled.** `data.process.enrich.streets` gets its streets from an OpenStreetMap graph that holds a two-way street once per direction, and it measured from both copies: a 60 ft lot had 120 ft of frontage on a two-way street, and 60 ft on a one-way one. Each street is now measured once. **What changes:** on two-way streets, `frontage_*`, `osm_frontage_*` and `osm_total_frontage_*` are half what they were, `depth_*` is double, and `land_area_somers_ft` changes to match; one-way streets stay the same. Which street comes first can also change where one-way and two-way streets of the same class meet. Streets cached with a signature (`in/osm/streets.signature.json`) are rebuilt on the next run, which can take a while. For a cache with no signature, delete `in/osm/streets.parquet` yourself. Models that use these fields need to be retrained.
- **Streets are split where their name or type changes, and the same data gives the same frontage every time.** Where a street changed name or type between two intersections, all of it was given one of the names and one of the types, picked in no fixed order, so two identical runs could differ. Each part now has its own.
- **More street frontage fixes in `data.process.enrich.streets`.** Existing caches with a signature are rebuilt.
  - Divided roads, drawn as two lines, are counted once. Lots beside one had up to double the frontage.
  - A street that changes type along a lot keeps all its frontage, under the highest type. Only one type's part was kept.
  - Frontage is measured by length. Every ray counted as a full `spacing`, which was too much on curves.
  - `osm_road_face_*` is the way the lot faces its street. It was about 45 degrees off, and could be opposite for lots west of a street.
  - `max_ray_length` is used. Rays were always 25 m.
  - Unclassified roads, which are minor public roads in OpenStreetMap, rank just above residential ones. They ranked below service roads, so a lot's first street could be an alley or a driveway instead.
  - A streets cache made with other units or settings is rebuilt.
- **A model's entry takes every setting it omits from the `default` entry, as the docs say.** Only `ind_vars` was; `n_trials`, `interactions`, `locations`, `log`, `intercept`, `optimize_vars`, `use_gpu` and `categories` in `default` were ignored for any model with an entry of its own, even an empty one, which used the built-in value (50 trials, say). **What changes:** if your `default` entry has any of these, models with their own entries now use them. To keep a model as it was, set the built-in value in its own entry. A tree model whose `n_trials` changes is tuned again.
- **`mra` and `multi_mra` models with `"log": true` are now clamped by default.** Parcels past the training sales (bigger than any that sold, or with a wrong record) get different, usually much lower, values; the rest keep theirs. Set `"clamp": false` on the model to keep the old values. A model that now takes `"log": true` from the `default` entry (above) is clamped too. See the `clamp` entry under New features.
- **The example localities download themselves, and the old public folder is going away.** `get_example("us-nc-guilford")`, or the first notebook with `data_source = "example"`, downloads the example with no `cloud.json` and no `[cloud]` extra. **What to do:** if you set up an example with a `cloud.json` pointing at `localities-public`, delete that `cloud.json`. Earlier versions of OpenAVMKit download the examples from `localities-public`, which is removed after this release, so upgrade to run them. Owner names and mailing addresses are left out of the data, as are Lee County, FL and Wake County, NC, which were in that folder but not in the docs.
- **The first notebook asks where the data comes from, and uses nothing else.** Set `data_source` beside `locality`: `"example"` downloads one of our examples and never uploads, `"my_cloud"` syncs with the cloud in the locality's `cloud.json`, and `"local"` uses the files you have. It has no default. **What to do:** set it in your copy of `01-assemble.ipynb`, or call the new `get_data(locality, data_source)`. `cloud_sync` can still be called by itself, but without a `cloud.json`, or if it can't connect, it now stops with an error, where it used to skip the sync.
- **Each locality's `cloud.json` says whether you may upload.** It has to have `"access": "read_only"` or `"access": "read_write"`. `AZURE_ACCESS`, `HF_ACCESS` and `SFTP_ACCESS` in `.env` covered every locality at once, and can no longer allow uploads. **What to do:** add `access` to each `cloud.json`; until you do, syncing stops and says so.
- **`cloud_sync` stops when it isn't clear which copy to keep.** A file changed in one place since the last sync is copied to the other, whatever its date. If one was changed in both places, or differs and was never synced, nothing is copied and the files are named, where the newer one used to win. **What to do:** choose with `cloud_sync(locality, keep_mine=[...])` or `keep_cloud=[...]`; your first sync after upgrading may ask. It also prints what it will copy before it starts.
- **A geometry layer with no key and no `dupes` setting keeps its shapes.** It was de-duplicated on its first column, so an overlay such as flood zones or zoning kept one shape per value, and most parcels fell outside all of them. Now only exact copies are dropped. **What changes:** spatial joins and distances from such a layer see every shape. Layers with a key are unaffected, and so is an explicit `"auto"`, which still keeps one shape per value but now warns how many it drops.

### New features

- **`get_example` and `list_examples`**, in `openavmkit.examples` and for notebooks in `openavmkit.pipeline`. Every file is checked against a checksum that comes with OpenAVMKit, a download that was cut off is started again, and a file you changed is never replaced. The settings of both examples, Guilford County, NC and Petersburg, VA, are now in the repository, in `openavmkit/resources/examples`: the docs' links to them work again.
- **Ensembles save each member's weight in every row.** The `ensemble/` folder has a new `weights_<subset>.csv`, with one column per member. A `median` takes each row from its middle model or models, so neighboring parcels can be explained by different ones, and nothing said which. Other output files are unchanged.
- **Any model has a `clamp` setting: it can stop going past its training data.** A parcel unlike any sale was valued from whatever the model learned; a linear model extends its fitted line, which on a log model grows exponentially, and a county's run gave a 203,000 sq ft parcel (largest sale 11,546 sq ft) a value of $7.1 × 10^18, which the median ensemble kept because both linear models blew up. With `clamp` on, whatever the engine, each variable is capped at the range seen in training before predicting, and each prediction is kept between half the lowest and twice the highest sale price it was fit on. Multi-MRA also caps each location's own regression near that location's sales, and MRA and Multi-MRA contributions files get a `clamp` column for what the cap took off. Parcels inside the range are valued as before. Predictions say which parcels were capped (`clamped_variables`, `clamped_value`), and the run prints how many. It can be set for every model in the `default` entry, and is never applied to `assessor`, `pass_through` or `ground_truth`. On by default for `mra` and `multi_mra` with `"log": true`, where it helps real big properties as well as wrong records; off for the rest, where it can undervalue them. See [advanced_settings.md](docs/docs/advanced_settings.md#clamp--dont-extrapolate-past-the-training-data-per-model).

### Fixed

- **Three crashes on rough data and settings:**
  - One sale dated in the 1700s stopped the run with an `OverflowError` when sale ages were worked out.
  - An empty `data.process.merge.sales` or `data.process.merge.universe` failed with `'NoneType' object has no attribute 'columns'`. The error now names the setting.
  - Printing a table with an infinite value, or a duplicate-column warning, failed with a `UnicodeEncodeError` on Windows consoles that don't use UTF-8. Infinity is now written `inf`, not `∞`.
- **A `data.process.reconcile` rule no longer stops a merge it isn't meant for.** The rules are shared by the universe merge and the sales merge, and a rule for a field or dataframe that only one of them has failed in the other, with "not found in any of the dataframes" or a `KeyError`. It's now skipped there. A rule can also name the dataframe that comes first. A field or dataframe that was never loaded is still an error.
- **SHAP charts no longer fail on LightGBM models with no categories.** `03-model` could stop with `ExplainerError: Additivity check failed`, as it did on the Guilford example. The charts now show LightGBM's own contributions, as they already did for models with categories, and as the contribution files always have. Predictions and files don't change; the charts of these models do, slightly.
- **XGBoost no longer fails on the run that builds a locality's streets.** The new frontage, depth and distance columns held numbers stored as objects, which it refuses. Later runs read them from `in/osm/streets.parquet` as numbers, so they worked.
- **`cloud_sync` no longer replaces files you changed.** A newer file on the cloud silently replaced a local one with edits, and a newer local file replaced a colleague's edits on the cloud. See Behavior changes.
- **A cloud download that is cut off no longer leaves a broken file.** The broken file was also newer than the cloud's, so the next sync could upload it over the good one.
- **`cloud_sync` no longer skips a file on Hugging Face.** The first one listed was never downloaded.
- **`cloud_sync` includes subfolders on SFTP,** such as `in/geo/`: they made it fail or were skipped. With an `SFTP_BASE_PATH` that starts with `/`, new folders are now made there, not in the login folder.
- **A streets file made on another computer is used, not rebuilt.** `in/osm/streets.parquet` was rebuilt if the parcels' bounds differed from its signature's in even the last digit, which the same parcels can do on another computer.
- **Street enrichment no longer crashes on small or metric localities.** It failed with a `KeyError` when no parcel had as many as four streets, when no parcel was near a street at all, and in every locality with `locality.units` set to `metric`. All the street columns are now always there: slots with no street have 0 frontage and an `UNKNOWN` name and type. `land_area_somers_ft` is in feet in metric localities too.
- **lcomp refits when its training data changes, not only when its columns or row count do.** With `use_saved_params`, a saved `lcomp_model.json` was reused whenever the training columns, row count and hyperparameters matched, so a re-run over the same sales with different prices (a new time adjustment) or corrected feature values silently valued every parcel from the old fit. On Berks County, PA, a re-run with time-adjusted prices 18% lower left lcomp's commercial values exactly where they were. The cache key now includes a hash of the training features and sale prices. Existing caches no longer match and are refit once.
- **Variable recommendations no longer fail when one variable is left to score.** `calc_correlations` scored each variable's overlap with the others by dividing by how many others there were; with one variable that was 0/0, every score was NaN, the first pass stopped before recording its table, and `_calc_variable_recommendations` failed with `TypeError: 'NoneType' object is not subscriptable`. It happened on a group whose building fields are all zero (vacant land) running any model that starts the recommendations. A variable with nothing to overlap is now fully clear, so its score is its correlation with the target.
- **`local_area` no longer starts the variable recommendations.** It always values from location and the building and land areas, whatever list it's given, so like `multi_mra` it doesn't need the reduced list; a group running only tree models and `local_area` now skips the recommendations step.

### Dependencies

- `lightgbm` 4.6.0 → 4.7.0, `optuna-integration` 4.6.0 → 5.1.0, `census` 0.8.26 → 0.8.27.

## [0.8.0] - 2026-12-17

### ⚠️ Behavior changes

- **`openavmkit.benchmark` is gone: import `openavmkit.model_runner`.** The module was renamed in 0.7.0, which kept the old name as a shim that warned it would be removed in 0.8.0. `import openavmkit.benchmark` now raises `ModuleNotFoundError`; the functions are unchanged under `openavmkit.model_runner`.
- **CatBoost is faster: it uses the cores parallel folds leave idle, and its depth is searched up to 8, not 10.** With folds run in parallel, each fold's CatBoost ran on one thread (19 of 24 threads idle on an assessor's computer), at 25-45 s a tuning trial on a 500-sale group. It now gets the fold's share of the cores (`cores // cv_max_workers`, for its tuning and its fit); CatBoost's results are identical at any thread count. Depth 9-10 trials were the slowest and didn't score better, so the search stops at 8: CatBoost picks from a smaller space, and its saved params and resume journals are re-tuned once (only CatBoost's). On OAK box's 5,000-parcel test county (2 threads a fold): a Try them run 190 s → 119 s, CatBoost's slowest trial 9.2 s → 3.2 s.
- **CatBoost has a `categories` setting, and on Windows it one-hot encodes categories by default: about 15x faster there.** On Windows CatBoost's own encoding of categories (CTRs) costs a flat ~20 ms every boosting round whatever the data (about 1.5 ms on Linux; the same in CatBoost 1.2.8 and 1.2.10, at any thread count, with any CTR setting), so a 600-sale tuning trial took 30-50 s. A CatBoost model entry's new `categories` is `"auto"` (the default: `"one_hot"` on Windows, `"catboost"` elsewhere), `"one_hot"` (up to 255 values; more keeps CTRs) or `"catboost"`. One-hot is a little less accurate (MAPE 0.0729 → 0.0774 on a synthetic 60-value neighbourhood); contributions and SHAP keep one column per variable. **Don't set `"catboost"` on Windows unless you're prepared for a very long run.** The choice is in CatBoost's tuning fingerprint, so Windows re-tunes CatBoost once. See [CatBoost's categories](docs/docs/models_reference.md#catboosts-categories-categories).

- **OpenAVMKit's own text files are UTF-8 on every computer.** It wrote its caches, signatures, saved model parameters and study JSON in the computer's code page, which on Windows is cp1252, not UTF-8. It now writes UTF-8 everywhere, and reads its own files (and your `settings.json` and cloud settings) as UTF-8, falling back to cp1252 for a file an earlier version wrote on Windows; a byte-order mark (Notepad's "UTF-8 with BOM") is no longer an error. On Linux and macOS nothing changes. A test (`tests/test_text_encoding.py`) fails on any text read or write that doesn't name its encoding.

- **The middle of the parcels, that polar coordinates are measured from when `locality.center` isn't set, is the area-weighted mean of the distinct parcels' centroids**, instead of the centroid of all of them dissolved into one. Where parcels don't overlap it's the same point (the centroid of pieces that don't overlap is their area-weighted mean), and exact duplicates such as stacked condo units count once in both, so for most localities nothing moves. Where shapes only partly overlap, the middle, and so `polar_radius` and `polar_angle`, can move slightly. It takes milliseconds instead of the dissolve's seconds (about 5 s at 50,000 parcels). To measure from a point of your own, set `locality.center`. See [Basic geometric enrichment](docs/docs/advanced_settings.md#41-basic-geometric-enrichment--dataprocessenrichbasic).
- **Census `total_population` is a land field, as the other census figures are.** It was classified with the building's fields (`field_classification.impr`), so `process_data` set it to 0 on every vacant parcel, as it does a building's size or quality: a vacant lot read as a block group where nobody lives. It's a fact about the block group the parcel is in, so it's now in `field_classification.land` beside `median_income` and the rents, and a vacant parcel keeps its block group's population. Models that use it on vacant parcels will change.
- **Census: every code the ACS writes for a figure it doesn't give is now missing.** Only -666666666 was caught; the others (-999999999, -888888888, -555555555, -333333333, -222222222) went in as a real, hugely negative income, rent or population. They're now missing, like the first.
- **Elevation is fetched with a margin round the parcels** (8 cells, at least 100 m). Reprojecting the DEM to UTM leaves empty cells along its edges, and a cell's slope needs its neighbours, so parcels on the outer edge of the locality got no slope (and, right on the edge, no elevation). They now get both. The DEM's cache key includes the bbox, so it's fetched once again.

- **The XGBoost and CatBoost models are optional extras too.** `xgboost` and `catboost` (about 560 MB with what they bring, plotly and graphviz among them) are no longer installed with OpenAVMKit, and nothing loads them until a model uses them. **What to do:** for the `xgboost` model, `pip install "openavmkit[xgboost]"`; for `catboost`, `pip install "openavmkit[catboost]"`. Without them, a run whose settings name one stops before it trains anything, with one ImportError naming every missing engine and the command that installs them all (e.g. `pip install "openavmkit[catboost,xgboost]"`), instead of after the models before it have trained; inference experiments (`infer.model.experiment`) try the other models, leaving out `xgboost` and `ensemble` and saying so. `[dev]` and the Docker image include both. See [Getting Started](docs/docs/getting_started.md#what-each-install-gives-you).
- **Cloud storage and the NGBoost model are optional extras.** `azure-storage-blob`, `azure-core`, `huggingface-hub`, `paramiko` and `ngboost` are no longer installed with OpenAVMKit, and nothing loads them until it's used: importing the pipeline no longer loads every cloud SDK. **What to do:** for `cloud_sync` (Azure, Hugging Face or SFTP), `pip install "openavmkit[cloud]"`; for the `ngboost` model, `pip install "openavmkit[ngboost]"`. Without them, `cloud_sync` or an `ngboost` model raises an ImportError naming the extra to install; everything else works as before. `[dev]` includes both. See [Getting Started](docs/docs/getting_started.md#what-each-install-gives-you).
- **CatBoost tuning is much faster, and the shipped CatBoost model now matches what was tuned.** The tuner now optimizes an RMSE loss (still scored on MAPE) over symmetric trees only, with categorical feature combinations off (`max_ctr_complexity=1`). Previously it optimized CatBoost's MAPE loss, which converges so slowly on price targets that trials rarely stopped early and the search drifted into Depthwise/Lossguide depth-10 trees. On the public localities: Guilford single-family went from 3,418s to 462s for the CatBoost group run (out-of-fold RMSE $76.9k → $57.8k); Petersburg single-family CatBoost models ran 2–3× faster. `_SEARCH_SPACE_VERSION` is bumped, so saved CatBoost params and resume journals are invalidated and re-tuned once. CatBoost predictions will change.
- **Sales scrutiny now catches multi-parcel ("bulk") deeds whose other rows were invalid, and stops dropping unrelated sales that share a date and price.** A bulk deed stamps one bundle price onto every parcel it covers, so none of those sales is usable. Which sales `run_heuristics` drops changes in three ways:
  - **New heuristic, `flag_bulk_deed`.** `process_data` now records `sale_parcel_count` (parcels on each deed) *before* invalid sales are filtered out, and any sale whose deed covered more than one parcel is dropped. This catches an "orphan" bulk deed reduced to one surviving row, which the duplicate heuristics can't see. Deeds are identified by `analysis.sales_scrutiny.deed_id` (plus sale date and `jurisdiction`) when it's set, otherwise by `key_sale`. Report: `out/sales_scrutiny/multi_parcel_bulk_deeds.xlsx`. On Philadelphia, sales like these had inflated the vacant-land median price per sqft about 4×.
  - **Repeated date + price is narrowed only when deed IDs are available.** Without `deed_id`, every repeated (date, price) is still flagged, because that's the only trace a bulk deed leaves. With `deed_id`, sales on separate, known deeds that happen to share a date and price (a round price, or a builder selling identical lots on separate deeds) are kept. Rows in the group that share a deed, have a missing deed, or are the same parcel twice are still flagged.
  - **Repeated deed + date no longer treats missing deed IDs as one shared deed.** Previously every sale with a blank deed on the same date was flagged as a duplicate of the others.

  Synthesizes [#349](https://github.com/larsiusprime/openavmkit/pull/349) and [#351](https://github.com/larsiusprime/openavmkit/pull/351). See [Sales scrutiny heuristics](docs/docs/advanced_settings.md#analysissales_scrutinydeed_id-and-analysissales_scrutinyjurisdiction).
- **Ratio-study quantile breakdowns now have exactly the number of bins you ask for.** Bins used to start at 0, so the first slice ran from 0 to the column's minimum and held a single sale: `quantiles: 10` (the default `sale_price` breakdown) produced 11 slices, the first one empty in practice. Bins now start at the minimum, and their edges are actual data values, so boundaries in the labels can move by one sale's worth (e.g. `239,500` → `239,000`). If many sales share the minimum value (e.g. 1-story homes), they still get a bin of their own.
- **VEI figures change.** The VEI ranks sales into percentile groups by a market value proxy; it was half the sale price plus the *whole* median-adjusted value, and is now the average of the two (½ each), as the IAAO's May 2026 exposure draft (Appendix E) and openratiostudy.com define it, and as the PRB's proxy already was. Every VEI moves where the reweighting moves sales between groups: the benchmark's (holdout and study set, trimmed and untrimmed) and the assessment-quality studies'. Usually a small shift at the group edges, but a VEI near its threshold can change its verdict. (The draft's worked example gives the same groups either way.)
- **A blank in a yes/no text column is now missing, not True.** Lower-casing turned a missing value into `"<na>"` or `""`, neither of which counted as missing, so blanks became True whatever `na_handling` said. Now `na_handling` decides: `"true"` makes them True; `"false"`, or unset, makes them False. **This can remove sales:** a sale with a blank `valid_sale` used to count as valid and now doesn't, and a blank `vacant_sale` now reads as improved. To keep the old reading, set `na_handling: "true"` on the field. Columns already stored as booleans (Parquet) are unaffected.
- **A distance feature from your own file that fails now stops the run**, with the reason, instead of printing an error and silently leaving the feature out (OpenStreetMap features still only warn: a download can fail for reasons outside your data). And a distance feature's `enabled` now defaults to `true`, as documented: before, a feature listed without `enabled` was picked but fetched as nothing. **Distances listed without `enabled` are now computed** (for OpenStreetMap ones, downloaded); set `enabled: false` to leave one out.
- **`ipython`, `pytest` and `pipreqs` are no longer OpenAVMKit's runtime requirements.** Only notebooks, the test suite and maintainers use them. OpenAVMKit no longer imports IPython when it loads (`openavmkit.utilities.notebook` shows tables richly inside a notebook and prints them elsewhere), so it runs in scripts and apps without it. **`pytest` and `pipreqs` are no longer installed with OpenAVMKit.** (IPython still is, for now, through `layeredcompmodel`, which lists `ipykernel` as a requirement.) **What to do:** to run the notebooks, `pip install jupyter`, as before; to run the tests from a Git checkout, `pip install -e ".[dev]"` (adds `pytest`, `ruff` and `ipython`). See [Getting Started](docs/docs/getting_started.md#what-each-install-gives-you).

### New features

- **Frontage along any shapes you supply: `data.process.enrich.frontage`.** Give it a shapefile (water bodies, a coastline, a golf course), or let it fetch the shapes from OpenStreetMap, and every parcel is tagged with how many feet of it front on those shapes, using the street-frontage ray casting pointed at the shapes' perimeters: a ray credits the first parcel it meets, so the lot behind a waterfront lot gets nothing. Optional `type_field` and `name_field` break frontage out per type (`waterfront_canal_ft`, `waterfront_lake_ft`, …) and name the feature each parcel fronts on. **Built in: `"waterfront": {"osm": true}`** takes the water from OpenStreetMap and types every stretch of shore as ocean, bay, canal, river, lake or ditch (`osm_waterfront_canal_ft`, `osm_waterfront_type`, `osm_is_waterfront`, …). Inland water is typed by its tags; tidal water, which OpenStreetMap maps only as one undifferentiated coastline, is typed by how open the water in front of each stretch is. Off by default; the new columns are classified as land fields automatically. On Lee County, FL (560,000 parcels) it takes about seven minutes, finds 89% of the lots the assessor records water frontage for, and matches the recorded length at the median. See [Frontage along shapes](docs/docs/advanced_settings.md#413-frontage-along-shapes--dataprocessenrichfrontage).
- **The OpenStreetMap waterfront now includes ditches and creeks mapped only as a centerline**, as a sixth type, `ditch` (`osm_waterfront_ditch_ft`). `waterway=*` lines are used wherever no water polygon or coastline already covers them, with rays cast to both sides. On Lee County, FL, 93% of the lots the assessor records on a drainage ditch are now found, up from 8%. Shapes of your own can mix one- and two-sided lines with `line_sides_field`.
- **Condominium units get frontage.** Units stacked on one footprint are all credited, a parcel no longer blocks the parcels inside it, and a unit with no frontage of its own shares that of the common land it stands on (`share_common_land`, on by default; marked `common_land` in `<id>_review`). The built-in waterfront shares every type but `lake` (`share_types`); for shapes of your own, `share_field` says which are shared. Each unit shows the whole frontage of its site, not a share. On Lee County, FL, 77% of the condominium units the assessor gives a water amenity are now found, up from 13%.
- **Frontage reaches lots behind a shore strip: `through_depth`.** A ray that enters a parcel no more than 15 m deep (a lake bank, seawall or beach held in common) now also credits the parcel behind it, so the lots that look onto the water are not left without frontage because a strip lies in between; such parcels are marked `behind_parcel` in `<id>_review`. Parcels lying mostly inside the shapes are now credited with the shore within them, rather than ignored. On Lee County, FL, this raised the share of the assessor's lake-front lots found from 59% to 78%. Set `through_depth` to 0 for the stricter first-parcel-only rule.
- **Doubtful waterfront types are flagged for review: `<id>_review`.** Each frontage entry with a `type_field` now also writes why a parcel's type deserves a second look, or `NONE`: `mixed_types` for a parcel fronting on more than one type, or, for the OpenStreetMap waterfront, which close call its type rests on (`untagged_shape`, `tag_vs_shape`, `canal_width`, `openness`, `bay_polygon`). Your own shapes can carry reasons too, through `review_field`. On Lee County, FL, the flagged parcels agreed with the assessor's water type 70% of the time, against 88% for the rest.
- **Untagged OpenStreetMap water is typed canal or lake by two measures of thinness**, which must agree: perimeter against area (`canal_min_aspect`), and area against the widest point (`canal_min_slenderness`, new). Neither is fooled by canal systems that branch, and the second stops lakes with ragged shores passing for canals.
- **OpenStreetMap downloads are retried when the server is busy.** A "502 Bad Gateway" or "504 Gateway Timeout" from an overloaded Overpass server, an error page in place of data, or a dropped connection is retried up to five times, waiting 15, 30, 60 and 120 seconds, for the distance, street and frontage enrichments alike. An answer that there is nothing to download is not retried.
- **`openavmkit.outliers`: the outlier analysis as functions that return data.** `identify_outliers` prints its findings; these return them, for a notebook or an app. `fit_comp_models` fits a model group's layered-comps trees (price, price per building area, per land area; `identify_outliers` now uses it); `find_comps` traces one sale down its tree to its comparable sales, leaving the sale itself out and stopping at the deepest split with `min_comps` other sales, and returns them with the conditions they share and what they say it's worth; `summarize_conditions` merges a path per field. `compare_fields` says how a sale is unlike the others, field by field. `error_patterns` says what a model's misses have in common: per field, the share of the error that lines up with it (one-way ANOVA R² over its buckets), kept only when it beats shuffled errors, with fields covering the same sales said so; `error_clustering` says whether the errors cluster on the map (Moran's I). `CompModels.to_dict` / `from_dict` save the trees. See the [tutorial](docs/docs/tutorial.md).

- **Skip one model while it runs.** Each model's training is a part a caller can skip (`progress.in_part`, `"model:<group>:<model>"`): name it in the file `OPENAVMKIT_SKIP_FILE` points to (or in `progress.reporting(skip=...)`), and its tuning stops at the next trial, in fold worker processes too. The model is left out with a warning, the run goes on with the rest, and the ensemble is made of the models that produced results (it now leaves out any that didn't, skipped or failed, instead of failing on them).

- **The trial log.** Set `OPENAVMKIT_TRIAL_LOG` to a file path and every finished tuning trial (XGBoost, LightGBM, CatBoost, NGBoost) is appended to it as one JSON line: the model, the trial's own seconds, its state, score and params, and what the search ran on (rows, features, categorical features, CV folds; CatBoost's threads). Folds tuned in parallel worker processes inherit the variable, so their trials are logged too. Unset, nothing is written. For seeing where tuning time goes.

- **A CSV's text encoding, worked out for you.** A `data.load` entry can say `"encoding": "auto"` (work it out from the file: UTF-8, UTF-16 or cp1252) or name one (`"cp1252"`); without it, a CSV is read as UTF-8, as before. Excel's plain "CSV (Comma delimited)" is cp1252, and with any accented letter in it the load used to stop with a `UnicodeDecodeError`. See [A CSV's text encoding](docs/docs/advanced_settings.md#27-a-csvs-text-encoding--encoding).

- **Census: a block group's withheld figure from its tract, and a parcel between block groups matched to the nearest.** `data.process.enrich.census.tract_fallback: true` fills a block group's missing figure (the ACS withholds median rent where there are too few renters, often) with its census tract's, at the cost of one more Census API call. `nearest_m` (meters) gives a parcel whose centroid is in no block group the nearest one within that distance. Both off by default. See the settings template's `__census`.

- **Explicit `bins` for ratio-study breakdowns.** `{"by": "pct_vacant", "bins": [0, 0.1, 0.25, 0.5, 1.0], "bin_labels": ["0-10%", "10-25%", "25-50%", "50-100%"]}` slices on value edges you choose, for columns where equal-count quantiles or integer `slice_size` labels don't work (e.g. 0–1 shares). Bad edges or labels raise a clear error; sales outside the edges are left out with a warning. See [Ratio study breakdowns](docs/docs/advanced_settings.md#analysisratio_studybreakdowns). From [#366](https://github.com/larsiusprime/openavmkit/pull/366).
- **Running a stage without Jupyter:** `openavmkit.headless.run_stage(project_dir, stage, on_progress, cancel)` runs the assemble, clean and model sequences from a script or an app, restoring the working directory afterwards. **Progress events** (`openavmkit.progress`: `reporting()`, `report()`, cooperative cancellation) say which step, model group and model it's on, including inside enrichments (each OpenStreetMap feature, Overture batch, elevation stage and census download), and an optional part can be skipped without stopping the run. Nobody listening: nothing changes, as in a notebook.
- **GeoPackage, shapefile and GeoJSON files load** in `data.load`, as the tutorial already said (through GDAL/pyogrio, with the same column selection as CSV and Parquet; a GeoPackage entry can name its `layer`; extensions in any case, `PARCELS.SHP`). A shapefile's sidecar files must sit next to it. A distance feature from your own file no longer needs a `name` column.
- **The data dictionary says where each field comes from:** every entry has a `"source"`: `"input"` (only ever from your data), `"derived"` (always computed by OpenAVMKit: a loaded column of that name is overwritten), `"either"` (computed when missing, kept when given) or `"reserved"` (a name OpenAVMKit means to compute but nothing writes yet). `key_sale`, the sale ID the sales merge joins on, has an entry.
- **Calcs: `upper`**, for IDs written in lower case in one file and upper in another (`["upper", "PARCEL_ID"]`).
- **`drop_fields` patterns:** a name with `*` matches every column it fits, for columns named as they're made.
- **Condo land shares:** `land_share.method: "equal"` (the building's land in equal shares, for rolls with no land or finished area on unit rows), `"floor_area"` when the units' finished area comes from another file joined by the merge, and `"none"` for units whose land is the shared parcel's (mobile-home parks, leased land). After the merge, every unit's `land_area_sqft` is its share.
- **Only the spatial lags you list:** `data.process.enrich.spatial_lag.only: true` computes exactly the sale-price lags named in `sales` (`"price"`, `"price_impr"`, `"price_land"`, `"price_vacant"`) and the characteristic lags in `fields`, none of the built-in ones besides; the derived floor area ratio and bedroom density only when listed. The `spatial_lag` and `spatial_lag_area` models say which `sales` entry to add when theirs is left out. Unset: every lag, as before. See [Advanced settings § 4.8](docs/docs/advanced_settings.md#48-spatial-lag--dataprocessenrichspatial_lag).
- **Sales scrutiny for review.** `analysis.sales_scrutiny.drop.clusters` / `.drop.heuristics` set whether flagged sales are dropped; `keep_file` lists sales that are flagged but never dropped; with `write_flags: true`, every flagged sale, with its check, numbers and whether it was kept or dropped, is written to `out/sales_scrutiny/flags.parquet` (off by default: nothing is written); `passes: 2` finds outliers another outlier hid. Each heuristic can be turned off on its own (`heuristics.<name>: false`). See [Advanced settings § 7](docs/docs/advanced_settings.md#analysissales_scrutiny--drops-keeps-passes-and-the-flags-file).
- **Filled values can be recorded:** with `data.process.write_filled: true`, `fill_unknown_values_sup` writes `out/filled.parquet`, which parcels had each field filled rather than found in the data. Off by default: nothing is written.
- **Time adjustment files as a price index** (`period`, `index`, by day, month, quarter or year; interpolated to days), checked with `read_schedule`, which says every problem; and **borrowing another model group's time adjustment** (`data.process.time_adjustment.borrow`). Before, a file had to be a day-by-day schedule, and anything coarser matched no sale dates and left prices unadjusted. See [Advanced settings § 3](docs/docs/advanced_settings.md#3-time-adjustment).
- **Sales scrutiny as a diagnosis.** `analysis.sales_scrutiny.patterns: "strict"` rates each flagged sale's price, price per area and size against its cluster (low, in range, high, by the thresholds sales are flagged at) and gives it exactly one of the five patterns, or `other` (flagged only, never dropped); the ratings and the cluster's median price and size are in the flags file. New opt-in checks: `nominal_price`, `built_after_sale`, `vacant_priced_improved`, `same_surname` (with `surnames()` and the `deed_grantor_surname` / `deed_grantee_surname` fields). See [Advanced settings § 7](docs/docs/advanced_settings.md#analysissales_scrutiny--drops-keeps-passes-and-the-flags-file).
- **Value-field studies for checking a roll** (`run_value_field_studies`): `trim_outliers` (the study again without IQR outliers, beside the study of every sale; the trimmed sales listed and a per-sale table written), `median_ci="iaao"`, `sale_field`, `standards` / `classes` judging each model group (`IAAO_STANDARDS`), VEI percentile groups and its reading as the May 2026 exposure draft's Appendix E, the Modified Kakwani Index (`calc_mki`), and neighborhood price-level statistics (`region`). Judged as the May 2026 exposure draft judges: COD ranges by property category, the level by its confidence interval, the PRB's good and unacceptable ranges, the PRD reported only. Trimming locates quartiles as the Standard's Appendix C. All opt-in.
- **A first pass for the correlation test:** `feature_selection.thresholds.correlation_strength` (`calc_correlations(..., min_strength=)`) drops a variable whose correlation with price is weaker than it right away, before the combined scores, so it doesn't lower the others' clarity. `calc_correlations` also returns the correlation matrix and the variables the first pass dropped. Unset: as before.
- **Variable tests one by one:** `get_variable_recommendations(..., return_tests=True)` also returns each test's results for every variable (representation, correlation, elastic net, R², p-value, t-value, VIF; before and after their drops), with the thresholds, weights and one-hot columns, so a front end can show the tests one at a time. `calc_representation` keeps its shares as numbers (`raw`) beside the formatted table. Opt-in.
- **Model results returned:** `finalize_models` returns each model group's results (benchmarks included), which it already held to write them. `try_models(..., return_results=True)` (and `run_models(..., return_results=True)`) returns them from a try too; they're then held in memory until every group has run. Unset, a try keeps nothing and returns None, as before, so each group's results are let go as the next starts.
- **The study set on the holdout's predictions:** `analysis.ratio_study.study_set_predictions: "holdout"` judges each model on the study set by its holdout predictions (each sale valued by a model that never saw it) rather than by its predictions on every sale, most of which it trained on; so the models and the assessor are compared there like for like. Default `"all"`, as before. See [Advanced settings](docs/docs/advanced_settings.md#analysisratio_studystudy_set_predictions).
- **The academic figures as numbers:** `academic_metrics(all_results, max_trim)` returns the benchmark's academic table (count, MAPE, MSE, RMSE, median and mean ratio, VEI and its significance, slope), untrimmed and trimmed, as data frames; before, they existed only as the printout's text.
- **Every trimmed figure in the benchmark:** the benchmark's frames (`df_stats_test`, `df_stats_test_post_val`, `df_stats_full`) also carry `median_ratio_trim`, `vei_trim` and `vei_sig_trim`, on the same trimmed sales as `cod_trim`, so a caller can show a complete trimmed table. Its printed tables leave them out, as before.
- **Condo units take their parcel's fields:** `data.process.condos.inherit` lists fields (zoning, a school district…) each unit takes from the parcel it's on, after the merge, where its own is blank (`apply_inherited_fields`). Before, a unit had only its shape from its parcel. Unset: as before. See [Advanced settings § 4.12](docs/docs/advanced_settings.md#412-condo-resolution--dataprocesscondos).
- **Outside values judged like the assessor:** `analysis.ratio_study.outside_models` lists models whose values were made outside openavmkit (a vendor's AVM as a `pass_through` model, say); they're left off the random holdout with the assessor, since they may have seen those sales. Unset: as before. See [Advanced settings](docs/docs/advanced_settings.md#analysisratio_studyoutside_models).
- **What the time adjustment index is of, per group:** `data.process.time_adjustment.per.<group>` (`"impr"` or `"land"`) sets whether a group's index is of price per finished area or per land area (`calculate_time_adjustment(..., per=)`). Unset: worked out from the sales, as before. Condo units, whose land is a small share of their parcel's, could be indexed on land and get a meaningless index.
- **Each standard its own targets:** `run_value_field_studies(standards={..., "by_class": {cls: {...}}})` gives a class its own `level`, `prb`, `prb_unacceptable`, `vei` and `min_sales` in place of the ones for every class (a state's standards, an office's), and a class can have any name `standards["cod"]` has. Unset: as before.
- **The correlation test without overlap:** `feature_selection.correlation_overlap: false` (`calc_correlations(..., overlap=False)`) judges each variable by its correlation with price alone, and drops none for overlapping another, leaving overlap to the VIF test. Default `true`, as before.
- **Progress per model group:** `do_per_model_group` reports which model group it's on (`progress.detail`), so time adjustment, equity clusters and scrutiny say where they are.

### Performance

- **And each cluster reads only the column it's split on.** `make_clusters` copied every column of a cluster's rows to read one; it now takes that column alone, and looks the field up once instead of per cluster. On the 50,000-parcel test county, `make_clusters` went from 3.4 s to 1.6 s more (14.3 s to 12.5 s for the whole sales scrutiny run), with identical outputs. `tests/test_make_clusters_equivalence.py` holds it to the version before, kept verbatim.

- **Sales scrutiny's clustering is several times faster, with the same clusters.** Splitting each cluster on a numeric field (`_crunch`, called once per cluster per field: thousands of times on a county) took nine pandas `quantile` calls and up to three `pd.cut`s, each mostly pandas' own overhead on a small cluster. It now takes one `np.percentile` call and `np.searchsorted`, reproducing pandas' arithmetic and types exactly (columns NumPy can't reproduce pandas on, such as dates and float32, still go through pandas). On a 50,000-parcel test county, `make_clusters` went from 13.9 s to 3.6 s and the whole sales scrutiny run from 25.6 s to 15.6 s, and every output (clusters, flags, the sales set aside, the hand-off to the next stage) was identical. `tests/test_crunch_equivalence.py` holds it to the pandas version on every kind of column.

### Fixed

- **LightGBM tuning no longer crashes when folds run one at a time.** With `modeling.instructions.cv_max_workers: 1` (the low-memory setting), each fold's tuning evaluated its trials on a thread pool in the one process, and two LightGBM trials at once corrupted memory now and then: the run died with a segmentation fault, a floating-point exception or a bus error, inside LightGBM's native Dataset construction or `predict`. On a 5,000-parcel test county it crashed 7 runs in 11 on two slow cores and 1 in 3 on four. LightGBM's tuner now evaluates one trial at a time (`_run_batched(..., max_workers=1)`); the trials are asked and told in the same batches, so the tuned parameters are the same, and it took the same time (none in 11 runs crashed). Other tuners keep their thread pool.

- **Ratio-study breakdowns no longer crash the whole ratio study** on a column with any NaN values (common for enrichment fields with partial coverage) or with negative values ("bins must increase monotonically"). NaN rows are left out of that breakdown; negative values are binned normally. A column with no numeric values at all is skipped with a warning. From [#366](https://github.com/larsiusprime/openavmkit/pull/366).

- The final CatBoost fit dropped the tuner's fixed settings (Optuna's `best_params` only holds searched keys), so the shipped model trained with CatBoost's defaults — RMSE loss and MVS bootstrap, which silently discarded the tuned `bagging_temperature`. The fixed settings are now merged into the final fit.
- CatBoost tuning could crash with `FileExistsError: 'catboost_info'` when parallel CV folds started together in a fresh locality directory. Tuning now uses a private temporary `train_dir`, and no longer leaves `catboost_info/` in the locality folder.
- The `do_shaps` summary for CatBoost used shap's generic `TreeExplainer` instead of CatBoost's native SHAP, which took ~25 minutes on Guilford single-family. It now uses the same native (Approximate) path as the contribution files.
- The Overture building fetch used ~4.4 GB of memory even for a 1 km bounding box, enough to get killed on small workers. PyArrow doesn't use Parquet statistics on nested fields like `bbox.xmin` to skip data, so it was decoding row groups from the whole planet. The fetch now reads each file's footer first and scans only the row groups whose bbox statistics overlap the request. On a 1 km box in Greensboro, NC: 4.4 GB → 0.56 GB and 32s → 7s; on a 10 km box (46k buildings): 4.6 GB → 0.67 GB and 47s → 7s. Results are identical. Diagnosis credit to [#368](https://github.com/larsiusprime/openavmkit/pull/368).
- **Silent parcel loss from the default de-duplication key.** A geometry file with no `dupes` setting was de-duplicated on "the first non-geometry column", whose position varied between runs; on a parcel layer it could pick an attribute such as building type and drop almost every parcel. It now uses the file's key (`key`, `key2`, `key3`), and warns only when there's none. Columns load in the file's own order, so any fallback is the same every run.
- **CSV columns cast to `bool` load:** they're read as text and converted after loading (y/n, yes/no, true/false, 1/0), instead of failing in the CSV reader.
- **Polar coordinates with `locality.center` on a projected file** (State Plane, UTM): the centre, given in degrees, was placed in the file's own coordinates, far away, so every `polar_radius` and `polar_angle` was wrong. It's placed in degrees now. Re-run if you use a centre with a projected parcel file.
- **Point and line layers** (schools, roads) loaded empty: every geometry file was cleaned to polygons. Layers of only points or lines keep them now, so distances to them are no longer silently missing.
- **A field two files carry:** the first file's blanks are filled from the second when exactly one later file clashes, as they already were with two or more; before, the second file's values were dropped. The leftover `<field>_<file id>` column no longer appears.
- **Elevation and slope for every parcel:** parcels sharing a shape (condo units) and small parcels could get none (each grid cell keeps one parcel's label). Each distinct shape is now measured once and given to every parcel with it; a shape with no cells takes the cell under its centre.
- **Permits on sales, sale by sale:** every sale of a parcel got the result of one of them (a 2016 sale marked a teardown because of a 2020 demolition). And `calc_effective_age` no longer stops when the sales record has no year built (the sales take the universe's).
- The settings template listed `reno_date` among improvement categories, which filled its blanks with "UNKNOWN"; it's with the dates now.
- `read_schedule` quotes a schedule file's problems as the file has them (`n/a`, a blank).
- Layered comps (`lcomp`) is treated as an ML model, like the gradient-boosted trees, when variables are reduced: a run with lcomp no longer starts the variable recommendations because of it, and lcomp with the default variables gets the full list, not the reduced one.
- `get_variable_recommendations(..., tests_to_run=...)` without `"corr"` (VIF alone, say) failed while writing its report's correlation table; that table now reads N/A.
- Running the `assessor` model beside tree models only (say `run: ["lightgbm", "assessor"]`) ran the variable recommendations, as if a linear model needed them, and could fail there. The assessor takes no variables: like `pass_through`, it no longer asks for them.
- `BenchmarkResults.print()` formatted its own tables in place: after the benchmark was printed (`try_models` prints it even with `verbose=False`), `df_stats_test`, `df_stats_full` and `df_time` held display text such as "5,408", "-130" and "N/A" instead of numbers, and a second `print()` failed. It formats a copy now.
- `get_variable_recommendations(..., tests_to_run=...)` without `"r2"` failed while combining the scores (it merged a blank R² table and scored `adj_r2` regardless). The R² points are left out when R² wasn't run.
- `calc_elastic_net_regularization` failed on a column with no values at all (its median is blank, so the fill left it blank): `get_variable_recommendations` then failed for the whole model group. Such a column is left out of the elastic net now, with a warning.
- Dates the settings template lists as categories (`demo_date`, `reno_date`, `sale_date`) were turned into text and their blanks filled with "UNKNOWN", leaving columns of dates and strings that Parquet couldn't write: the clean stage's output then failed (with only a warning). Dates stay dates, a missing one stays missing.
- A sales scrutiny model group with no flagged sales lost its sales from the scrutiny output and report counts.
- The settings template's `analysis.sales_scrutiny.fields_categorical_improved` was never read; it's `fields_categorical`.
- The cluster scrutiny output now includes each cluster's `median`.
- Sales scrutiny's sold-as-vacant check no longer fails when there's no `bldg_year_built`: it's skipped, with a warning.

## [0.7.0] - 2026-09-22

### ⚠️ Breaking / behavior changes

- **Models are now evaluated with nested cross-validation by default.** `modeling.instructions.cv_folds` defaults to **5**, replacing the single 20% holdout. **Your reported COD / PRD / PRB will change**, because they are now computed over a different (and much larger) sample: each fold trains on the other folds and predicts its own held-out slice, so the stitched out-of-fold predictions cover **every** sale instead of a noisy ~20% slice. Each fold re-tunes hyperparameters from scratch on its own training data, so the holdout is leakage-free with respect to both training and hyperparameter selection. Folds are grouped by parcel (`key`), not by sale, so a repeat-sale parcel can never appear in both a fold's training set and its holdout. Values that ship come from a separate model refit on all trainable sales. Set `cv_folds: 1` to restore the old single-split behavior. See [Cross-validation](docs/docs/advanced_settings.md#cross-validation-nested-holdout).
  - Holdout scores are an **interpolation** estimate, not a forecast. Post-valuation-date sales never train under any scenario and are still broken out separately as the forecast number.
- **Ratio studies are now apples-to-apples against the assessor.** The formal ratio study scores against raw `sale_price` within the lookback window (IAAO §4.4) rather than time-adjusted prices, and applies a sales-chasing check. Reported ratio-study figures will differ from 0.6.0 for the same data.
- Renamed module `openavmkit.benchmark` → `openavmkit.model_runner` (it orchestrates the whole model run, not just the benchmark comparison). A deprecating compatibility shim remains at `openavmkit.benchmark` — it re-exports everything and emits a `DeprecationWarning`. **The shim is scheduled for removal in 0.8.0**, giving this release as the deprecation window. The `BenchmarkResults` class keeps its name.
- `layeredcompmodel` is now pinned to `==0.3.0` (was `==0.2.1`), required for the lcomp model cache below.

### New features

- **Cross-validation controls** under `modeling.instructions`: `cv_folds` (fold count), `cv_inner` (inner hyperparameter-tuning validation; `"auto"` picks a single grouped split for large training sets, else 3 grouped folds), `cv_production_params` (`aggregate` (default) / `refit` / `best_fold` — how the shipped model gets its hyperparameters), and `cv_max_workers` (fold-level parallelism, defaulting to `min(cv_folds, cores − 2)`). Parallel workers pin single-threaded math and a fixed `PYTHONHASHSEED`, so parallel runs are bit-reproducible run to run.
- Ensembles are CV-aware for all types (`median`, `mean`, `local`): they combine the base models' full-coverage out-of-fold predictions, so the ensemble's holdout covers the same sales its base models do.
- **SHAP over subsets, with additivity cross-checks**, plus out-of-fold contributions and per-fold parameter artifacts.
- **`drop_fields`** — discard scratch columns created by `calc` expressions, both at load time (alongside `filename` / `load` / `calc`) and at enrich time (`data.process.enrich.drop_fields.universe` / `.sales`). Participates in the same ordered operation queue as `calc` and `tweak`. See [Advanced settings § 2.6](docs/docs/advanced_settings.md#26-discarding-scratch-columns--drop_fields).
- **Resumable, deterministic hyperparameter tuning.** Tuning studies are journal-backed, so an interrupted run resumes from the trials already on disk, and a seeded run reproduces exactly.
- **lcomp model cache.** `run_layeredcomp` serializes the whole fitted ensemble to portable JSON and, on a later run with `use_saved_params=True`, deserializes and predicts instead of refitting — skipping both the tree build and the per-tree `weight_falloff` search. Guarded by a data + hyperparameter fingerprint *and* the writing library's version; any mismatch falls back to a full fit.
- Log-target MRA (`log=True`), handled end to end under CV including the out-of-fold back-transform.
- openratiostudy.com-formatted exports, including location fields.

### Fixed

- Independent variables are now validated against **both** the sales and universe frames before modeling, naming the offending fields instead of failing far downstream inside LightGBM with no column named. Two cases are distinguished:
  - **Fatal** — a variable present in sales but missing from the universe. The model would train on a feature it cannot predict with. Fields that `DataSplit` synthesizes onto the universe (`sale_date` and its derivatives, `sale_age_days`, the validity/price flags — the universe is scored as "every parcel sold on the valuation date") are correctly treated as available and are not flagged.
  - **Warning** — a variable absent from *both* frames. `DataSplit` drops these symmetrically, so the model stays coherent and simply loses a feature; the run continues. This keeps an unavailable optional enrichment from killing the pipeline (census-derived variables do not exist without a `CENSUS_API_KEY`), while making the previously silent omission visible. Both paths suggest near-miss column names for typos.
- Spatial lag now respects CV fold boundaries instead of leaking across them.
- Crash guards on the Vertical Equity Index and MRA models.
- Substantially faster data enrichment, and a more efficient COD calculation.
- Renamed the misleadingly-named inner tuning-CV helpers `_xgb_rolling_origin_cv` / `_lightgbm_rolling_origin_cv` / `_catboost_rolling_origin_cv` → `_xgb_kfold_cv` / `_lightgbm_kfold_cv` / `_catboost_kfold_cv`. They use `KFold(shuffle=True)` (random k-fold for hyperparameter selection), **not** temporal/rolling-origin CV. No behavior change. (`_catboost_kfold_cv` is unused — the live CatBoost tuner uses CatBoost's built-in `cv()`.)

### Documentation

- New website and documentation site at [openavmkit.com](https://www.openavmkit.com/), with an API reference, `llms.txt`, and a test that catches broken in-document anchors under both GitHub's and MkDocs' differing slug rules.
- Documented in [AGENTS.md](AGENTS.md) §4 that the benchmark model-comparison metric remains mildly optimistic because time adjustment and variable auto-reduction are fit on all sales (correct for production valuation; a small evaluation-only bias). The formal ratio study is unaffected, as it scores against raw price.

### Known issues

- The variable-representation check (`calc_representation`) prints *"You should NOT model with these"* for variables with zero representation in either frame, but does **not** remove them from the model. It is a diagnostic: it is not one of the `tests_to_run` feature-selection tests, contributes nothing to the variable score, and is absent from the variable report. Whether it should become a real selection test is unresolved; for now, treat its output as advice and drop such variables yourself via `ind_vars`.

## [0.6.0] - 2026-06-05

### New test jurisdictions
- Added `us-co-eagle` (Eagle County / Vail, CO) as a new end-to-end example jurisdiction, built specifically as an elevation/DEM showcase (ski-resort terrain where elevation strongly drives price). Pulls parcel geometry from the county ArcGIS endpoint, ingests xlsx account + sales extracts, and runs all "free" enrichments (DEM headline, census, OSM distances, spatial lag, Overture footprints)
- Added `us-va-petersburgcity` (Petersburg, VA) as a new end-to-end example jurisdiction; it now drives the CI smoke/docker container

### Major features
- Add condo modeling pathway — an opt-in, settings-driven affordance (`data.process.condos` + new `openavmkit/condos.py`) for jurisdictions where condo units are their own accounts but have no parcel geometry. Links each unit to its building polygon (`id_prefix` / `parent_id` / `spatial`), borrows that geometry so units flow through every spatial enrichment, groups units (`condo_group`), and allocates a per-unit land share (legible `field` or `floor_area` pro-rate). New template/data-dictionary fields: `condo_group`, `land_area_alloc_sqft`, `geometry_borrowed`
- Add layered comparables (`lcomp`) model — a bagged comparable-sales model engine
- Add support for different independent variables per model group
- Add support for loading your own time adjustments per model group, plus a start-indexed time-adjustment export and additional file reporting
- Add categorical collapse (`collapse_sparse_categories`) and USGS 3DEP DEM elevation enrichment
- Add Vertical Equity Index (VEI) statistics
- Add ensemble contributions/parameters output and a SHAP contributions map to the finalize-models flow
- Add standard errors to MRA parameter output
- Add OSM coastline support for distance/proximity enrichment
- Add local ensembling as a model option
- Add CSV export option for end-of-notebook "look" files
- Add debug information for piecewise data fills

### Major bug fixes
- Fix bug where all boolean fields were filled with True during fill-missing
- Fix invalid cache from duplicate columns in enrichment
- Fix Overture cache bug that cached/returned a stale full input frame (now caches computed stats only, bbox-keyed, and merges)
- Remove caching from basic geo enrichment where it caused errors
- Fix one-hot / duplicate column-name collisions; collapsed-category output fields are now correctly classified as categorical
- Fix a batch of crash conditions that stopped notebook 3, including crash in identify_outliers, variable-selection crashes on degenerate model groups, GWR/SHAP crashes, and beeswarm/prettify on empty data
- Impute NaN before variable-selection steps in stats
- Guard against n_splits > n_samples in rolling-origin CV
- Guard against all-NA scores in calc_correlations
- Skip non-numeric columns in calc_r2
- Fix ArrowNotImplementedError in SalesScrutinyStudy with pyarrow >= 22
- Cap LightGBM num_leaves/min_data_in_leaf search space for thin datasets
- Fix vertical equity to gracefully handle a missing location field
- Fix assessment quality calculation
- Fix memory use in CHD calculation; guard land_area log fields against infinities
- Numerous column-existence and explicit-truthiness fixes

### Breaking / behavioral changes
- Remove worthless "triangular" parcel detection entirely
- Remove old land/deploy notebooks (crufty, unused) — but the land notebook will be back soon, new and improved!
- Add new opt-in settings blocks: `data.process.condos`, `collapse_sparse_categories`, per-model-group variables, and per-model-group time adjustments (existing settings files are unaffected unless they opt in)
- Change Overture cache format (stats-only / bbox-keyed) — old Overture caches will be recomputed
- Make `readme` packaging dynamic: `setup.py` rewrites the README's repo-relative links to absolute GitHub URLs so they render correctly on PyPI (the in-repo README stays relative for GitHub and the docs site)

### Dependencies & infrastructure
- Numerous dependency bumps: numpy 2.3.5, xgboost 3.2.0, scikit-learn 1.8.0, polars 1.38.1, rich 15.0.0, huggingface-hub 1.17.0, scipy <1.17, statsmodels 0.14.6, matplotlib 3.10.9, and others
- CI: GitHub Actions version bumps, CLA workflow updates, and docker CI fixes

## [0.5.1] - 2025-12-04
- Fix bug in examine_df/examine_df_in_ridiculous_detail

## [0.5.0] - 2025-12-04
- Move to Python 3.11+
- Add metric unit support
- Add multi-mra model
- Add writing out model parameters (coefficients/SHAPs)
- Add support for named models
- Add custom pass-through models
- Add docker container deployment to CI
- Add more/better warnings/errors/feedback
- Optimize memory use in model runs
- Optimize GWR training
- Optimize catboost training
- Optimize performance by removing redundant copy() calls
- Remove stacked ensemble code
- Fix notebook bug with to_parquet (use write_parquet instead)
- Fix formatting in examine_df
- Fix bug with fill missing
- Fix triangular parcel detection
- Fix bug with hedonic ensembles
- Fix various export bugs
- Fix casting regression bug in MRA
- Update dependency versions
- Cleanup caching logic

## [0.4.5] - 2025-11-07
- Fix aggregation logic
- Fix duplicate handling
- Fix depencency issue

## [0.4.4] - 2025-11-06
- Fix broken geometry in _write_model_results
- Fix enrichment regression
- Version bumps for dependencies
- Updated documentation to explain pipeline module
- Updates to default dockerfile
- Modify pipeline to handle dataframe loading better in 01-assemble
- Cleanup + type annotations for utilities
- Fixed missing imports

## [0.4.3] - 2025-10-29
- Allow anoynmous read-only access to public Azure repositories
- Add "cloud.json" workflow
- Remove "bootstrap_cloud" notebook variable
- Move public data test repository to Azure
- Update documentation to reflect the change

## [0.4.2] - 2025-10-28
- Add "make_simple_scrutiny_sheet" function
- Rename "validate_arms_length_sales" to "filter_invalid_sales" and update its functionality
- Add "limit_sales_to_keys" function in SalesUniversePair
- First steps of calculating building height via overture enrichment
- Auto-calculate "assr_date_age_days" if "assr_date" is present
- Add "lake" and "airport" as open street map shortcut words
- Speed up clustering/caching
- Fixed spatial lag enrichment to not explode when inputs are length 0
- Fixed bootstrap ratio studies to not explode when inputs are length 0
- Fix street enrichment data reading
- Better error handling for missing census key

## [0.4.1] - 2025-10-09
- Fixed geometry CRS errors
- Removed obsolete "local_somers" predictive model
- Removed some unnecessary warnings
- Fixed a bug with "append" logic in dataframes not working correctly
- Added basic dockerfile

## [0.4.0] - 2025-10-06
- Moved .env file loading out of cloud_sync() and into init_notebook()
- Removed need to manually specify location of .env file -- system finds it automatically
- Routine dependabot updates to libraries and automated actions
