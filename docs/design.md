# Design

ftw-baselines trains and evaluates the FTW models. ftw-cli is for using them: querying the precomputed global field boundaries, running released models on new imagery, and comparing results with other field boundary datasets. It serves people at a terminal and agents calling it from scripts, and it doesn't depend on torch or ftw-baselines.

## Principles

- The library is the product. `ftw_cli` exports a flat, typed API, listed in its `__all__`: functions, frozen result types with `to_dict()`, enums, and one `FtwError` hierarchy. Functions write files to paths the caller chooses and report progress through an `on_progress` callback. The `ftw` command is a thin layer over them that reads arguments, calls the library, and prints the result.
- ftw-cli writes standard files and leaves interactive viewing to tools built for it, such as QGIS and lonboard. Rasters are Cloud Optimized GeoTIFFs (DEFLATE with a predictor, 512 px tiles, averaged overviews). Vector Parquet is fiboa 0.3 GeoParquet: GeoParquet 1.1 with a bbox covering column, Vecorel collection metadata, fiboa's column nullability, and rows sorted along a Hilbert curve. `fiboa.py` streams DuckDB's Arrow batches through pyarrow, because DuckDB's own Parquet writer infers nullability that fiboa fixes. COG bands carry their min/max/mean/stddev/valid-percent statistics inside the file, as the [Portolan](https://portolan-sdi.org) formats spec requires. A CI job checks sample outputs with `fiboa validate`, `rio cogeo validate --strict`, and rashid's Portolan data rules. ftw-cli follows the Portolan formats but doesn't depend on portolan-cli, which pins DuckDB below 1.5.5.
- Data is read where it lives. DuckDB reads the 2nd Edition's small file index, then only the row groups that overlap the request. A 10 km box in Iowa reads one 2.3 GB file in about 3 seconds.
- Output is a table in a terminal and JSON when piped or with `--json`. Errors go to stderr with a non-zero exit, and nothing prompts without a terminal.
- Commands are noun-verb like GDAL's (`ftw data query`, `ftw imagery download`), take an area as a place name, `xmin,ymin,xmax,ymax`, or a polygon file, and pick the output format from the file suffix. Place names go through Nominatim with a User-Agent and a local cache, as its usage policy asks. A polygon file is read with DuckDB, reprojected to EPSG:4326 from the CRS it declares, and unioned. `areas.BBox` carries the polygon as WKT, so queries keep the bbox predicate for row-group pruning and then test intersection with the polygon, and `detect` downloads imagery for the bbox and keeps the fields that touch the polygon.
- Progress bars go to stderr, only in a terminal. Library functions take an optional `on_progress` callback that gets `ProgressEvent`s, and draw nothing themselves.

## Install

| Install | Adds | For |
|---|---|---|
| `ftw-cli` | cyclopts, rich, duckdb, pyarrow, pillow | querying, exporting, and drawing field boundaries |
| `ftw-cli[imagery]` | planetary-computer, pystac-client, rasterio | crop-calendar scene selection and Sentinel-2 download |
| `ftw-cli[inference]` | the imagery extra plus ftw-fbp, onnxruntime | running FTW models and polygonizing them |
| `ftw-cli[stats]` | exactextract, rasterio | per-field raster statistics |

## Code

- The `cli/` package is the `ftw` command. Only it imports rich and cyclopts. A command reads its arguments, calls the library, and prints the result. The real work is in the library.
- Code that only makes sense for a person at the command line also lives in `cli/`. `ftw doctor` is one example: it prints a checklist for bug reports, and programs get the same facts from the library's errors. Geocoding is the other. A place name can match the wrong place, and the CLI makes that safe by printing the match for the user to check. A program would get no such check, so Python users pass their own `BBox` instead.
- `areas.py` holds `BBox` and reads polygon files. `vectors.py` reads and writes field files in every format, and holds the `Filters` that every field query uses. `fiboa.py` writes the GeoParquet for it, and `cog.py` writes rasters.
- `ftw2e.py` reads the 2nd Edition. `imagery.py` picks and downloads scenes, `inference.py` runs the PRUE models and splits their probabilities into fields, and `pipeline.py` composes them into `detect`. `match.py` matches field sets and provides `compare`; `zonal.py` adds raster statistics. `extras.py` guards optional extras and raises `InstallError` before work starts; `errors.py`, `progress.py` and `records.py` hold the shared error, progress and result-card contracts.

## Commands

Working now:

- `ftw data info`: per-year totals for the 2nd Edition.
- `ftw data query AREA [--year] [--out] [--limit]`: summary stats per year, with a sparkline of the field count when there are several, or the fields written to `.parquet`, `.geojson`, `.gpkg`, or `.fgb` with a `year` column. `--year` is one year, `2019..2024`, `2018,2021`, or `all`; the years are read in parallel. A multi-year Parquet keeps each year's collection under `schemas`, each row's `collection` column says which applies, and properties that differ by year (`determination:details`) become columns.
- `--stats` on `data query`: field-size percentiles and size classes from one DuckDB query, or the median per year for several years.
- `ftw view AREA --out map.png`: the fields drawn to a PNG, colored by score.
- `ftw imagery search|download AREA --year`: the least cloudy Sentinel-2 scenes near the start and end of the growing season from the crop calendar, stacked into one 8-band GeoTIFF.
- `ftw doctor`: versions, extras, GPU, cache, and whether each remote service answers, run in parallel.
- Field filters: `--min-area`/`--max-area` (m²) on `data query`, `view`, `detect`, and `polygonize`, and `--min-score` on the 2nd Edition commands. One `Filters` dataclass turns them into the SQL `WHERE` predicate every query uses; `detect` and `polygonize` default to a 500 m² minimum.
- `ftw schema [COMMAND]`: each command's parameters as JSON Schema, generated from cyclopts so it can't drift from `--help`; a test fails if any command or parameter lacks a description. `ftw skill [--out DIR]`: the packaged `SKILL.md`, printed or installed as `DIR/ftw/SKILL.md`.
- `ftw compare REFERENCE PREDICTION [--iou] [--out]`: one-to-one matching by IoU, greedy by descending IoU, in the UTM zone of the reference. `match.py` finds overlapping pairs with a DuckDB spatial join and only loops over the pairs above the threshold. A field counts as inside another when half its area is, which defines merges and splits.
- `ftw stats FIELDS --raster R [--raster R] [--bands] --out`: per-field mean, stdev, min, max, and pixel count from any rasters, weighted by pixel coverage with exactextract. Geometries are snapped to a millionth of a pixel in the raster's CRS first: outlines traced from a raster and reprojected have vertices 1e-9 m off pixel edges, and exactextract 0.3 then skips whole interior pixels (3 of 7,576 in one Ames field; 26 of 644 fields were short before snapping, none after).
- Every written field is one Polygon: `vectors.write` keeps the largest polygon of a multi-part geometry and drops rows with none, and the GeoParquet `geometry_types` is `["Polygon"]`.
- `ftw data diff AREA --from --to [--iou] [--out]`: the same matching between two years of the 2nd Edition, labeling every field of both years kept, changed, split, merged, new, or lost, so each year's counts add up to its total.
- `ftw detect AREA --year --out`: imagery, model, and BoundaryVote in one step, writing fields to .parquet (fiboa), .gpkg, .geojson, or .fgb, with `--keep DIR` to keep the rasters and `--crs` (an EPSG code, or `utm`) for the output CRS. Non-4326 GeoParquet carries PROJJSON, which `fiboa.py` gets from DuckDB's bundled PROJ by writing a one-row file, so the base install needs no pyproj. `ftw predict` and `ftw polygonize` run the two halves, and `ftw models list` shows the models. Each detected field gets the 2nd Edition's `score` (mean field probability × 100, rounded) plus `field_prob` and `boundary_prob`, from a bincount over the instance labels on the probability grid; when a label's pixels form several pieces, the field keeps the largest. Splitting with `fbp.FTW_2E` keeps touching fields apart; connected regions of the field class, as in ftw-baselines, merge them wherever the predicted boundary has a gap (240 polygons where the 2nd Edition has 1,028 in a 10 km box in Beauce).
- `ftw detect` runs the PRUE models on two scenes near planting and harvest. It doesn't run ftw-q, the quarterly-mosaic model behind the 2nd Edition: those fields are already published for 2017 to 2025, and `ftw data query` reads them. ftw-q tiled detection lived in `mosaics.py` and `quarterly.py` until it was removed; git history has it.

Planned:

- `ftw catalog list|query`: the harmonized field data on Source Coop, 69 national collections with crop types.
- `ftw join catalog --fields f.parquet --collection nl`: match fields to harmonized parcels by IoU and carry their attributes over.
- `ftw join sql "..."`: DuckDB SQL with the datasets registered as views.
- `ftw view --web`: a local MapLibre page over the 2nd Edition PMTiles and local files.

## Models

The library ships the PRUE CC-BY models only: `prue-ccby-b3` (Fast), `prue-ccby-b5` (Standard, the default), and `prue-ccby-b7` (Accurate). All three are PRUE 3.1 models with 3 classes and two windows. Their input is 8 bands, RGBN from two Sentinel-2 scenes, and `predict` keeps the field and boundary probabilities from `softmax[:, 1:]`. The weights are single-file ONNX models from Hugging Face under `fieldsoftheworld` (`ftw-prue-ccby`). Their URLs are pinned to commit `ffe4452`, and each download is checked against its sha256. `ftw models list` and `ftw_cli.list_models()` show them. The v1 and v2 models, FTP, and DelineateAnything stay in ftw-baselines. The FTW v2 FULL weights are left out because their training data is non-commercial or GPL. On CPU, onnxruntime runs a 256x512 tile in under 0.1 s.

### Parity with ftw-baselines

The ONNX models in `ftw predict` match `ftw-tools inference run` with the same checkpoint: on an Iowa scene, the predicted class differs on 11 of 936k pixels, from ONNX and PyTorch floating point ties. That needed two details from the torch pipeline. Patches follow torchgeo's `GriddedPatchSampler` grid, centered on the image (a grid anchored at the corner changes 5.6% of pixels, since the models depend on patch context), and the 2x upsampling is bilinear with aligned corners, matching kornia's `Resize`. Scene selection picks the same scenes. `infer polygonize` differs from ftw-baselines by design, since it splits fields with BoundaryVote instead of taking connected regions.

## Data

| Source | Location | Notes |
|---|---|---|
| FTW Global Data 2nd Edition | `data.source.coop/ftw/global-data-2e` | GeoParquet by year and UTM zone, EPSG:4326, CC-BY-4.0. `index/vector.parquet` maps files to bounding boxes. PMTiles per year. |
| Harmonized field data | `data.source.coop/ftw/harmonized-field-data` | fiboa GeoParquet per collection and year, native CRS, license per collection. |
| Sentinel-2 L2A | Planetary Computer, EarthSearch | Same sources and crop calendar as ftw-baselines. |

## Viewing

`ftw view` draws the fields to a PNG with Pillow, colored along the FTW green ramp by score and corrected for latitude, as a quick look that people and agents can open anywhere. Anything interactive is for QGIS, lonboard, or similar tools reading the GeoParquet. `ftw view --web` will serve the 2nd Edition PMTiles and local files to a MapLibre page, which over SSH is one port forward.

## Agents

Help text is written for a reader new to FTW. `ftw schema` describes each command's parameters, and a `SKILL.md` ships with worked examples.

## ftw-baselines

ftw-cli will own the `ftw` command. When we switch, ftw-baselines' command becomes `ftw-tools` (its PyPI name) and its `data` and `inference` groups print deprecation warnings (ftw-baselines#303, draft). Until then, installing both in one environment means whichever installs last owns `ftw`.

## Milestones

1. `data` query and export, `view`, CI. (Done.)
2. `imagery`, `models`, `detect`, `predict`, and `polygonize` with BoundaryVote. (Done.)
3. `catalog`, `join catalog`, and `join sql`.
4. `schema` and `SKILL.md`. (Done.) `view --web`.

## Open questions

- DuckDB 2.0 is days old. It changed its Python API, and its late-materialization optimizer crashes on our top-N query over the bbox filter, so `vectors.connect()` disables that optimizer. We pin `<3` and test against it.
