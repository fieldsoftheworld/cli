# ftw-cli

Field boundaries for any place on Earth, from your terminal. `ftw` queries the [Fields of The World](https://fieldsofthe.world/) 2nd Edition in place (every agricultural field from 2017 to 2025), exports any area to the format you work in, and runs the FTW models on new Sentinel-2 imagery without PyTorch.

![Field boundaries in Beauce, France, drawn by ftw view](docs/img/beauce.png)

<sub>`ftw view "1.55,48.20,1.70,48.30" --out beauce.png`: 986 fields in Beauce, France, from the 2025 edition, colored by model score.</sub>

## Install

```sh
uv tool install 'ftw-cli[inference] @ git+https://github.com/fieldsoftheworld/cli'
ftw --install-completion
```

The base install queries, exports, and draws the 2nd Edition. The `imagery` extra adds Sentinel-2 download, `inference` adds the models, and `stats` adds `ftw stats`.

## Use

An area is a place name, `xmin,ymin,xmax,ymax` in degrees, or a polygon file (`.geojson`, `.gpkg`, `.parquet`, `.fgb`, or `.shp`). Place names go through OpenStreetMap's geocoder and are cached. A file's polygons are merged into one area, so a county, a watershed, or a farm outline counts only the fields that touch it.

```sh
ftw data query "Story County, Iowa"                  # field count, area, mean score
ftw data query "Story County, Iowa" --stats          # plus field-size percentiles and size classes
ftw data query "Ames, Iowa" --year all              # the same for every year, with a trend line
ftw data query "Poltava, Ukraine" --year 2019..2024 --out poltava.parquet
ftw view "Chartres, France" --out chartres.png       # a map of the fields
```

`--out` writes `.parquet`, `.geojson`, `.gpkg`, or `.fgb`. Parquet output is [fiboa](https://fiboa.org) GeoParquet, as the 2nd Edition publishes it, sorted along a Hilbert curve with a bbox column so other readers can filter it by area. Queries read only the parts of the 2nd Edition that overlap the area, so a county in Iowa takes about 8 seconds. An export of several years is one file with a `year` column; in Parquet, each row's `collection` names its year's 2nd Edition collection.

`ftw data diff "Ames, Iowa" --from 2018 --to 2024` matches the two years' fields and labels each as kept, changed, split, merged, new, or lost, with counts and area for both years; `--out` writes the later year's fields and the lost ones with `year` and `change`. In Ames, 372 of 2018's 598 fields are kept in 2024, 100 merged into 14 larger ones, and 80 were lost while 70 are new.

`--min-area` and `--max-area` (m²) keep fields in a size range, and `--min-score` keeps fields the model scored at least that high (0 to 100). They work on `data query` and `view`, and the area bounds also work on `detect` and `polygonize`, which drop fields under 500 m² unless told otherwise:


```sh
ftw data query "Ames, Iowa" --min-area 50000 --min-score 80 --out big.parquet
```

`--stats` adds field size in hectares: the 10th, 25th, 50th, 75th, and 90th percentiles, and the number and total area of fields under 1 ha, 1 to 10 ha, 10 to 100 ha, and 100 ha or more. Over several years it adds the median field size for each year, with its own trend line.

`--year` takes one year, a range (`2019..2024`), a list (`2018,2021,2024`), or `all`. Several years give one summary row per year, ending with a trend line:

```text
fields  2017 █▅█▇▁▃▄▄▄ 2025  -14% since 2017
```

## Detect fields on new imagery

```sh
ftw detect "Ames, Iowa" --year 2024 --out ames.gpkg
```

This picks the least cloudy Sentinel-2 scenes near planting and harvest from the crop calendar, downloads them, runs a PRUE model (`prue-ccby-b5` by default, or `--model prue-ccby-b3` or `-b7`) through onnxruntime (on a GPU if there is one), and splits the result into fields with BoundaryVote ([ftw-fbp](https://pypi.org/project/ftw-fbp/)'s `FTW_2E`). A 10 km box takes about 30 seconds on a CPU. For the fields of the quarterly model behind the 2nd Edition, use `ftw data query`, which reads the published fields for 2017 to 2025 instead of running the model again. `--out` takes `.parquet`, `.gpkg`, `.geojson`, or `.fgb`; Parquet is fiboa GeoParquet with the model, BoundaryVote setting, and later scene's date in its metadata. Output is in EPSG:4326 unless you pass `--crs`, either an EPSG code such as `3857` or `utm` to keep the imagery's UTM meters; `ftw data query --out` takes `--crs` too, where `utm` is the zone at the area's center. Each field is one Polygon with `score` (its mean field probability × 100, rounded, as in the 2nd Edition) and its mean field and boundary probabilities as `field_prob` and `boundary_prob`. The imagery and probabilities are deleted afterwards unless you pass `--keep DIR`, which keeps them there as `imagery.tif` and `scores.tif`. It prints `path`, `fields`, `crs`, `model`, `scenes` (the two scene ids), and `rasters_dir` (the `--keep` directory, or `null`). The steps are also separate commands:

```sh
ftw imagery download "Ames, Iowa" --year 2024 --out ames.tif
ftw predict ames.tif --out scores.tif --model prue-ccby-b7
ftw polygonize scores.tif --out fields.parquet
```

`ftw imagery search "Ames, Iowa" --year 2024` shows the two scenes `imagery download` would use, each with `id`, `date`, `cloud_cover`, `href` (its STAC item), `host`, `target_date` (the crop calendar date searched around), `aoi_nodata` (the percent of the area outside the scene), and `window` (`early` for planting or `late` for harvest).

`ftw models list` shows the models, with `name`, `title`, `description`, `version`, `license`, `url`, `sha256`, `windows`, `default` (the one `detect` and `predict` use when you don't pass `--model`), `normalization`, `resize_factor`, and `cached`. They download once to `~/.cache/ftw-cli` (or `$FTW_CACHE_DIR`). The imagery and the field and boundary probabilities are Cloud Optimized GeoTIFFs. CI checks sample outputs with `fiboa validate` and `rio cogeo validate`, so they open in QGIS, lonboard, GDAL, and the fiboa tools.

## Compare field sets

```sh
ftw compare reference.parquet detected.gpkg --out matches.parquet
```

`ftw compare` matches each field in the second file to at most one field in the first by intersection over union (IoU at least 0.5 by default, `--iou` to change it), measured in the UTM zone of the reference. It reports precision, recall, F1, the mean IoU of the matches, the share of reference area that is matched, and how many predicted fields merge several reference fields or split one. The files can be in any of the formats above and any CRS. `--out` writes the second file's fields with `match_iou` and `matched_id`, and the output's `path` and `written` give the file and its field count; they are `null` without `--out`. Detecting Ames, Iowa for 2024 with `prue-ccby-b5` and comparing it with the 2nd Edition for the same year matches 273 of its 578 fields (precision 0.42, recall 0.47, mean IoU 0.75).

## Field statistics from rasters

```sh
ftw stats fields.parquet --raster ndvi.tif --raster dem.tif --out fields_stats.gpkg
```

`ftw stats` adds each field's mean, standard deviation, minimum, maximum, and pixel count from every band of each raster, in any CRS. Columns are named `{band}_{stat}` after the band's description (`B04_2024_03_19_mean`), or `{raster}_b{n}_{stat}` when a band has none. `--bands 1,2` picks bands. [exactextract](https://github.com/isciences/exactextract) weights each pixel by the share of it inside the field, so a field smaller than a pixel still gets values and `count` is the covered pixel area, not a whole number. A multi-part field is measured and written as its largest polygon. It needs the `stats` extra.

## Use as a library

```python
from pathlib import Path

import ftw_cli

for model in ftw_cli.list_models():
    print(model.name, model.title, model.cached)

result = ftw_cli.detect(
    ftw_cli.BBox(-93.63, 42.0, -93.62, 42.01),
    Path("fields.gpkg"),
    year=2024,
)
print(result.fields, result.scenes)
```

The public API is `ftw_cli.__all__`. Files go to paths you choose. Results are frozen records with `to_dict()`, except that `download_model` returns the weights' `Path` and `season_dates` returns a pair of dates. Expected failures raise `ftw_cli.FtwError` subclasses, progress arrives through `on_progress`, and the package ships `py.typed`. The base install covers `list_models`, `download_model`, and `compare`; imagery and inference need their extras.

## For scripts and agents

Every command prints JSON when its output is piped, or with `--json`, and tables in a terminal. Progress goes to stderr and only in a terminal. Errors go to stderr with a non-zero exit, and nothing prompts.

```sh
ftw data query "Chartres, France" --year 2023 | jq .fields
ftw schema detect                       # every parameter of a command as JSON Schema
```

The `ftw` agent skill tells an agent which command answers which question, when to use the precomputed data instead of running a model, and which output format to pick. Install it whichever way suits your agent:

```sh
npx skills add fieldsoftheworld/cli                          # Claude Code, Cursor, Codex, and other agents
/plugin install ftw --marketplace fieldsoftheworld/cli       # inside Claude Code, as a plugin
ftw skill --out ~/.claude/skills                             # from an installed ftw
```

The skill is [`skills/ftw/SKILL.md`](skills/ftw/SKILL.md); while the repository is private, the first two need GitHub access to it.

## Troubleshooting

`ftw doctor` checks the install (versions, extras, GPU, cache) and whether Source Coop, Planetary Computer, Hugging Face, and Nominatim are reachable. Please include its output in bug reports. It exits non-zero when a check fails; extras you haven't installed show as missing.

## Develop

```sh
uv sync --all-extras
uv run pre-commit run --all-files
uv run pytest                 # unit tests
uv run pytest -m integration  # reads from Source Coop
```

[docs/design.md](docs/design.md) covers the design and what is planned.
