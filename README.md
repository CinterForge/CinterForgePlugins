# CinterForgePlugins
CinterForge Desktop Plugins

## SVG product faces

Build renders Pack/MOD faces from the uniquely named authored SVG under
`Builds/Templates/SVG`, substituting scalar metadata using embedded controls.
The original SVG is embedded in the existing loaded JPEG payload; the current
JPEG encoder settings are unchanged. Missing/duplicate SVGs or invalid
composition fail explicitly. Pack faces and MOD assignments resolve explicit catalog IDs to the canonical
SVG library. Legacy PSD filename values are identifiers only and never opened.
Build no longer generates PSD/JSON sidecars for Pack or MOD products. Missing
or ambiguous selected templates fail.

## Pack discovery authority

Discover products from authored Assistant Pack directories and their owned
content. The existing discovery implementation is
`Tools/build_assistant.py` and `pipeline/stage/models/pack_discovery.py`.
The canonical SVG library supplies artwork, not a separate product catalog.
Generated catalogs are outputs, not additional authored spreadsheet inputs.
Do not recreate the retired Pack/DLC spreadsheet families. The remaining
CSV-dependent legacy producer and dirty-target paths must be replaced with
the actual discovery contract before the full Plugins lifecycle is accepted.

## Setup ownership

Setup no longer invokes the missing Creative Suite `build_data_sources.py`.
The authored source-provider list `pipeline/setup/dataSources/data_sources.csv`
is retained for the later Creative Suite phase. It is not the Pack catalog.
Required acquisition, Registry and RAG producers remain in Setup; Registry
imports its moved provider modules from Plugins and uses Server's shared I/O
for sibling Builds paths. The lifecycle still stops on producer failure and
prints the exact missing producer path. No Registry data is reset or replaced.

RAG generated-product caches use Server's shared
`cf/build_cinterforge/publishing/cloudflare_r2_sync.py` transport. A successful
remote lookup without an archive is a cache miss; a missing transport or failed
cache lookup is an explicit Setup failure, not a cache miss. No second copy of the R2
transport is maintained under Plugins.

## Native Card Build environment

Card rendering uses the already staged and tested Server `RuntimeEnv.zip` for
the native maintainer platform, including its Cairo launcher and bundled fonts.
Both `./Cinter build plugins` and `python3 Tools/generate_assistant_assets.py`
use this one execution path. No pip installation in the invoking Python.
The Server Test receipt must match the archive bytes and include its Cairo probe.
The temporary extracted environment under `Builds/Intermediates/Plugins` is
removed after success or failure. Setup data and authored SVGs are unchanged.

Regression coverage is grouped in the existing `Tests/test_lifecycle.py`,
`Tests/test_model_ownership.py`, and `Tests/test_svg_product_pipeline.py` suites.
Extend these suites rather than creating a file for each fix.
