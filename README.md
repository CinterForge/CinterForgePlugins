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

Registry scheduled-update logs are written to the native application root
`Logs/CinterForgePlugins/Registry/registry_cron.log`; reinstall an existing
scheduled job to activate the updated command. Minecraft RAG datagen captures
Java console output under `Logs/CinterForgePlugins/RAG/Minecraft`, not Builds.
Private content sync includes the complete Registry and RAG data trees, but
not their historical operational logs.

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

## Interactive Fiction Project Build

Full Plugins Build regenerates IF project products **before** generating Pack
Cards. `Tools/InteractiveFiction/pack_producers` owns only Pack assembly,
Story product staging, Terminal Play packaging, Starter resources and Pack art
synchronization. `build_projects.py` orchestrates those producers using the
already-tested native RuntimeEnv. No Server source checkout is needed by this
IF build entrypoint; no `cf` or `ServerSDK` tree is duplicated in Plugins.

The compiler, analysis, replay, SDK, imaging, browser inputs and native tools
come from the extracted RuntimeEnv's sealed `python/iftoolchain` payload.
Plugins does not acquire or rebuild Inform, Graphviz, Bocfel, Code OSS or Python.
Authoritative inputs remain native `CinterForge/Projects` (or
`CINTERFORGE_PROJECTS_ROOT`), shared `Builds/Assets`, and Plugins' authored Pack
art. Build refreshes Project semantics, Game, Site, Story archive deltas and
Starter resources before rendering Cards. The IF and Card producers share one
extracted RuntimeEnv in Build; Stage validates generated project bundles, and
Test replays current source-backed Stories. Missing runtime inputs or a failed
producer stop the lifecycle.

The existing Plugins publisher distributes Pack Cards; Server's existing
Build/Stage/Test/Publish and editable IF archive distribution remain unchanged.
No second public distribution route is added. Browser-only lifecycle scope is
unchanged.

## Generated reports and Pack manifests

Asset diagnostics (`build_asset_manifest.json`, `build_asset_report.md`,
`asset_payload_report.json`) are written to the native application root under
`Logs/CinterForgePlugins/Manifest`, not the shared Builds root. Pack metadata
required by Stage, Publish, published-product Setup and Terminal is stored
in `Builds/Packs/Manifest` (`pack_dlc_manifest.json` and
`plugins_distribution.json`). These product manifests are not disposable logs.
Product-specific Template manifests and published manifest formats are unchanged.

## Incremental Build and distribution

Run the full owner lifecycle with the tested Server RuntimeEnv:

```sh
./Cinter all all publish beta
```

This runs Setup, Build, Stage, Test, Publish in that order and stops on the
first failure. Setup runs the existing source acquisition, Registry/card
Database preparation, Assistant and topic RAG preparation, and required
Pleias Q4 Card model preparation. Each producer retains its existing reuse
checks; optional BuiltIn model installation remains a separate target.
Registry preparation does not upload the Registry or force image downloads.
The existing SVG/product discovery is authoritative; no retired Pack
or DLC spreadsheets are required. Every available Pack is checked against its
exact archive member inventory, metadata and child content hashes, including
Story Play files. Clean ZIPs are not recompressed. The existing per-Pack JSON
retains the renderer/input fingerprint and face/payload hashes so clean Cards
are not re-rendered or re-embedded. The first run after this change establishes
those receipts (existing faces may be regenerated once). A source touch alone
or change to an unrelated Story does not dirty another Pack.

`./Cinter publish plugins beta` (or `publish all beta`) publishes the already
built, staged and tested products. The `internal` channel is also supported.
Publication uses the existing private `cdn-assets-dev` bucket and one manifest
under `CinterForgePlugins/Distribution/<channel>/Native/`. Immutable verified
SHA-256 objects are reused. Unchanged manifests are not uploaded. Browser FAQ
approval metadata is included; there is no separate Browser Pack distribution.
Raw RAG review files, standalone model packages and Registry datasets are excluded.

Receive/update published products on another developer machine:

```sh
./Cinter setup all beta
```

Setup downloads missing or hash-changed products, verifies them, and restores
Stage and its catalog reports. The storage contract is:

- `Builds/Packs/Built`: complete built Pack Cards (producer only).
- `Builds/Packs/Staged`: verified complete Pack Cards.
- `Builds/Intermediates/Packs/PackMasters`: lightweight Pack listing faces.
- `Builds/Templates/Installers`: lightweight Template listing faces.
- `Builds/Templates/Output`: complete Template Cards.
- Native `CinterForge/Catalog/{Packs,Templates}`: lightweight installer Cards.
- Native `CinterForge/PlugIns/{Packs,Templates}`: selected complete installed Cards.

Native startup synchronizes Catalog and updates selected installed Cards by
hash using authorized distribution access, without installing unselected Packs.
Existing bundled base Templates remain the initial defaults. Private R2 access
or an authorized HTTPS distribution endpoint is required for remote refresh;
developer credentials are never bundled. Unchanneled `setup plugins` still
prepares producer inputs. Authored SVGs arrive through `content internal`.
No developer Builds writes occur during native startup. The existing new Pack
install/purchase UI is not migrated by this change.
