# CinterForgePlugins

**Plan checkpoint: December 16, 2026 (Drop 83 delivered; Drop 84 unfinished).** The target contracts below supersede conflicting older design text. They are not release certification. Current native evidence: Terminal compiled on macOS; Stories published; Plugins built, staged and tested before R2 publication failed; Assets sync conflict, UCReg separation, end-to-end Plugins publication and installed Terminal launch remain open. Do not publish or expose unfinished features as available.

### Independent UCReg lifecycle (planned; candidate not accepted)

Run from `CinterForgePlugins`: `./Cinter setup UCReg`, `./Cinter build UCReg`, `./Cinter stage UCReg`, `./Cinter test UCReg`, `./Cinter publish UCReg`, or `./Cinter all UCReg`. The source warehouse `Builds/Registry/UCReg` and Registry inputs remain private. Publish only reviewed, validated public artifacts from `Builds/Registry/Output` through the existing live Registry destination; preserve the existing manifest, ZIP/index and public consumer contracts. No Registry files in private Content distribution, standard Plugins distribution, Terminal or Installer Card payloads. Registry-related Magic, Pokémon and Yu-Gi-Oh! RAG production must be opt-in with explicit inputs. Kevin must be able to run the entire ordinary Plugins lifecycle without `Builds/Registry`, with no implicit Registry downloads. Identifire is Coming Soon; when released, its authorized Packs install required Registry data on demand. Existing local Registry data is not deleted. Do not run the new UCReg commands against Drop 83 as though already implemented.

### Prepared indexes, models and Installer Cards

Plugins drives Converter's nine provider index producers (PD12M, Objaverse, Polyhaven, Openclipart, Heroicons, Lucide, Kenney, Incompetech, Mixamo) and their tests. Publish the prepared SQLite files independently, with verified version, size and hash records, subject to rights review. A single Installer Card identifies each provider and its prepared index; no second Card or embedded index. Mixamo indexes repository metadata only, with pinned asset references; never publish or bulk-acquire FBX/GLB assets for indexing. Selected source assets are acquired directly on demand. Cinter ships its existing Pleias Q4 brain for immediate offline use. Forge's AI Control Plugin manages catalog-driven creative models (Mitsua Diffusion One, Depth Anything V2, RealESRGAN, RemBG and future models) using shared install/uninstall/update/verify infrastructure and direct anonymous source acquisition. Do not distribute Forge weights through Cloudflare. No standalone Mitsua installer artwork required. Maintain local model acquisition acceptance; no interactive sign-in or fabricated products. Prepared-index publication is implemented in delivered Drops 81–82 but live acceptance and end-user installer dispatch remain open.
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
Required non-Registry acquisition and RAG producers remain in Setup. Registry uses its independent planned UCReg lifecycle and shared Server I/O. The lifecycle still stops on producer failure and
prints the exact missing producer path. No Registry data is reset or replaced.

Registry scheduled-update logs are written to the native application root
`Logs/CinterForgePlugins/Registry/registry_cron.log`; reinstall an existing
scheduled job to activate the updated command. Minecraft RAG datagen captures
Java console output under `Logs/CinterForgePlugins/RAG/Minecraft`, not Builds.
Target private content sync includes RAG but excludes the entire Registry tree; operational logs are excluded.

RAG generated-product caches use Server's shared
`cf/build_cinterforge/publishing/cloudflare_r2_sync.py` transport. A successful
remote lookup without an archive is a cache miss; a missing transport or failed
cache lookup is an explicit Setup failure, not a cache miss. No second copy of the R2
transport is maintained under Plugins.

## Native Setup environment

Full Setup runs Assistant/template mirroring, acquisition and RAG producers in
one verified Server `CinterEnv.zip` session. These producers import spreadsheet,
HTML and PDF libraries that are not part of lightweight DevTools Python. The
existing Converter database dependency setup and model acquisition remain host
operations. Setup uses the same archive verification and disposable Intermediates
extraction contract as Card Build, selecting the CinterEnv profile instead.
Browser-only Setup does not acquire or extract either environment.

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
first failure. Ordinary Setup must run non-Registry acquisition and RAG preparation, database dependency setup, and local model acceptance preparation (including the existing Cinter Q4 Card model). Registry is not a prerequisite. Build and
Test prepare and verify the nine provider indexes. Prepared SQLite indexes are independent published objects; source assets and creative model weights are not distribution payloads. Each producer retains its existing
reuse checks.
Registry preparation is separate from ordinary Plugins Setup.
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

Prepared provider indexes are independent Cloudflare objects referenced by a
single Installer Card. Publish includes SQLite indexes, not source datasets,
Mixamo animations, character models or Forge model weights. Forge AI Control
uses direct model acquisition definitions; Cinter retains its embedded Q4.
The `prepared-indexes` distribution records provide checksums and sizes for
prepared databases. Developer Setup restores indexes and Cards; Catalog sync
copies only faces. User-facing install/uninstall dispatch is separate runtime
integration. Full maintainer acquisition and validation remain mandatory.

Receive/update published products on another developer machine:

```sh
./Cinter setup all beta
```

Setup downloads missing or hash-changed products, verifies them, and restores
Stage and its catalog reports. Native Terminal release Setup invokes the same
receiver for its Card dependency before the cached Setup gate. A valid local
publication is reused without network I/O; otherwise the last selected
published channel (beta by default) supplies the missing or divergent Cards.
Verified local full-Card aliases are reused before downloading. This scoped
preparation does not acquire databases/models, run the Plugins producer,
publish, remove unrelated generated outputs, or change the user's Catalog.
Local development catalogs are never promoted into release artifacts.
The storage contract is:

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

### Full native developer installation

`./Cinter setup dev` prepares the authored model catalog and the nine Converter provider indexes, then verifies and installs their bytes under the native CinterForge `Models/BuiltIn`, `Models/Downloaded` and `DataSources` directories. `--prepared-only` is the Terminal development lifecycle's post-Build/Stage entry point: it reuses prepared products, verifies copies, and does not publish or grant entitlements. The developer path installs all authored models; installation does not certify inference. Released apps retain separate built-in, direct-model and prepared-index acquisition policies.
