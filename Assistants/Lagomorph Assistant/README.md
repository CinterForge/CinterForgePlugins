# Lagomorph source and publication contract

The Google Drive export supplied on 2026-11-04 provided the original Macintosh game, six Battle files, a System 7/Basilisk II emulator bundle, classic game manuals, Lagomorph 2 canon/review/prototype materials and a Lagomorph Assistant/Pack skeleton.

This Assistant project is the authored content identity for both games. `Games.json` distinguishes the original classic Mac game from the planned IF title. `Editable/Sources - Sources.csv` uses repo-relative sources so `update-data` can rebuild one RAG without the Drive mount. `Artwork` contains only PSDs actually supplied; missing Identifire/Registry PSDs have **not** been fabricated. Artwork requires SVG conversion/verification under `update-assets`.

`Source/Lagomorph1/LagomorphGameSource.zip` contains only the original game files and their Macintosh AppleDouble metadata, not a bootable HFS image. It **must not** be published or extracted as an ordinary folder and claimed playable: the 0-byte data fork of the executable relies on resource metadata. The original archive also contains an Apple PERFORMA.ROM and a 500 MB System 7 HD, which were deliberately excluded. Infinite Mac supplies its own hosted boot OS in an iframe. Public release needs a separate rights-reviewed, valid game-only disk image; no Apple's ROM/OS is staged by this integration.

The existing Lagomorph 2 materials are strategy-game canon/review and a Warren Assault prototype. No authored IF source or compiled IFPlayer/Z-machine story was identified in the upload. `lagomorph-2` remains authoring-only until it exists and passes IFPlayer tests.

Generated RAG manifests, downloaded game disks, staged web catalog, Cards and Packs belong under sibling Builds; they are never authoritative authoring inputs. Production publishing remains subject to the existing private allowlist.
