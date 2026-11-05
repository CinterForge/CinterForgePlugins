# Reusable RAG source adapters

The source pipeline is divided by **transport** and **format**, not by product or game.

## Download categories

- `HTTPDownloader`: JSON, CSV, HTML, ZIP/JAR, PDFs, and other direct HTTP assets.
- `MediaWikiAPIDownloader`: parsed article payloads from Minecraft Wiki or another MediaWiki site.
- `LocalFileDownloader`: checked-in files, generated registries, authored spreadsheets, and prior build outputs.

Every downloader writes the acquired file plus a sibling `.source.json` containing URL, byte count, SHA-256, cache/download status, and timestamp. Downloads belong under `Builds/Intermediates/RAG/Downloads/<topic>/<source>/`.

## Parser categories

- `JSONParser` / `JSONLParser`
- `CSVParser`
- `XLSXParser`
- `HTMLParser`
- `ZipArchiveParser` for ZIP/JAR contents

Topic builders remain responsible only for converting parsed source objects into the common normalized RAG record schema. This lets Minecraft reuse the same HTTP, MediaWiki, HTML, JSON, XLSX, and JAR adapters that later corpora use.
