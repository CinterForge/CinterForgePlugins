# Plugins IF Pack producer

`build_projects.py` is the entrypoint from `pipeline/production.py`. The
`pack_producers` directory contains only the Pack-specific assembly modules.
All compiler, analysis, replay, browser, SDK and native tool dependencies are
loaded from the existing, receipt-verified RuntimeEnv. There is no copied
`cf` or `ServerSDK` tree and no IF dependency on a Server checkout.

Projects and Assets remain external authored inputs. Build regenerates the
Story products before Pack Card assembly. Stage validates the generated
archives; Test verifies source-backed replay evidence. The Server producer and
its publication behavior remain intact.
