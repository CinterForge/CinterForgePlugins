

/*
CRAFTMASTER-World.js
------------------
CraftMaster World template host plugin.

This plugin owns World-mode behavior for Forge:
- initializes the native CraftMaster bridge through Cinter's one-shot gate
- reads CraftMaster/Worlds.json from disk
- normalizes worlds/dimensions into world picker options
- updates map metadata and preview imagery when the picker changes
- keeps the Forge panel disk-driven while saved cards remain payload-driven in
  Collection
*/
(function () {
    // Declare global-to-page object to contain global-to-viewer elements.
    var global = (function () { return this; }).call();
    global.CraftmasterWorldPlugin = {};
})();

function CraftMasterWorldJSONBool(value, fieldName) {
    if (value === true || value === 1) return true;
    if (value === false || value === 0 || value === null || value === undefined || value === "") return false;
    var text = String(value).trim().toLowerCase();
    if (text === "1" || text === "true" || text === "yes") return true;
    if (text === "0" || text === "false" || text === "no") return false;
    console.error("[CRAFTMASTER-World][FATAL] invalid Worlds.json boolean", { field: fieldName || "", value: value });
    throw new Error("[CRAFTMASTER-World][FATAL] invalid Worlds.json boolean " + String(fieldName || ""));
}



CraftmasterWorldPlugin = CraftmasterWorldPlugin || function () { }; // keep existing namespace if defined

CraftmasterWorldPlugin = function (cinter) {
    this.gCinter = cinter
    this.worlds = [];
    this.worldsByPath = {};
    this.currentWorld = null;
    this.currentWorldName = "";
    this.currentDimension = "Overworld";
    this.currentPath = "";
    this._initialized = false;
    this._initializeInFlight = false;
    this._initializeCallbacks = [];
    this._initializeStatusTimer = null;
    this._initializeStatusDots = 0;
    this._initializeAttempt = 0;
    this._forgeRefreshTimer = null;
    this.compositor = new CinterCompositor(cinter)
    this.compositor.initialize("CraftmasterWorldPlugin")
};
CraftmasterWorldPlugin.prototype = {

    constructor: CraftmasterWorldPlugin,

    /*
    Initializes World mode and refreshes Worlds.json.

    Initialization is asynchronous and guarded against duplicate concurrent
    callers.  Forge can call this on entry and the plugin will queue callbacks
    while a refresh is already in flight.
    */
    Initialize: function (callback, options) {
        this.serviceHost = (window.location && window.location.hostname) ? window.location.hostname : "127.0.0.1";
        this.viewerServiceBase = this.gCinter.GetViewerServiceBase();
        this.mapBaseURL = this.viewerServiceBase + "/user?/CraftMaster/Maps/";

        options = options || {};

        if (callback) {
            this._initializeCallbacks = this._initializeCallbacks || [];
            this._initializeCallbacks.push(callback);
        }

        if (this._initializeInFlight === true) {
            return;
        }

        this._initializeInFlight = true;
        this._initialized = false;
        this.StartInitializeStatusPump();

        var self = this;

        this.InitializeCraftMaster(function (initResponse) {
            self.LoadWorldsJSON(function (response) {
                var ok = false;
                var initError = null;
                try {
                    self.ApplyWorldsJSON(response || {});
                    ok = !!(self.worlds && self.worlds.length);
                } catch (e) {
                    initError = e;
                    console.error("[CRAFTMASTER-World][FATAL] Worlds.json apply failed; initialization stopped", e);
                    ok = false;
                }

                self._initializeInFlight = false;
                self._initialized = ok;
                self.StopInitializeStatusPump(ok);

                var callbacks = self._initializeCallbacks || [];
                self._initializeCallbacks = [];
                for (var i = 0; i < callbacks.length; i++) {
                    try { callbacks[i](response || {}, ok, initResponse, initError); } catch (e) { console.warn("[CRAFTMASTER-World] Initialize callback failed", e); }
                }

                /*
                Do not re-enter Forge panel rendering from inside initialization.
                Forge awaits prepareCinterUI and performs the panel render once.
                Re-rendering from here can create a Skin->World mode loop where
                World appears "not initialized" and repeatedly starts init.
                */
            });
        }, options);
    },

    UpdateInitializeStatus: function () {
        this._initializeStatusDots = (this._initializeStatusDots + 1) % 21;
        var dots = new Array(this._initializeStatusDots + 1).join(".");
        var message = (this.debugInit === true) ? ("Craftmaster initializing" + dots) : "";

        try {
            if (this.gCinter && typeof this.gCinter.UpdateStatusBar === "function") {
                this.gCinter.UpdateStatusBar(message, { origin: "CRAFTMASTER-World.Initialize", state: "loading" });
            } else if (this.gCinter && typeof this.gCinter.UpdateStatus === "function") {
                this.gCinter.UpdateStatus(message);
            }
        } catch (_) { }
    },

    StartInitializeStatusPump: function () {
        this.StopInitializeStatusPump(false, true);
        this._initializeStatusDots = 0;
    },

    StopInitializeStatusPump: function (success, silent) {
        if (this._initializeStatusTimer) {
            clearInterval(this._initializeStatusTimer);
            this._initializeStatusTimer = null;
        }

        if (silent === true) {
            return;
        }

        try {
            if (this.gCinter && typeof this.gCinter.UpdateStatusBar === "function") {
                this.gCinter.UpdateStatusBar(success ? "Craftmaster initialized" : "Craftmaster initialization failed", {
                    origin: "CRAFTMASTER-World.Initialize",
                    state: success ? "success" : "error"
                });
            } else if (this.gCinter && typeof this.gCinter.UpdateStatus === "function") {
                this.gCinter.UpdateStatus(success ? "Craftmaster initialized" : "Craftmaster initialization failed");
            }
        } catch (_) { }
    },

    /*
    Delegates native CraftMaster initialization through Cinter.EnsureRuntimeInitialized.

    CraftMaster owns its native endpoint; Cinter owns only the generic one-init gate.
    */
    InitializeCraftMaster: function (callback, options) {
        options = options || {};

        var cinter = this.gCinter || (typeof window !== "undefined" ? window.Cinter : null);
        if (!cinter || typeof cinter.EnsureRuntimeInitialized !== "function") {
            console.error("[CRAFTMASTER-World][FATAL] Cinter.EnsureRuntimeInitialized missing; cannot initialize CraftMaster safely.");
            if (callback) callback(null);
            return;
        }

        var self = this;
        cinter.EnsureRuntimeInitialized("craftmaster", function () {
            if (!window.CinterBridge || typeof CinterBridge.request !== "function") {
                console.warn("[CRAFTMASTER-World] CinterBridge missing; cannot initialize native CraftMaster runtime.");
                return false;
            }
            return CinterBridge.request(
                "cinter.command",
                { command: "/craftmaster?MCInitializeCraftmaster" },
                { timeoutMs: 15000, acceptedTimeoutMs: 120000 }
            ).then(function (response) {
                if (response && response.ok === false) {
                    console.warn("[CRAFTMASTER-World] native initialize returned failure", response);
                    return false;
                }
                return true;
            }).catch(function (err) {
                console.warn("[CRAFTMASTER-World] native initialize failed", err);
                return false;
            });
        }, {
            label: "CraftMaster",
            origin: "CRAFTMASTER-World.InitializeCraftMaster",
            callback: function (ok) {
                if (callback) callback(ok === true ? { ok: true } : null);
            }
        });
    },

    /*
    Loads the current disk-backed CraftMaster world index.

    Forge World mode reflects what is currently on disk.  Saved World cards in
    Collection are still rendered from their loaded card metadata and package.
    */
    LoadWorldsJSON: function (callback) {
        var baseURL = this.viewerServiceBase + "/user?/CraftMaster/Worlds.json";
        var jsonURL = baseURL + (baseURL.indexOf("?") >= 0 ? "&_=" : "?_= ").replace(" ", "") + Date.now();

        try {
            if (this.gCinter && typeof this.gCinter.UncacheItem === "function") {
                this.gCinter.UncacheItem(baseURL);
                this.gCinter.UncacheItem(jsonURL);
            }
        } catch (_) { }

        this.gCinter.DownloadItem(jsonURL, jsonURL, "json", function (response) {
            if (callback) callback(response || {});
        });
    },

    RefreshWorldsJSONOnly: function (callback, options) {
        options = options || {};
        this.serviceHost = (window.location && window.location.hostname) ? window.location.hostname : "127.0.0.1";
        this.viewerServiceBase = this.gCinter.GetViewerServiceBase();
        this.mapBaseURL = this.viewerServiceBase + "/user?/CraftMaster/Maps/";

        var self = this;
        this.LoadWorldsJSON(function (response) {
            self.ApplyWorldsJSON(response || {});
            self._initialized = !!(self.worlds && self.worlds.length);
            if (options.workspace || options.metadata) {
                self.RefreshForgeMapUI(options.workspace || null, options.metadata || null);
            }
            if (callback) callback(response || {}, self._initialized);
        });
    },

    CacheBustURL: function (url) {
        var text = String(url || "").trim();
        if (!text || text.indexOf("data:") === 0 || text.indexOf("blob:") === 0) return text;
        var token = this._assetCacheBust || 0;
        if (!token) return text;
        return text + (text.indexOf("?") >= 0 ? "&_=" : "?_= ").replace(" ", "") + encodeURIComponent(token);
    },


    ValidateRenderableImageURL: function (url, callback) {
        var testURL = String(url || "").trim();
        if (!testURL) {
            if (callback) callback(false, "missing-url");
            return;
        }

        var image = new Image();
        image.crossOrigin = "anonymous";

        var completed = false;
        var timeoutId = setTimeout(function () {
            if (completed) return;
            completed = true;
            try { image.onload = null; image.onerror = null; } catch (_) { }
            if (callback) callback(false, "timeout");
        }, 4000);

        image.onload = function () {
            if (completed) return;
            completed = true;
            clearTimeout(timeoutId);

            var width = Number(image.naturalWidth || image.width || 0);
            var height = Number(image.naturalHeight || image.height || 0);
            if (!isFinite(width) || !isFinite(height) || width <= 0 || height <= 0) {
                if (callback) callback(false, "empty-size");
                return;
            }

            /*
            A decode success is not enough here.  The final Color Contours image
            can exist while still being an all-black/empty transitional artifact.
            Sample a small canvas and require at least a few visible, non-black
            pixels before promoting it over the last live World Map progress image.
            */
            try {
                var sampleCanvas = document.createElement("canvas");
                var sampleW = Math.max(1, Math.min(64, width));
                var sampleH = Math.max(1, Math.min(64, height));
                sampleCanvas.width = sampleW;
                sampleCanvas.height = sampleH;
                var ctx = sampleCanvas.getContext("2d");
                ctx.drawImage(image, 0, 0, sampleW, sampleH);
                var pixels = ctx.getImageData(0, 0, sampleW, sampleH).data;
                var visible = 0;
                var colored = 0;
                for (var i = 0; i < pixels.length; i += 4) {
                    var r = pixels[i];
                    var g = pixels[i + 1];
                    var b = pixels[i + 2];
                    var a = pixels[i + 3];
                    if (a > 8) visible++;
                    if (a > 8 && (r > 12 || g > 12 || b > 12)) colored++;
                    if (colored >= 8) break;
                }

                if (visible <= 0 || colored < 8) {
                    if (callback) callback(false, "blank-or-black");
                    return;
                }
            } catch (sampleError) {
                /*
                If sampling is blocked for any reason, still accept decoded same-origin
                images rather than force a black fallback. The common failure we are
                guarding against is 404/empty/black; decode success is enough when
                sampling is unavailable.
                */
                console.warn("[CRAFTMASTER-World] final image sample check skipped", sampleError);
            }

            if (callback) callback(true, "loaded");
        };

        image.onerror = function () {
            if (completed) return;
            completed = true;
            clearTimeout(timeoutId);
            if (callback) callback(false, "load-error");
        };

        image.src = testURL;
    },

    GetCurrentProgressMapArtworkURL: function (metadata) {
        metadata = metadata || (this.gCinter && this.gCinter.gCurrentControlCard ? this.gCinter.gCurrentControlCard.metadata : null) || {};

        var worldName = String(
            metadata.craftmaster_world_name ||
            metadata.world_name ||
            metadata.current_world_name ||
            this.currentWorldName ||
            ""
        ).trim();

        var dimension = String(
            metadata.craftmaster_dimension ||
            metadata.dimension ||
            metadata.current_dimension ||
            this.currentDimension ||
            "Overworld"
        ).trim() || "Overworld";

        if (!worldName) return "";

        var world = this.FindWorldEntry(worldName, dimension) ||
            ((this.currentWorldName === worldName && this.GetDimensionLabel(this.currentDimension || "Overworld") === this.GetDimensionLabel(dimension)) ? this.currentWorld : null);

        // A missing world/dimension must never reuse stale generated artwork.
        // Return the dimension thumbnail placeholder until that exact selection
        // has real region data and generated map assets.
        if (!world || this.GetDimensionStatusForWorld(worldName, dimension) === "missing") {
            return this.GetDimensionPlaceholderURL(dimension);
        }

        if (world.path) {
            return this.GetDimensionPreviewURL(worldName, dimension);
        }

        return this.GetDimensionPlaceholderURL(dimension);
    },

    WorldJsonBool: function (value, fieldName) {
        return CraftMasterWorldJSONBool(value, fieldName);
    },

    InferWorldStorageName: function (worldObject, dimObject) {
        var candidates = [
            dimObject && dimObject.path,
            dimObject && dimObject.thumbnail,
            dimObject && dimObject.thumbnail_uri,
            dimObject && dimObject.world_map_uri,
            dimObject && dimObject.color_contours_uri,
            worldObject && worldObject.path,
            worldObject && worldObject.folder_name,
            worldObject && worldObject.storage_name,
            worldObject && worldObject.world_folder,
            worldObject && worldObject.world_slug,
            worldObject && worldObject.thumbnail,
            worldObject && worldObject.thumbnail_uri,
            worldObject && worldObject.world_thumb
        ];
        for (var i = 0; i < candidates.length; i++) {
            var text = String(candidates[i] || "").replace(/\\/g, "/").trim();
            if (!text) continue;
            var m = text.match(/(?:^|\/)CraftMaster\/Maps\/([^\/]+)\//i) || text.match(/(?:^|\/)Maps\/([^\/]+)\//i);
            if (m && m[1]) return decodeURIComponent(m[1]);
            var parts = text.split("/").filter(function (part) { return !!part; });
            if (parts.length >= 2 && (parts[1] === "Overworld" || parts[1] === "Nether" || parts[1] === "End")) return parts[0];
        }
        return String((worldObject && (worldObject.folder_name || worldObject.storage_name)) || "").trim();
    },

    BuildWorldDimensionEntry: function (worldObject, dimKey, dimObject) {
        worldObject = worldObject || {};
        dimObject = dimObject || {};

        var dimLabel = this.GetDimensionLabel(dimObject.dimension || dimKey || "Overworld");
        var storageName = this.InferWorldStorageName(worldObject, dimObject) || String(worldObject.folder_name || worldObject.storage_name || "").trim();
        var displayName = String(worldObject.display_name || worldObject.world_display_name || worldObject.title || worldObject.name || storageName || "").trim();
        var path = String(dimObject.path || "").trim();

        if (!path && storageName) {
            path = storageName + "/" + dimLabel + "/";
        }

        return {
            identityContract: {
                cf_card_type: "craftmaster-world",
                uci_type_code: "CRFT",
                card_category: "craftmaster-world",
                card_section: "World",
                card_folder: "World",
                kind: "craftmaster-world"
            },
            name: storageName || String(worldObject.name || "").trim(),
            folder_name: storageName || String(worldObject.name || "").trim(),
            display_name: displayName || storageName,
            world_display_name: displayName || storageName,
            dimension: dimLabel,
            format: String(worldObject.format || dimObject.format || "java"),
            path: path,
            world_thumb: String(worldObject.world_thumb || worldObject.world_icon || worldObject.world_thumbnail_uri || worldObject.world_thumbnail || worldObject.thumbnail_uri || worldObject.thumbnail || ""),
            thumbnail_uri: String(dimObject.thumbnail_uri || dimObject.thumbnail || ""),
            world_map_uri: String(dimObject.world_map_uri || dimObject.world_map || ""),
            color_contours_uri: String(dimObject.color_contours_uri || dimObject.color_contours || ""),
            depth_uri: String(dimObject.depth_uri || dimObject.depth || ""),
            timestamp: String(worldObject.timestamp || dimObject.timestamp || ""),
            timestamp_map: String(dimObject.timestamp_map || ""),
            mapExists: dimObject.mapExists !== undefined ? dimObject.mapExists : 0,
            map_status: String(dimObject.map_status || "missing"),
            has_region_data: CraftMasterWorldJSONBool(dimObject.has_region_data, "has_region_data"),
            map_missing: CraftMasterWorldJSONBool(dimObject.map_missing, "map_missing"),
            map_dirty: CraftMasterWorldJSONBool(dimObject.map_dirty, "map_dirty"),
            color_contours_exists: CraftMasterWorldJSONBool(dimObject.color_contours_exists, "color_contours_exists"),
            world_map_exists: CraftMasterWorldJSONBool(dimObject.world_map_exists, "world_map_exists"),
            thumbnail_exists: CraftMasterWorldJSONBool(dimObject.thumbnail_exists, "thumbnail_exists"),
            depth_exists: CraftMasterWorldJSONBool(dimObject.depth_exists, "depth_exists"),
            left: dimObject.left,
            top: dimObject.top,
            right: dimObject.right,
            bottom: dimObject.bottom,
            villages: Array.isArray(dimObject.villages) ? dimObject.villages : (Array.isArray(worldObject.villages) ? worldObject.villages : [])
        };
    },

    NormalizeWorldsJSON: function (response) {
        var sourceWorlds = response && Array.isArray(response.worlds) ? response.worlds : [];
        var normalized = [];

        for (var i = 0; i < sourceWorlds.length; i++) {
            var worldObject = sourceWorlds[i] || {};

            if (worldObject.dimensions && typeof worldObject.dimensions === "object") {
                var dims = ["overworld", "nether", "end"];
                for (var d = 0; d < dims.length; d++) {
                    var dimKey = dims[d];
                    var dimObject = worldObject.dimensions[dimKey] || worldObject.dimensions[this.GetDimensionLabel(dimKey)] || null;
                    if (!dimObject) {
                        dimObject = { dimension: this.GetDimensionLabel(dimKey) };
                    }
                    normalized.push(this.BuildWorldDimensionEntry(worldObject, dimKey, dimObject));
                }
            } else {
                var flatDimension = worldObject.dimension || "Overworld";
                normalized.push(this.BuildWorldDimensionEntry(worldObject, this.GetDimensionKey(flatDimension), worldObject));
            }
        }

        return normalized;
    },

    ApplyWorldsJSON: function (response) {
        var currentIndex = response && response.current !== undefined ? Number(response.current) : 0;
        if (!isFinite(currentIndex) || currentIndex < 0) currentIndex = 0;

        var currentWorldName = response ? String(response.current_world_name || "").trim() : "";
        var currentDimensionValue = response ? response.current_dimension : 0;

        var currentDimension = "Overworld";
        if (currentDimensionValue === 1 || currentDimensionValue === "1" || currentDimensionValue === "Nether") {
            currentDimension = "Nether";
        } else if (currentDimensionValue === 2 || currentDimensionValue === "2" || currentDimensionValue === "End") {
            currentDimension = "End";
        }

        this.worlds = this.NormalizeWorldsJSON(response);
        this.worldsByPath = {};

        for (var i = 0; i < this.worlds.length; i++) {
            var w = this.worlds[i];
            if (w && w.path) {
                this.worldsByPath[w.path] = w;
            }
        }

        if (currentWorldName) {
            for (var worldIndex = 0; worldIndex < this.worlds.length; worldIndex++) {
                var world = this.worlds[worldIndex];
                if (!world) continue;

                var dim = this.GetDimensionLabel(world.dimension || currentDimension);
                var storage = this.NormalizeWorldStorageName(world);
                var display = this.NormalizeWorldDisplayName(world);
                if ((storage === currentWorldName || display === currentWorldName || world.name === currentWorldName) && dim === currentDimension) {
                    currentIndex = worldIndex;
                    break;
                }
            }
        }

        if (!this.worlds[currentIndex] && this.worlds.length) {
            currentIndex = 0;
        }

        this.currentWorld = this.worlds[currentIndex] || null;

        if (this.currentWorld) {
            this.currentWorldName = this.NormalizeWorldStorageName(this.currentWorld) || this.currentWorld.name || "";
            this.currentWorldDisplayName = this.NormalizeWorldDisplayName(this.currentWorld) || this.currentWorldName;
            this.currentDimension = this.GetDimensionLabel(this.currentWorld.dimension || currentDimension || "Overworld");
            this.currentPath = this.currentWorld.path || "";
        } else {
            this.currentWorldName = "";
            this.currentWorldDisplayName = "";
            this.currentDimension = currentDimension || "Overworld";
            this.currentPath = "";
        }
    },

    SetCurrentMap: function (currentWorldName, currentDimension) {
        currentDimension = currentDimension || "Overworld";

        var world = this.FindWorldEntry ? this.FindWorldEntry(currentWorldName, currentDimension) : null;
        if (!world && this.worlds && this.worlds.length) {
            world = this.worlds[0];
        }

        this.currentWorld = world || null;

        if (this.currentWorld) {
            this.currentWorldName = this.NormalizeWorldStorageName ? (this.NormalizeWorldStorageName(this.currentWorld) || this.currentWorld.name || "") : (this.currentWorld.name || "");
            this.currentWorldDisplayName = this.NormalizeWorldDisplayName ? (this.NormalizeWorldDisplayName(this.currentWorld) || this.currentWorldName) : this.currentWorldName;
            this.currentPath = this.currentWorld.path || "";
            this.currentDimension = this.currentWorld.dimension || currentDimension;
        } else {
            this.currentWorldName = currentWorldName || "";
            this.currentWorldDisplayName = currentWorldName || "";
            this.currentPath = "";
            this.currentDimension = currentDimension;
        }
    },

    BuildMapURL: function (worldName, dimension, imageName) {
        if (!worldName || !dimension || !imageName) return "";

        var world = String(worldName || "").trim();
        var dim = this.GetDimensionLabel(dimension || "Overworld");
        var image = String(imageName || "").trim();
        if (world && image && image.indexOf(world + " ") !== 0 && image !== "World Icon.png" && image !== "World Icon.jpeg") {
            image = world + " " + image;
        }

        return this.viewerServiceBase +
            "/user?/CraftMaster/Maps/" +
            encodeURIComponent(world) + "/" +
            encodeURIComponent(dim) + "/" +
            encodeURIComponent(image);
    },
    GetCurrentMapArtworkURL: function (metadata) {
        metadata = metadata || (this.gCinter && this.gCinter.gCurrentControlCard ? this.gCinter.gCurrentControlCard.metadata : null) || {};

        var worldName = String(
            metadata.craftmaster_world_name ||
            metadata.world_name ||
            metadata.current_world_name ||
            this.currentWorldName ||
            ""
        ).trim();

        var dimension = String(
            metadata.craftmaster_dimension ||
            metadata.dimension ||
            metadata.current_dimension ||
            this.currentDimension ||
            "Overworld"
        ).trim() || "Overworld";

        if (!worldName) return "";

        var world = this.FindWorldEntry(worldName, dimension) ||
            ((this.currentWorldName === worldName && this.GetDimensionLabel(this.currentDimension || "Overworld") === this.GetDimensionLabel(dimension)) ? this.currentWorld : null);

        // A missing world/dimension must never reuse stale generated artwork.
        // Return the dimension thumbnail placeholder until that exact selection
        // has real region data and generated map assets.
        if (!world || this.GetDimensionStatusForWorld(worldName, dimension) === "missing") {
            return this.GetDimensionPlaceholderURL(dimension);
        }

        if (world.path) {
            var cc = this.ResolveWorldAssetURL(world, "color_contours", "Color Contours.png");
            if (cc) return cc;
            var wm = this.ResolveWorldAssetURL(world, "world_map", "World Map.png");
            if (wm) return wm;
            var th = this.ResolveWorldAssetURL(world, "thumbnail", "Thumbnail.png");
            if (th) return th;
        }

        return this.GetDimensionPlaceholderURL(dimension);
    },

    GetCurrentDepthURL: function () {
        if (!this.currentWorldName) return "";
        var world = this.currentWorld || this.FindWorldEntry(this.currentWorldName, this.currentDimension || "Overworld");
        if (world && world.path) {
            return this.ResolveWorldAssetURL(world, "depth", "Depth.png");
        }
        return this.BuildMapURL(this.currentWorldName, this.currentDimension || "Overworld", "Depth.png");
    },

    GetCurrentWorldThumbnailURL: function () {
        var world = this.currentWorld || this.FindWorldEntry(this.currentWorldName, this.currentDimension || "Overworld");
        if (world) {
            var thumb = String(world.world_thumb || world.world_icon || world.world_thumbnail_uri || world.world_thumbnail || world.thumbnail_uri || world.thumbnail || "").trim();
            if (thumb) return this.BuildCraftMasterAssetURL(thumb);
        }

        if (this.currentWorldName) {
            var grouped = this.GetWorldEntriesByStorageName ? this.GetWorldEntriesByStorageName() : {};
            var group = grouped[this.currentWorldName] || null;
            if (group && group.thumbnail) return this.BuildCraftMasterAssetURL(group.thumbnail);
        }

        return this.GetDimensionThumbnailURL(this.currentWorldName, this.currentDimension || "Overworld");
    },

    GetDimensionCardArtworkURL: function (worldName, dimension) {
        return this.GetDimensionPreviewURL(worldName || this.currentWorldName, dimension || this.currentDimension || "Overworld");
    },

    GetLoadedCardForPackedAssets: function () {
        var card = null;

        try {
            if (this.gCinter && this.gCinter.gCurrentControlCard) {
                card = this.gCinter.gCurrentControlCard;
            }
        } catch (_) { }

        if (!card || typeof card !== "object") return null;

        var metadata = card.metadata || {};
        var category = String(card.card_category || metadata.card_category || "").trim().toLowerCase();
        var cardType = String(card.cf_card_type || metadata.cf_card_type || "").trim().toLowerCase();
        var templateName = String(metadata.template_name || metadata.template || metadata.template_id || metadata.templateId || "").trim();

        if (category === "craftmaster" ||
            cardType.indexOf("craftmaster") >= 0 ||
            templateName === "CRAFTMASTER-World" ||
            card.__cardPackage ||
            card.extra_json_blobs) {
            return card;
        }

        return null;
    },

    GetLoadedCardPackageForPackedAssets: function (card) {
        card = card || this.GetLoadedCardForPackedAssets();
        if (!card) return null;

        try {
            if (this.gCinter && typeof this.gCinter.GetCardPackage === "function") {
                var pkg = this.gCinter.GetCardPackage(card);
                if (pkg) return pkg;
            }
        } catch (_) { }

        try {
            if (this.gCinter && this.gCinter.controlCardIO && typeof this.gCinter.controlCardIO.GetCardPackage === "function") {
                var pkg2 = this.gCinter.controlCardIO.GetCardPackage(card);
                if (pkg2) return pkg2;
            }
        } catch (_) { }

        return card.__cardPackage || null;
    },

    ResolvePackedCardAssetURL: function (assetPath, card) {
        var path = String(assetPath || "").trim();
        if (!path) return "";

        var pkg = this.GetLoadedCardPackageForPackedAssets(card);
        if (!pkg) return "";

        var assetMap = pkg.assetMap || pkg.asset_map || pkg.assetsMap || {};
        var assetEntries = pkg.assetEntries || pkg.asset_entries || {};
        var candidates = [
            path,
            path.replace(/^\.?\//, ""),
            path.split("/").pop()
        ];

        function entryToURL(entry) {
            if (!entry) return "";
            if (typeof entry === "string") return entry;
            if (entry.dataUrl) return entry.dataUrl;
            if (entry.dataURL) return entry.dataURL;
            if (entry.url && String(entry.url).indexOf("data:") === 0) return entry.url;
            if (entry.src && String(entry.src).indexOf("data:") === 0) return entry.src;
            return "";
        }

        for (var i = 0; i < candidates.length; i++) {
            var key = candidates[i];
            if (!key) continue;
            var value = assetMap[key];
            var resolved = entryToURL(value);
            if (resolved) return resolved;
            resolved = entryToURL(assetEntries[key]);
            if (resolved) return resolved;
        }

        var assets = Array.isArray(pkg.assets) ? pkg.assets : [];
        for (var a = 0; a < assets.length; a++) {
            var asset = assets[a] || {};
            for (var c = 0; c < candidates.length; c++) {
                var candidate = candidates[c];
                if (!candidate) continue;
                if (asset.id === candidate || asset.path === candidate || asset.name === candidate) {
                    var assetURL = entryToURL(asset);
                    if (assetURL) return assetURL;
                }
            }
        }

        return "";
    },

    GetPackedCardArtworkURLs: function (card) {
        card = card || this.GetLoadedCardForPackedAssets();
        if (!card) return null;

        var urls = {
            thumbnail: this.ResolvePackedCardAssetURL("artwork/world_thumbnail.png", card),
            overworld: this.ResolvePackedCardAssetURL("artwork/overworld.png", card),
            nether: this.ResolvePackedCardAssetURL("artwork/nether.png", card),
            end: this.ResolvePackedCardAssetURL("artwork/end.png", card)
        };

        if (!urls.thumbnail) urls.thumbnail = this.ResolvePackedCardAssetURL("world_thumbnail.png", card);
        if (!urls.overworld) urls.overworld = this.ResolvePackedCardAssetURL("overworld.png", card);
        if (!urls.nether) urls.nether = this.ResolvePackedCardAssetURL("nether.png", card);
        if (!urls.end) urls.end = this.ResolvePackedCardAssetURL("end.png", card);

        if (urls.thumbnail || urls.overworld || urls.nether || urls.end) {
            return urls;
        }

        return null;
    },

    GetProgressArtworkURL: function (progressArtworkURL) {
        if (!progressArtworkURL) return "";
        if (typeof progressArtworkURL === "string") return String(progressArtworkURL || "").trim();
        if (typeof progressArtworkURL !== "object") return "";
        return String(progressArtworkURL.image_url || progressArtworkURL.imageURL || progressArtworkURL.progressURL || progressArtworkURL.progress_url || "").trim();
    },

    GetWorldNameForCardAssets: function (metadata, card) {
        metadata = metadata || (card && card.metadata) || (this.gCinter && this.gCinter.gCurrentControlCard ? this.gCinter.gCurrentControlCard.metadata : {}) || {};
        return String(metadata.craftmaster_world_name || metadata.world_name || metadata.current_world_name || this.currentWorldName || "").trim();
    },

    GetDimensionColorContoursURLFromWorldsJSON: function (worldName, dimension) {
        var world = this.FindWorldEntry(worldName, dimension);
        if (!world || !world.path) return "";
        return this.ResolveWorldAssetURL(world, "color_contours", "Color Contours.png");
    },

    GetDimensionThumbnailURLFromWorldsJSON: function (worldName, dimension) {
        var world = this.FindWorldEntry(worldName, dimension);
        if (!world || !world.path) return "";
        return this.ResolveWorldAssetURL(world, "thumbnail", "Thumbnail.png");
    },

    GetWorldThumbnailURLFromWorldsJSON: function (worldName) {
        var world = this.FindWorldEntry(worldName, "Overworld") || this.FindWorldEntry(worldName, this.currentDimension || "Overworld") || this.currentWorld;
        if (world) {
            var thumb = String(world.world_thumb || world.world_icon || world.world_thumbnail_uri || world.world_thumbnail || world.thumbnail_uri || world.thumbnail || "").trim();
            if (thumb) return this.BuildCraftMasterAssetURL(thumb);
        }
        return this.GetDimensionThumbnailURLFromWorldsJSON(worldName, "Overworld");
    },

    MakeImageAsset: function (key, role, url, variants) {
        variants = variants || {};
        var primaryURL = this.CacheBustURL(String(url || variants.full || variants.preview || variants.thumb || "").trim());
        variants = {
            full: this.CacheBustURL(variants.full || primaryURL || ""),
            preview: this.CacheBustURL(variants.preview || primaryURL || ""),
            thumb: this.CacheBustURL(variants.thumb || variants.preview || primaryURL || "")
        };
        return {
            key: key,
            id: key,
            name: key,
            path: key,
            type: "image",
            kind: "image",
            mime: "image/png",
            role: role,
            url: primaryURL,
            src: primaryURL,
            variants: variants
        };
    },

    GetPackedCardLayerAssets: function (card) {
        card = card || this.GetLoadedCardForPackedAssets();
        if (!card) return null;

        var thumbnail = this.ResolvePackedCardAssetURL("Thumbnail (artwork)", card) ||
            this.ResolvePackedCardAssetURL("artwork/world_thumbnail.png", card) ||
            this.ResolvePackedCardAssetURL("world_thumbnail.png", card);
        var end = this.ResolvePackedCardAssetURL("End Map(artwork)", card) ||
            this.ResolvePackedCardAssetURL("artwork/end.png", card) ||
            this.ResolvePackedCardAssetURL("end.png", card);
        var nether = this.ResolvePackedCardAssetURL("Nether Map(artwork)", card) ||
            this.ResolvePackedCardAssetURL("artwork/nether.png", card) ||
            this.ResolvePackedCardAssetURL("nether.png", card);
        var overworld = this.ResolvePackedCardAssetURL("Overworld Map(artwork)", card) ||
            this.ResolvePackedCardAssetURL("artwork/overworld.png", card) ||
            this.ResolvePackedCardAssetURL("overworld.png", card);

        if (!thumbnail && !end && !nether && !overworld) return null;

        return [
            this.MakeImageAsset("Thumbnail (artwork)", "thumbnail", thumbnail),
            this.MakeImageAsset("End Map(artwork)", "end", end),
            this.MakeImageAsset("Nether Map(artwork)", "nether", nether),
            this.MakeImageAsset("Overworld Map(artwork)", "overworld", overworld)
        ];
    },

    GetRenderAssetList: function (progressArtworkURL, metadata, card) {
        var currentDimKey = this.GetDimensionKey((metadata && (metadata.craftmaster_dimension || metadata.dimension || metadata.current_dimension)) || this.currentDimension || "Overworld");
        var progressURL = this.GetProgressArtworkURL(progressArtworkURL);
        var packedAssets = this.GetPackedCardLayerAssets(card);

        /*
        Progress rendering is an overlay/override path.

        Saved CraftMaster cards often have packed layer assets embedded in the
        card. Those assets are correct for normal rendering, but during an
        active map render they must not short-circuit the progress image. If a
        progress image exists, preserve every packed layer except the currently
        selected dimension and replace only that dimension's map layer.
        */
        if (packedAssets && packedAssets.length) {
            if (!progressURL) return packedAssets;

            var patchedAssets = [];
            for (var pa = 0; pa < packedAssets.length; pa++) {
                var asset = packedAssets[pa] || {};
                var role = String(asset.role || "").toLowerCase();
                var key = String(asset.key || asset.name || asset.id || "").toLowerCase();
                var shouldReplace =
                    (currentDimKey === "end" && (role === "end" || key.indexOf("end map") >= 0)) ||
                    (currentDimKey === "nether" && (role === "nether" || key.indexOf("nether map") >= 0)) ||
                    (currentDimKey !== "end" && currentDimKey !== "nether" && (role === "overworld" || key.indexOf("overworld map") >= 0));

                if (shouldReplace) {
                    var replacement = Object.assign({}, asset);
                    replacement.url = progressURL;
                    replacement.src = progressURL;
                    replacement.variants = Object.assign({}, asset.variants || {}, {
                        full: progressURL,
                        preview: progressURL,
                        thumb: progressURL
                    });
                    patchedAssets.push(replacement);
                } else {
                    patchedAssets.push(asset);
                }
            }
            return patchedAssets;
        }

        var worldName = this.GetWorldNameForCardAssets(metadata, card);
        if (!worldName) return [];

        var thumbURL = this.GetWorldThumbnailURLFromWorldsJSON(worldName);
        var endURL = this.GetDimensionColorContoursURLFromWorldsJSON(worldName, "End");
        var netherURL = this.GetDimensionColorContoursURLFromWorldsJSON(worldName, "Nether");
        var overworldURL = this.GetDimensionColorContoursURLFromWorldsJSON(worldName, "Overworld");

        if (progressURL) {
            if (currentDimKey === "end") endURL = progressURL;
            else if (currentDimKey === "nether") netherURL = progressURL;
            else overworldURL = progressURL;
        }

        var renderAssets = [];
        function addIfPresent(asset) {
            if (!asset) return;
            var url = String(asset.url || asset.src || (asset.variants && (asset.variants.full || asset.variants.preview || asset.variants.thumb)) || "").trim();
            if (url) renderAssets.push(asset);
        }

        addIfPresent(this.MakeImageAsset("Thumbnail (artwork)", "thumbnail", thumbURL, { full: thumbURL, preview: thumbURL, thumb: thumbURL }));
        var endThumb = this.GetDimensionThumbnailURLFromWorldsJSON(worldName, "End");
        addIfPresent(this.MakeImageAsset("End Map(artwork)", "end", endURL, {
            full: endURL,
            preview: endThumb,
            thumb: endThumb
        }));
        var netherThumb = this.GetDimensionThumbnailURLFromWorldsJSON(worldName, "Nether");
        addIfPresent(this.MakeImageAsset("Nether Map(artwork)", "nether", netherURL, {
            full: netherURL,
            preview: netherThumb,
            thumb: netherThumb
        }));
        var overworldThumb = this.GetDimensionThumbnailURLFromWorldsJSON(worldName, "Overworld");
        addIfPresent(this.MakeImageAsset("Overworld Map(artwork)", "overworld", overworldURL, {
            full: overworldURL,
            preview: overworldThumb,
            thumb: overworldThumb
        }));

        if (!renderAssets.length && worldName) {
            console.warn("[CRAFTMASTER-World] no installed map artwork for selected world; rendering template without map layers", {
                world: worldName,
                dimension: currentDimKey
            });
        }

        return renderAssets;
    },

    GetCardArtworkURLs: function (progressArtworkURL, metadata, card) {
        var assets = this.GetRenderAssetList(progressArtworkURL, metadata, card);
        var urls = {};
        for (var i = 0; i < assets.length; i++) {
            var asset = assets[i] || {};
            if (asset.key) urls[asset.key] = asset.url || asset.src || "";
        }
        return urls;
    },

    GetTemplateArtworkLayerSlotMap: function () {
        if (this._templateArtworkLayerSlotMap) return this._templateArtworkLayerSlotMap;

        var template = null;
        try {
            template = this.gCinter && this.gCinter.templateCache ? this.gCinter.templateCache[this.templateURL] : null;
        } catch (_) { }

        var layers = [];

        function isArtworkLayer(layer) {
            if (!layer) return false;
            var name = String(layer.name || "");
            return name.indexOf("Artwork-Framed") >= 0 || name.indexOf("(artwork)") >= 0;
        }

        function walk(layer) {
            if (!layer) return;
            if (isArtworkLayer(layer)) {
                layers.push(layer);
            }
            if (Array.isArray(layer.layers)) {
                for (var i = 0; i < layer.layers.length; i++) {
                    walk(layer.layers[i]);
                }
            }
        }

        var roots = template && Array.isArray(template.layers) ? template.layers : [];
        for (var r = 0; r < roots.length; r++) {
            walk(roots[r]);
        }

        layers.sort(function (a, b) {
            var at = Number(a.top || 0);
            var bt = Number(b.top || 0);
            if (Math.abs(at - bt) > 8) return at - bt;
            return Number(a.left || 0) - Number(b.left || 0);
        });

        var keys = ["thumbnail", "overworld", "nether", "end"];
        var map = {};
        for (var k = 0; k < layers.length && k < keys.length; k++) {
            var layer = layers[k];
            var id = String(layer.index !== undefined && layer.index !== null ? layer.index : "") ||
                [layer.name, layer.left, layer.top, layer.right, layer.bottom].join("|");
            map[id] = keys[k];
        }

        this._templateArtworkLayerSlotMap = map;
        return map;
    },

    GetCompositorLayerKeyForLayer: function (layer) {
        var name = String(layer && layer.name || "").toLowerCase();

        if (name.indexOf("thumbnail") >= 0 || name.indexOf("world icon") >= 0 || name.indexOf("world_icon") >= 0) return "thumbnail";
        if (name.indexOf("end map") >= 0 || name.indexOf("end") >= 0) return "end";
        if (name.indexOf("nether map") >= 0 || name.indexOf("nether") >= 0) return "nether";
        if (name.indexOf("overworld map") >= 0 || name.indexOf("overworld") >= 0) return "overworld";

        var slotMap = this.GetTemplateArtworkLayerSlotMap ? this.GetTemplateArtworkLayerSlotMap() : null;
        if (slotMap && layer) {
            var id = String(layer.index !== undefined && layer.index !== null ? layer.index : "") ||
                [layer.name, layer.left, layer.top, layer.right, layer.bottom].join("|");
            if (slotMap[id]) return slotMap[id];
        }

        return "";
    },

    LoadCardArtworkImages: function (payload, callback, metadata, card) {
        var self = this;

        metadata = metadata || (this.gCinter && this.gCinter.gCurrentControlCard ? this.gCinter.gCurrentControlCard.metadata : null) || {};
        card = card || (this.gCinter ? this.gCinter.gCurrentControlCard : null) || null;

        var assets = (payload && Array.isArray(payload.assets)) ? payload.assets.slice() : [];
        if (!assets.length && typeof this.GetRenderAssetList === "function") {
            /*
            Forge passes the World plugin an artwork payload object whose image_url
            may still be the generic/source artwork.  World cards are multi-layer
            templates, so the plugin must derive/load its layer assets from the
            selected world/dimension when the payload does not already contain an
            explicit asset list.
            */
            assets = this.GetRenderAssetList(payload || "", metadata, card) || [];
        }

        var assetMap = {};
        var assetURLMap = {};
        var pending = 0;

        function addAlias(key, image, url) {
            key = String(key || "").trim();
            if (!key) return;
            if (image) assetMap[key] = image;
            if (url) assetURLMap[key] = url;
        }

        function addRoleAliases(asset, image, url) {
            var role = String(asset && asset.role || "").trim().toLowerCase();
            if (!role) return;
            var aliases = [];
            if (role === "thumbnail" || role === "debugpreview") aliases = ["Thumbnail (artwork)", "Thumbnail(artwork)", "World Thumbnail (artwork)", "World Icon (artwork)"];
            else if (role === "overworld") aliases = ["Overworld Map(artwork)", "Overworld Map (artwork)", "Overworld(artwork)", "Overworld (artwork)"];
            else if (role === "nether") aliases = ["Nether Map(artwork)", "Nether Map (artwork)", "Nether(artwork)", "Nether (artwork)"];
            else if (role === "end") aliases = ["End Map(artwork)", "End Map (artwork)", "End(artwork)", "End (artwork)"];
            for (var ai = 0; ai < aliases.length; ai++) addAlias(aliases[ai], image, url);
        }

        function finish() {
            if (pending !== 0) return;

            self.cardAssetList = assets;
            self.cardAssetURLs = assetURLMap;
            self.cardAssetImages = assetMap;

            if (callback) callback(assetMap);
        }

        for (var i = 0; i < assets.length; i++) {
            (function (asset) {

                var key = asset.name || asset.key || asset.id || asset.path;
                var url = asset.url || asset.src || (asset.variants && (asset.variants.full || asset.variants.preview || asset.variants.thumb));

                if (!key || !url) return;

                addAlias(key, null, url);
                addAlias(asset.id, null, url);
                addAlias(asset.path, null, url);
                addRoleAliases(asset, null, url);

                pending++;

                self.compositor.LoadImageElement(url, function (image) {
                    if (image) {
                        addAlias(key, image, url);
                        addAlias(asset.id, image, url);
                        addAlias(asset.path, image, url);
                        addRoleAliases(asset, image, url);
                    } else {
                        console.warn("[CRAFTMASTER-World] map asset failed to load", { key: key, role: asset.role, url: url });
                    }
                    pending--;
                    finish();
                });

            })(assets[i]);
        }

        finish();
    },

    GetDimensionKey: function (dimension) {
        var dim = String(dimension || "Overworld").trim().toLowerCase();
        if (dim === "nether") return "nether";
        if (dim === "end") return "end";
        return "overworld";
    },

    GetDimensionLabel: function (dimension) {
        var key = this.GetDimensionKey(dimension);
        if (key === "nether") return "Nether";
        if (key === "end") return "End";
        return "Overworld";
    },

    GetDimensionShortLabel: function (dimension) {
        var key = this.GetDimensionKey(dimension);
        if (key === "nether") return "N";
        if (key === "end") return "E";
        return "O";
    },

    NormalizeWorldStorageName: function (world) {
        world = world || {};
        return String(world.folder_name || world.storage_name || world.name || "").trim();
    },

    NormalizeWorldDisplayName: function (world) {
        world = world || {};
        return String(world.display_name || world.world_display_name || world.title || world.name || world.folder_name || "").trim();
    },

    GetWorldIdentityKey: function (world) {
        return this.NormalizeWorldStorageName(world) || this.NormalizeWorldDisplayName(world);
    },

    FindWorldEntry: function (worldName, dimension) {
        var worlds = Array.isArray(this.worlds) ? this.worlds : [];
        var target = String(worldName || "").trim();
        var targetLower = target.toLowerCase();
        var targetDimension = this.GetDimensionLabel(dimension || "Overworld");

        for (var i = 0; i < worlds.length; i++) {
            var world = worlds[i] || {};
            var dim = this.GetDimensionLabel(world.dimension || "Overworld");
            if (dim !== targetDimension) continue;

            var storage = this.NormalizeWorldStorageName(world).toLowerCase();
            var display = this.NormalizeWorldDisplayName(world).toLowerCase();
            var name = String(world.name || "").trim().toLowerCase();
            if (targetLower === storage || targetLower === display || targetLower === name) {
                return world;
            }
        }

        return null;
    },

    GetWorldEntriesByStorageName: function () {
        var grouped = {};
        var worlds = Array.isArray(this.worlds) ? this.worlds : [];

        for (var i = 0; i < worlds.length; i++) {
            var world = worlds[i] || {};
            var key = this.GetWorldIdentityKey(world);
            if (!key) continue;
            if (!grouped[key]) {
                grouped[key] = {
                    key: key,
                    displayName: this.NormalizeWorldDisplayName(world) || key,
                    folderName: this.NormalizeWorldStorageName(world) || key,
                    format: String(world.format || ""),
                    timestamp: String(world.timestamp || ""),
                    thumbnail: String(world.world_thumb || world.world_icon || world.world_thumbnail_uri || world.world_thumbnail || world.thumbnail_uri || world.thumbnail || "") || this.GetDimensionThumbnailURL(this.NormalizeWorldStorageName(world) || world.name || "", "Overworld"),
                    dimensions: {}
                };
            }

            var dimKey = this.GetDimensionKey(world.dimension || "Overworld");
            grouped[key].dimensions[dimKey] = world;

            if (!grouped[key].thumbnail) {
                grouped[key].thumbnail = String(world.world_thumb || world.world_icon || world.world_thumbnail_uri || world.world_thumbnail || world.thumbnail_uri || world.thumbnail || "") || this.GetDimensionThumbnailURL(key, "Overworld");
            }

            var worldTimestamp = String(world.timestamp || "");
            if (worldTimestamp && (!grouped[key].timestamp || worldTimestamp > grouped[key].timestamp)) {
                grouped[key].timestamp = worldTimestamp;
            }
        }

        return grouped;
    },

    BuildCraftMasterAssetURL: function (relativePath) {
        var raw = String(relativePath || "").trim();
        if (!raw) return "";
        if (/^https?:\/\//i.test(raw) || raw.indexOf("data:") === 0 || raw.indexOf("blob:") === 0) return raw;

        // Keep query/cache-buster text as URL text, never as a filesystem segment.
        var query = "";
        var qIndex = raw.indexOf("?");
        if (qIndex >= 0) {
            query = raw.substring(qIndex);
            raw = raw.substring(0, qIndex);
        }

        var path = raw.replace(/\\/g, "/").replace(/^\/+/, "");

        if (path.indexOf("user?/") === 0) {
            return this.viewerServiceBase + "/user?/" + path.substring("user?/".length).split("/").map(encodeURIComponent).join("/") + query;
        }

        path = path.replace(/^CraftMaster\/Maps\//i, "");
        path = path.replace(/^user\?\/CraftMaster\/Maps\//i, "");

        if (path.indexOf("Assets/") === 0 || path.indexOf("Code/") === 0) {
            return this.viewerServiceBase + "/" + path.split("/").map(encodeURIComponent).join("/") + query;
        }

        return this.viewerServiceBase + "/user?/CraftMaster/Maps/" + path.split("/").map(encodeURIComponent).join("/") + query;
    },

    ResolveWorldAssetURL: function (world, role, fallbackImageName) {
        if (!world) return "";
        var roleKey = String(role || "").trim();
        var explicit = "";
        var exists = false;

        if (roleKey === "thumbnail") {
            explicit = String(world.thumbnail_uri || world.thumbnail || "").trim();
            exists = world.thumbnail_exists === true;
        } else if (roleKey === "world_map") {
            explicit = String(world.world_map_uri || world.world_map || "").trim();
            exists = world.world_map_exists === true || world.mapExists === true || world.mapExists === 1;
        } else if (roleKey === "color_contours") {
            explicit = String(world.color_contours_uri || world.color_contours || "").trim();
            exists = world.color_contours_exists === true;
        } else if (roleKey === "depth") {
            explicit = String(world.depth_uri || world.depth || "").trim();
            exists = world.depth_exists === true;
        }

        if (explicit) return this.BuildCraftMasterAssetURL(explicit);

        /*
        Worlds.json is the authoritative installed-world manifest.  If it says an
        optional map artifact is missing, do not invent a URL and let the browser
        hammer /user?/CraftMaster/Maps/... with repeated 404s.  Missing map
        layers are omitted from the Forge render payload so the template remains
        renderable and the UI can still show the missing-state labels.
        */
        if (exists !== true) return "";

        var path = String(world.path || "").trim();
        if (!path || !fallbackImageName) return "";

        /*
        The native CraftMaster map generator writes map artifacts with the
        world-name prefix inside each dimension folder:
          <world>/<dimension>/<world> Color Contours.png
          <world>/<dimension>/<world> World Map.png
          <world>/<dimension>/<world> Thumbnail.png
        Keep the plugin aligned with that producer contract.  Worlds.json tells
        us whether each artifact exists; this fallback only builds a URL after
        the corresponding *_exists flag is true, so missing dimensions still
        omit their map layers instead of hammering 404s.
        */
        return this.BuildMapPathURLWithPrefix(path, fallbackImageName || "");
    },

    GetMapFileStemFromPath: function (relativeMapPath) {
        var path = String(relativeMapPath || "").trim().replace(/\\/g, "/").replace(/^\/+/, "");
        if (!path) return "";
        var parts = path.split("/").filter(function (part) { return !!part; });
        return parts.length ? parts[0] : "";
    },

    BuildMapPathURL: function (relativeMapPath, imageName) {
        var path = String(relativeMapPath || "").trim();
        var image = String(imageName || "").trim();
        if (!path || !image) return "";
        path = path.replace(/\\/g, "/").replace(/^\/+/, "");
        if (path && path[path.length - 1] !== "/") path += "/";
        return this.BuildCraftMasterAssetURL(path + image);
    },

    BuildMapPathURLWithPrefix: function (relativeMapPath, imageName) {
        var image = String(imageName || "").trim();
        if (!image) return "";

        var stem = this.GetMapFileStemFromPath(relativeMapPath);
        if (stem && image.indexOf(stem + " ") !== 0) {
            image = stem + " " + image;
        }
        return this.BuildMapPathURL(relativeMapPath, image);
    },

    GetWorldMapPathForDimension: function (worldName, dimension) {
        var world = this.FindWorldEntry(worldName, dimension);
        return world ? String(world.path || "").trim() : "";
    },

    GetDimensionThumbnailURL: function (worldName, dimension) {
        var world = this.FindWorldEntry(worldName, dimension);
        if (!world || this.GetDimensionStatusForWorld(worldName, dimension) === "missing") {
            return this.GetDimensionPlaceholderURL(dimension);
        }

        // Worlds.json is the file/existence contract. A dimension may be marked
        // map_status="missing" because there is no region data yet, while the
        // frontend-facing placeholder/thumb/map files still exist and should be
        // used for the card slots. Do not hide valid files just because the
        // gameplay map status is missing.
        if (world.thumbnail_exists === true) {
            return this.ResolveWorldAssetURL(world, "thumbnail", "Thumbnail.png");
        }

        if (world.world_map_exists === true) {
            return this.ResolveWorldAssetURL(world, "world_map", "World Map.png");
        }

        return this.GetDimensionPlaceholderURL(dimension);
    },

    GetDimensionPreviewURL: function (worldName, dimension) {
        var world = this.FindWorldEntry(worldName, dimension);
        if (!world || this.GetDimensionStatusForWorld(worldName, dimension) === "missing") {
            return this.GetDimensionPlaceholderURL(dimension);
        }

        // Use generated slot assets whenever Worlds.json says they exist,
        // independent of map_status. This lets unopened/missing dimensions still
        // render their generated thumbnail/map placeholder inside the card.
        if (world.color_contours_exists === true) {
            return this.ResolveWorldAssetURL(world, "color_contours", "Color Contours.png");
        }

        if (world.world_map_exists === true) {
            return this.ResolveWorldAssetURL(world, "world_map", "World Map.png");
        }

        if (world.thumbnail_exists === true) {
            return this.ResolveWorldAssetURL(world, "thumbnail", "Thumbnail.png");
        }

        return this.GetDimensionPlaceholderURL(dimension);
    },

    GetDimensionStatusForWorld: function (worldName, dimension) {
        var world = this.FindWorldEntry(worldName, dimension);
        if (!world) return "missing";

        // Deterministic Worlds.json contract.  Prefer the explicit status field
        // when present; otherwise derive the display status only from explicit
        // Worlds.json boolean flags, never from URL probing or filename guesses.
        var rawStatus = String(world.map_status || "").trim();
        if (rawStatus === "up_to_date" || rawStatus === "dirty" || rawStatus === "missing") {
            return rawStatus;
        }

        if (world.map_dirty === true) return "dirty";
        if (world.map_missing === true) return "missing";
        if (world.color_contours_exists === true || world.world_map_exists === true ||
            world.thumbnail_exists === true || world.depth_exists === true || world.has_region_data === true) {
            return "up_to_date";
        }

        return "missing";
    },

    FormatStatusLabel: function (status) {
        status = String(status || "missing").trim();
        if (status === "up_to_date") return "Up to date";
        if (status === "dirty") return "Dirty";
        return "Missing";
    },

    GetDimensionPlaceholderURL: function (dimension) {
        var key = this.GetDimensionKey(dimension);
        return this.viewerServiceBase + "/Assets/Images/ArtworkPlaceHolder.png?dimension=" + encodeURIComponent(key);
    },


    EnsureDefaultMapSelectionForMetadata: function (metadata, workspace) {
        metadata = metadata || {};
        if (!Array.isArray(this.worlds) || !this.worlds.length) {
            console.error("[CRAFTMASTER-World][FATAL] no Worlds.json entries available for default map selection");
            throw new Error("[CRAFTMASTER-World][FATAL] no Worlds.json entries available");
        }
        var worldName = String(metadata.craftmaster_world_name || metadata.world_name || metadata.world || this.currentWorldName || "").trim();
        var dimension = String(metadata.craftmaster_dimension || metadata.dimension || this.currentDimension || "Overworld").trim() || "Overworld";
        var world = worldName ? this.FindWorldEntry(worldName, dimension) : null;
        if (!world) world = this.currentWorld || this.worlds[0];
        this.currentWorld = world;
        this.currentWorldName = this.NormalizeWorldStorageName(world) || String(world.name || "").trim();
        this.currentWorldDisplayName = this.NormalizeWorldDisplayName(world) || this.currentWorldName;
        this.currentDimension = this.GetDimensionLabel(world.dimension || dimension || "Overworld");
        this.currentPath = String(world.path || "").trim();
        this.ApplyMapSelectionToMetadata(metadata, this.currentWorldName, this.currentDimension, { forceTitle: true });
        return metadata;
    },

    PublishWorldPickerSources: function (workspace, metadata) {
        var sourceCinter = (workspace && workspace.gCinter) || this.gCinter || (typeof window !== "undefined" ? window.Cinter : null);
        if (!sourceCinter) return { worlds: [], dimensions: [] };
        sourceCinter.cinteruiSources = sourceCinter.cinteruiSources || {};
        var worldOptions = this.GetWorldOptions();
        var dimensionOptions = this.GetDimensionOptions(metadata || {});
        sourceCinter.cinteruiSources["CRAFTMASTER-World::world_picker"] = worldOptions.slice();
        sourceCinter.cinteruiSources.world_picker = worldOptions.slice();
        sourceCinter.cinteruiSources["CRAFTMASTER-World::dimension_picker"] = dimensionOptions.slice();
        sourceCinter.cinteruiSources.dimension_picker = dimensionOptions.slice();
        console.log("[CRAFTMASTER-World.CinterUI] published exact picker sources", { world_picker: worldOptions.length, dimension_picker: dimensionOptions.length, world: this.currentWorldName || "", dimension: this.currentDimension || "" });
        return { worlds: worldOptions, dimensions: dimensionOptions };
    },

    GetDimensionOptions: function (metadata) {
        metadata = metadata || {};
        var worldName = String(metadata.craftmaster_world_name || metadata.world_name || this.currentWorldName || "").trim();
        var dims = ["Overworld", "Nether", "End"];
        var options = [];

        for (var i = 0; i < dims.length; i++) {
            var dim = dims[i];
            var status = this.GetDimensionStatusForWorld(worldName, dim);
            options.push({
                value: dim,
                label: dim,
                thumbnail: this.GetDimensionThumbnailURL(worldName, dim),
                status: status,
                colorKey: this.GetDimensionKey(dim),
                info: this.FormatStatusLabel(status),
                layout: "entity"
            });
        }

        return options;
    },

    GetWorldOptions: function () {
        var grouped = this.GetWorldEntriesByStorageName();
        var keys = Object.keys(grouped);
        var options = [];

        for (var i = 0; i < keys.length; i++) {
            var item = grouped[keys[i]];
            var indicators = [];
            var dimensions = ["Overworld", "Nether", "End"];
            for (var d = 0; d < dimensions.length; d++) {
                var dim = dimensions[d];
                var status = this.GetDimensionStatusForWorld(item.key, dim);
                indicators.push({
                    dimension: this.GetDimensionLabel(dim),
                    shortLabel: this.GetDimensionShortLabel(dim),
                    status: status,
                    colorKey: this.GetDimensionKey(dim)
                });
            }

            options.push({
                value: item.key,
                label: item.displayName || item.key,
                thumbnail: item.thumbnail ? this.BuildCraftMasterAssetURL(item.thumbnail) : "",
                info: item.folderName && item.folderName !== item.displayName ? item.folderName : "",
                meta: item.format || "",
                folder_name: item.folderName,
                display_name: item.displayName,
                timestamp: item.timestamp,
                indicators: indicators,
                layout: "entity"
            });
        }

        options.sort(function (a, b) {
            var at = Date.parse(a.timestamp || "") || 0;
            var bt = Date.parse(b.timestamp || "") || 0;
            if (bt !== at) return bt - at;
            return String(a.label || "").localeCompare(String(b.label || ""));
        });

        return options;
    },

    ApplyMapSelectionToMetadata: function (metadata, worldName, dimension, options) {
        metadata = metadata || {};
        options = options || {};
        worldName = String(worldName || metadata.craftmaster_world_name || metadata.world_name || this.currentWorldName || "").trim();
        dimension = String(dimension || metadata.craftmaster_dimension || metadata.dimension || this.currentDimension || "Overworld").trim() || "Overworld";

        this.SetCurrentMap(worldName, dimension);

        var world = this.currentWorld || {};
        var selectedWorldName = this.NormalizeWorldStorageName(world) || String(world.name || worldName || "").trim();
        var selectedDisplayName = this.NormalizeWorldDisplayName(world) || selectedWorldName;
        var selectedDimension = String(world.dimension || dimension || "Overworld").trim() || "Overworld";
        var selectedPath = String(world.path || "").trim();
        var status = this.GetDimensionStatusForWorld(selectedWorldName, selectedDimension);

        metadata.craftmaster_world_name = selectedWorldName;
        metadata.world_name = selectedWorldName;
        metadata.current_world_name = selectedWorldName;
        metadata.world = selectedWorldName;
        metadata.craftmaster_display_name = selectedDisplayName;
        metadata.display_name = selectedDisplayName;
        metadata.folder_name = selectedWorldName;

        metadata.craftmaster_dimension = selectedDimension;
        metadata.dimension = selectedDimension;
        metadata.current_dimension = selectedDimension;

        metadata.craftmaster_path = selectedPath;
        metadata.map_path = selectedPath;
        metadata.craftmaster_format = String(world.format || metadata.craftmaster_format || "");
        metadata.craftmaster_world_timestamp = String(world.timestamp || "");
        metadata.craftmaster_map_timestamp = String(world.timestamp_map || "");
        metadata.craftmaster_map_status = status;
        metadata.craftmaster_map_status_label = this.FormatStatusLabel(status);
        metadata.craftmaster_map_exists = String(world.mapExists !== undefined ? world.mapExists : "");

        metadata.craftmaster_left = world.left !== undefined ? String(world.left) : "";
        metadata.craftmaster_top = world.top !== undefined ? String(world.top) : "";
        metadata.craftmaster_right = world.right !== undefined ? String(world.right) : "";
        metadata.craftmaster_bottom = world.bottom !== undefined ? String(world.bottom) : "";

        var currentTitle = String(metadata.card_title || metadata.title || metadata.prompt_text || metadata.prompt || "").trim();
        var shouldReplaceTitle = options.forceTitle === true || options.syncTitle === true || !currentTitle || currentTitle === "Name Plate Text Area" || currentTitle === "<world_name>";
        if (selectedDisplayName && shouldReplaceTitle) {
            // CraftMaster map cards use the selected world display name as both
            // the visible card title and the prompt/title field shown in Forge.
            // Keep every legacy/new alias in sync so changing the world updates
            // both rendered fields and both template metadata paths.
            metadata.card_title = selectedDisplayName;
            metadata.title = selectedDisplayName;
            metadata.prompt_text = selectedDisplayName;
            metadata.prompt = selectedDisplayName;
            metadata.title_text = selectedDisplayName;
            metadata.cardTitle = selectedDisplayName;
        }

        if (selectedWorldName && selectedDimension) {
            metadata.craftmaster_preview_uri = this.GetDimensionPreviewURL(selectedWorldName, selectedDimension);
            metadata.source_image_uri = metadata.craftmaster_preview_uri;
            metadata.craftmaster_world_map_uri = this.ResolveWorldAssetURL(world, "world_map", "World Map.png");
            metadata.craftmaster_color_contours_uri = this.ResolveWorldAssetURL(world, "color_contours", "Color Contours.png");
            metadata.craftmaster_depth_uri = this.ResolveWorldAssetURL(world, "depth", "Depth.png");
            metadata.craftmaster_thumbnail_uri = this.GetDimensionThumbnailURL(selectedWorldName, selectedDimension);
            metadata.craftmaster_world_thumbnail_uri = this.GetCurrentWorldThumbnailURL();
            metadata.craftmaster_mcworld_uri = this.GetWorldMCWorldURL(selectedWorldName);
        }

        return metadata;
    },

    FormatBounds: function (metadata) {
        metadata = metadata || {};
        var left = metadata.craftmaster_left;
        var top = metadata.craftmaster_top;
        var right = metadata.craftmaster_right;
        var bottom = metadata.craftmaster_bottom;
        if (left === undefined || left === "" || top === undefined || top === "" || right === undefined || right === "" || bottom === undefined || bottom === "") {
            return "";
        }
        return String(left) + ", " + String(top) + " → " + String(right) + ", " + String(bottom);
    },

    BuildInitializingCinterUI: function (metadata) {
        console.error("[CRAFTMASTER-World][FATAL] Legacy BuildInitializingCinterUI was called. Forge panels must come from PSD-generated CinterUI JSON.");
        throw new Error("[CRAFTMASTER-World][FATAL] Legacy BuildInitializingCinterUI was called");

        metadata = metadata || {};
        metadata.craftmaster_map_status_label = "Initializing";
        metadata.craftmaster_path = "";
        metadata.craftmaster_format = "";
        metadata.craftmaster_world_timestamp = "";
        metadata.craftmaster_map_timestamp = "";

        return {
            sources: {
                craftmaster_worlds: [],
                craftmaster_dimensions: []
            },
            panel: {
                replace: true,
                reverseSections: false,
                reverseControls: false,
                sections: [
                    {
                        id: "craftmaster-world-selection",
                        title: "CraftMaster World",
                        open: true,
                        controls: [
                            { id: "craftmaster_initializing", label: "Status", type: "display", readOnly: true, default: "Craftmaster initializing..." }
                        ]
                    },
                    {
                        id: "craftmaster-card",
                        title: "Card",
                        open: true,
                        controls: [
                            { id: "title", label: "Title", type: "text", bind: "card_title" },
                            { id: "template_name", label: "Template", type: "display", readOnly: true, bind: "template_name" }
                        ]
                    }
                ]
            }
        };
    },

    /*
    Builds the World-specific Forge panel schema from current disk state.

    The world menu mirrors Worlds.json and updates the preview immediately when a
    world/dimension is selected.  This disk-driven Forge UI is intentionally
    separate from Collection's payload-driven saved-card display.
    */
    BuildForgeCinterUI: function (metadata, workspace) {
        console.error("[CRAFTMASTER-World][FATAL] BuildForgeCinterUI was called. Forge must render PSD-generated CinterUI only.");
        throw new Error("[CRAFTMASTER-World][FATAL] BuildForgeCinterUI was called");
    },

    ApplyPanelChange: function (changeInfo, metadata, workspace) {
        if (!changeInfo || !metadata) return metadata;

        var fieldId = String(changeInfo.id || "").trim();
        var ctrl = changeInfo.ctrl || {};
        var sourceId = String(ctrl.source || changeInfo.source || "").trim();
        var value = changeInfo.value;

        // Exact PSD-generated control contract only:
        //   { id: "world",     type: "select", source: "world_picker" }
        //   { id: "dimension", type: "select", source: "dimension_picker" }
        if (fieldId === "world" && sourceId === "world_picker") {
            metadata = this.ApplyMapSelectionToMetadata(metadata, value, metadata.craftmaster_dimension || metadata.dimension || this.currentDimension || "Overworld", { forceTitle: true });
            this.PublishWorldPickerSources(workspace || null, metadata);
            this.RefreshForgeMapUI(workspace || null, metadata);
            this.ScheduleForgePanelRerender(workspace || null, metadata);
        } else if (fieldId === "dimension" && sourceId === "dimension_picker") {
            metadata = this.ApplyMapSelectionToMetadata(metadata, metadata.craftmaster_world_name || metadata.world_name || this.currentWorldName, value, { syncTitle: true });
            this.PublishWorldPickerSources(workspace || null, metadata);
            this.RefreshForgeMapUI(workspace || null, metadata);
        } else if (fieldId === "title") {
            metadata.card_title = String(value || "");
            metadata.title = String(value || "");
        }

        return metadata;
    },

    HasExplicitDimensionStatusData: function () {
        var worlds = Array.isArray(this.worlds) ? this.worlds : [];
        for (var i = 0; i < worlds.length; i++) {
            var world = worlds[i] || {};
            if (world.map_status !== undefined ||
                world.map_missing !== undefined ||
                world.has_region_data !== undefined ||
                world.color_contours_exists !== undefined ||
                world.world_map_exists !== undefined ||
                world.thumbnail_exists !== undefined) {
                return true;
            }
        }
        return false;
    },

    EnsureInitialized: function (callback, options) {
        options = options || {};

        var requiresStatusData = options.requireStatusData === true;
        var hasWorlds = !!(this.worlds && this.worlds.length);
        var hasStatusData = !requiresStatusData || this.HasExplicitDimensionStatusData();

        if (hasWorlds && hasStatusData && options.forceReload !== true) {
            this._initialized = true;
            if (callback) callback(true);
            return;
        }

        var self = this;
        this.Initialize(function () {
            var ok = !!(self.worlds && self.worlds.length);
            if (callback) callback(ok);
        }, options);
    },

    EnsureInitializedAsync: function (workspace, metadata) {
        var self = this;
        return new Promise(function (resolve) {
            self.EnsureInitialized(function (ok) {
                resolve(ok === true);
            }, { workspace: workspace || null, metadata: metadata || null });
        });
    },

    ScheduleForgePanelRerender: function (workspace, metadata) {
        if (!workspace || typeof workspace.renderPanelForCard !== "function") return;
        if (this._forgePanelRerenderTimer) {
            try { clearTimeout(this._forgePanelRerenderTimer); } catch (_) { }
        }
        var self = this;
        this._forgePanelRerenderTimer = setTimeout(function () {
            self._forgePanelRerenderTimer = null;
            try {
                var card = workspace.ensureDraftControlCard ? workspace.ensureDraftControlCard() : null;
                if (card) {
                    card.metadata = Object.assign(card.metadata || {}, metadata || {});
                    card.json_string = JSON.stringify(card.metadata || {});
                    workspace.renderPanelForCard(card);
                }
            } catch (e) {
                console.warn("[CRAFTMASTER-World] scheduled Forge panel rerender failed", e);
            }
        }, 0);
    },

    RefreshForgeMapUI: function (workspace, metadata) {
        var self = this;

        if (!workspace && window.Cinter && Cinter.gWorkspaces && Cinter.gWorkspaces.Forge) {
            workspace = Cinter.gWorkspaces.Forge;
        }

        if (!workspace) return;

        try {
            if (this._forgeRefreshTimer) {
                clearTimeout(this._forgeRefreshTimer);
            }
        } catch (_) { }

        this._forgeRefreshTimer = setTimeout(function () {
            self._forgeRefreshTimer = null;

            try {
                var card = workspace.ensureDraftControlCard ? workspace.ensureDraftControlCard() : null;
                if (card) {
                    card.metadata = self.ApplyMapSelectionToMetadata(
                        card.metadata || metadata || {},
                        (card.metadata && (card.metadata.craftmaster_world_name || card.metadata.world_name || card.metadata.current_world_name)) || self.currentWorldName,
                        (card.metadata && (card.metadata.craftmaster_dimension || card.metadata.dimension || card.metadata.current_dimension)) || self.currentDimension
                    );
                    card.json_string = JSON.stringify(card.metadata || {});
                }

                // Do not re-enter Forge panel rendering from inside the plugin.
                // Forge owns panel lifecycle; the plugin owns metadata and preview updates.
                if (workspace.controlCardDirty !== undefined) {
                    workspace.controlCardDirty = true;
                }

                if (workspace.UpdateGenViewers) {
                    workspace.UpdateGenViewers(function () {
                        if (workspace.controlCardDirty !== undefined) workspace.controlCardDirty = false;
                    });
                }
            } catch (e) {
                console.warn("[CRAFTMASTER-World] RefreshForgeMapUI failed", e);
            }
        }, 25);
    },

    BuildGenerateMapCommand: function (workspace) {
        if (!Array.isArray(this.worlds)) this.worlds = [];

        var card = workspace && workspace.gCinter ? workspace.gCinter.gCurrentControlCard : (this.gCinter ? this.gCinter.gCurrentControlCard : null);
        var metadata = card && card.metadata ? card.metadata : {};

        var requestedWorldName = String(
            metadata.craftmaster_world_name ||
            metadata.world_name ||
            metadata.current_world_name ||
            this.currentWorldName ||
            ""
        ).trim();

        var requestedDimension = String(
            metadata.craftmaster_dimension ||
            metadata.dimension ||
            metadata.current_dimension ||
            this.currentDimension ||
            "Overworld"
        ).trim() || "Overworld";

        if (requestedWorldName) {
            this.SetCurrentMap(requestedWorldName, requestedDimension);
        }

        if (!this.currentWorld && this.worlds.length) {
            this.currentWorld = this.worlds[0];
        }

        var worldName = this.currentWorld && this.currentWorld.name
            ? this.currentWorld.name
            : requestedWorldName || this.currentWorldName || "";

        var dimension = this.currentWorld && this.currentWorld.dimension
            ? this.currentWorld.dimension
            : requestedDimension || this.currentDimension || "Overworld";

        if (!worldName) {
            console.error("[CRAFTMASTER-World] No world selected for map render", {
                pluginWorlds: this.worlds,
                currentWorld: this.currentWorld,
                currentWorldName: this.currentWorldName
            });
            return "";
        }

        this.currentWorldName = worldName;
        this.currentDimension = dimension;

        if (card && card.metadata) {
            card.metadata = this.ApplyMapSelectionToMetadata(card.metadata, worldName, dimension);
            card.json_string = JSON.stringify(card.metadata || {});
        }

        return "/craftmaster?MCGenerateMap=" + encodeURIComponent(worldName + "," + dimension);
    },



    SanitizeAssetFileName: function (name) {
        var text = String(name || "World").trim();
        if (!text) text = "World";
        return text.replace(/[\\/:*?"<>|]+/g, "_").replace(/\s+/g, "_");
    },

    GetWorldMCWorldURL: function (worldName) {
        var name = String(worldName || this.currentWorldName || "").trim();
        if (!name) return "";

        // Bedrock export is produced from the overworld render and packaged next
        // to the overworld map folder as: <World> Bedrock Export Overworld.mcworld.
        return this.BuildCraftMasterAssetURL(
            name + "/Overworld/" + name + " Bedrock Export Overworld.mcworld"
        );
    },

    GuessAssetMime: function (name) {
        var lower = String(name || "").toLowerCase();
        if (/\.png$/i.test(lower)) return "image/png";
        if (/\.(jpg|jpeg)$/i.test(lower)) return "image/jpeg";
        if (/\.json$/i.test(lower)) return "application/json";
        if (/\.mcworld$/i.test(lower)) return "application/vnd.minecraft.mcworld";
        return "application/octet-stream";
    },

    MakeExternalCardAsset: function (path, role, url, name, metadata) {
        path = String(path || "").replace(/\\/g, "/").replace(/^\/+/, "");
        url = String(url || "").trim();
        name = String(name || path.split("/").pop() || "asset.bin");
        var mime = this.GuessAssetMime(name);
        return {
            id: path,
            key: path,
            path: path,
            name: name,
            mime: mime,
            kind: (mime.indexOf("image/") === 0 ? "image" : "file"),
            role: String(role || "craftmaster-asset"),
            type: (mime.indexOf("image/") === 0 ? "image" : "file"),
            url: url,
            src: url,
            required: false,
            optional: true,
            metadata: metadata || {}
        };
    },

    GetCardAssetsForSave: function (workspace, metadata, card) {
        metadata = metadata || (card && card.metadata) || {};
        var worldName = String(metadata.craftmaster_world_name || metadata.world_name || this.currentWorldName || "").trim();
        if (!worldName) return [];

        var safeWorldName = this.SanitizeAssetFileName(worldName);
        var assets = [];
        var seen = {};
        var self = this;

        function add(path, role, url, name, meta) {
            path = String(path || "").replace(/\\/g, "/").replace(/^\/+/, "");
            url = String(url || "").trim();
            if (!path || !url || seen[path]) return;
            seen[path] = true;
            assets.push(self.MakeExternalCardAsset(path, role, url, name, meta));
        }

        var thumbURL = String(metadata.craftmaster_world_thumbnail_uri || metadata.craftmaster_thumbnail_uri || this.GetCurrentWorldThumbnailURL() || "").trim();
        add("artwork/world_thumbnail.png", "debugPreview", thumbURL, "world_thumbnail.png", { world: worldName });

        var dims = ["Overworld", "Nether", "End"];
        var roleMap = { Overworld: "overworld", Nether: "nether", End: "end" };
        for (var i = 0; i < dims.length; i++) {
            var dim = dims[i];
            var world = this.FindWorldEntry(worldName, dim);
            var mapPath = world && world.path ? world.path : (worldName + "/" + dim + "/");
            var role = roleMap[dim] || dim.toLowerCase();
            var prefix = "craftmaster/" + role + "/";

            var colorContours = world ? this.ResolveWorldAssetURL(world, "color_contours", "Color Contours.png") : "";
            var worldMap = world ? this.ResolveWorldAssetURL(world, "world_map", "World Map.png") : "";
            var depth = world ? this.ResolveWorldAssetURL(world, "depth", "Depth.png") : "";
            var thumbnail = world ? this.ResolveWorldAssetURL(world, "thumbnail", "Thumbnail.png") : "";
            var poiJson = this.BuildCraftMasterAssetURL(mapPath + worldName + " POI " + dim + ".json") || this.BuildCraftMasterAssetURL(mapPath + "POI.json");
            var worldJson = this.BuildCraftMasterAssetURL(mapPath + worldName + " World " + dim + ".json") || this.BuildCraftMasterAssetURL(mapPath + "World.json");

            add("artwork/" + role + ".png", role, colorContours, role + ".png", { world: worldName, dimension: dim, sourceName: "Color Contours.png" });
            add(prefix + "world_map.png", "craftmasterMap", worldMap, "world_map.png", { world: worldName, dimension: dim, sourceName: "World Map.png" });
            add(prefix + "depth.png", "craftmasterDepthMap", depth, "depth.png", { world: worldName, dimension: dim, sourceName: "Depth.png" });
            add(prefix + "thumbnail.png", "debugPreview", thumbnail, "thumbnail.png", { world: worldName, dimension: dim, sourceName: "Thumbnail.png" });
            add(prefix + "poi.json", "craftmasterPoiJson", poiJson, "poi.json", { world: worldName, dimension: dim });
            add(prefix + "world.json", "craftmasterWorldJson", worldJson, "world.json", { world: worldName, dimension: dim });
        }

        add("craftmaster/worlds.json", "workflowManifest", this.viewerServiceBase + "/user?/CraftMaster/Worlds.json", "Worlds.json", { world: worldName });
        add("craftmaster/world.json", "craftmasterWorldJson", this.BuildCraftMasterAssetURL(worldName + "/World.json"), "World.json", { world: worldName });
        add("craftmaster/poi.json", "craftmasterPoiJson", this.BuildCraftMasterAssetURL(worldName + "/POI.json"), "POI.json", { world: worldName });

        var mcworldURL = String(metadata.craftmaster_mcworld_uri || this.GetWorldMCWorldURL(worldName) || "").trim();
        add("world/" + safeWorldName + ".mcworld", "craftmasterMcworld", mcworldURL, safeWorldName + ".mcworld", { world: worldName });

        return assets;
    },

    GetLayerIdentity: function (layer) {
        if (!layer) return "";
        var indexValue = layer.index !== undefined && layer.index !== null ? String(layer.index) : "";
        if (indexValue) return indexValue;
        return [layer.name, layer.left, layer.top, layer.right, layer.bottom].join("|");
    },

    GetRenderBindings: function (progressArtworkURL, metadata) {
        var card = this.gCinter && this.gCinter.gCurrentControlCard ? this.gCinter.gCurrentControlCard : null;
        return {
            metadata: metadata || (card && card.metadata) || {},
            assetList: this.cardAssetList || this.GetRenderAssetList(progressArtworkURL, metadata, card),
            assetMap: this.cardAssetImages || {},
            assetURLs: this.cardAssetURLs || {},
            artworkImages: this.cardArtworkImages || {}
        };
    },

    OnDeactivate: function () {
        try {
            if (this._forgeRefreshTimer) {
                clearTimeout(this._forgeRefreshTimer);
                this._forgeRefreshTimer = null;
            }
        } catch (_) { }
        try {
            this.artworkURL = "";
            this.templateURL = "";
            this._templateArtworkLayerSlotMap = null;
            this._loadedCardArtworkImages = null;
            this._cardArtworkImages = null;
            this._currentRenderBindings = null;
        } catch (_) { }
    },

    Load: function (scene, templateURL, artworkURL, callback) {
        var self = this;

        this.scene = scene;
        this.templateURL = templateURL;
        this.artworkURL = artworkURL;
        this._templateArtworkLayerSlotMap = null;

        /*
        🔥 CRITICAL FIX:
        ALWAYS RESOLVE STRING URL FOR COMPOSITOR
        */

        function resolvePrimaryURL(payload) {
            if (!payload) return "";

            // STRING → pass through
            if (typeof payload === "string") return payload;

            // OBJECT → resolve the selected CraftMaster map layer first.
            if (typeof payload === "object") {
                var metadata = self.gCinter && self.gCinter.gCurrentControlCard ? (self.gCinter.gCurrentControlCard.metadata || {}) : {};
                var selectedDim = self.GetDimensionKey((metadata && (metadata.craftmaster_dimension || metadata.dimension || metadata.current_dimension)) || self.currentDimension || "Overworld");
                var assets = Array.isArray(payload.assets) ? payload.assets.slice() : [];
                if (!assets.length && typeof self.GetRenderAssetList === "function") {
                    assets = self.GetRenderAssetList(payload, metadata, self.gCinter ? self.gCinter.gCurrentControlCard : null) || [];
                }

                var firstMap = "";
                for (var i = 0; i < assets.length; i++) {
                    var a = assets[i] || {};
                    var role = String(a.role || "").trim().toLowerCase();
                    var url = a.url || a.src || (a.variants && (a.variants.full || a.variants.preview || a.variants.thumb)) || "";
                    if (!url) continue;
                    if ((selectedDim === "overworld" && role === "overworld") ||
                        (selectedDim === "nether" && role === "nether") ||
                        (selectedDim === "end" && role === "end")) {
                        return url;
                    }
                    if (!firstMap && (role === "overworld" || role === "nether" || role === "end" || role === "thumbnail")) firstMap = url;
                }
                if (firstMap) return firstMap;

                // progress override after explicit map assets; generic image_url may
                // be the source/eagle artwork and must not beat map layers.
                if (payload.progressURL || payload.progress_url) return payload.progressURL || payload.progress_url;
                if (payload.image_url) return payload.image_url;
            }

            return "";
        }

        function finishWithArtwork(resolvedPayload) {

            var primaryArtworkURL = resolvePrimaryURL(resolvedPayload);

            console.log("[CraftmasterWorldPlugin.Load] resolved URL:", primaryArtworkURL);

            self.compositor.DownloadTemplate(self.gCinter, templateURL, primaryArtworkURL, function (artwork_image) {

                self.LoadCardArtworkImages(resolvedPayload, function () {
                    if (callback) callback(artwork_image);
                }, self.gCinter && self.gCinter.gCurrentControlCard ? self.gCinter.gCurrentControlCard.metadata : null, self.gCinter ? self.gCinter.gCurrentControlCard : null);

            });
        }

        finishWithArtwork(artworkURL);
    },

    PrepareSaveMetadata: function (workspace, saveData, card) {
        saveData = saveData || {};
        var metadata = saveData.metadata || (card && card.metadata) || {};
        var lockedTemplate = "CRAFTMASTER-World";

        metadata.template_name = lockedTemplate;
        metadata.template = lockedTemplate;
        metadata.template_id = lockedTemplate;
        metadata.templateId = lockedTemplate;
        metadata.card_category = "craftmaster";
        metadata.cf_card_type = "craftmaster-world";
        metadata.forge_session_mode = "craftmaster";
        metadata.forge_template_lock = lockedTemplate;
        metadata.allowed_template_family = "craftmaster";

        saveData.metadata = metadata;
        saveData.template_name = lockedTemplate;
        saveData.template = lockedTemplate;
        saveData.template_id = lockedTemplate;
        saveData.templateId = lockedTemplate;
        saveData.card_category = "craftmaster";
        saveData.cf_card_type = "craftmaster-world";
        saveData.save_intent = saveData.save_intent || metadata.save_intent || "new-card";

        if (card) {
            card.metadata = metadata;
            card.card_category = "craftmaster";
            card.cf_card_type = "craftmaster-world";
            card.forge_session_mode = "craftmaster";
            card.forge_template_lock = lockedTemplate;
            card.allowed_template_family = "craftmaster";
            try { card.json_string = JSON.stringify(metadata || {}); } catch (_) { }
        }

        return saveData;
    },

    HandleHostAction: function (actionId, context) {
        actionId = String(actionId || "").trim().toLowerCase();
        if (actionId !== "generate-prompt" && actionId !== "prompt-generate") return false;

        var workspace = context && context.workspace ? context.workspace : null;
        if (!workspace) {
            console.error("[CRAFTMASTER-World] Update All Maps action missing Forge workspace");
            return false;
        }

        if (!window.confirm("Update All Minecraft Maps?")) return false;
        return this.StartUpdateAllMaps(workspace);
    },

    StartUpdateAllMaps: function (workspace) {
        if (!workspace || typeof workspace.StartCraftMasterUpdateAll !== "function") {
            console.error("[CRAFTMASTER-World] Forge bulk map updater unavailable; cannot update all maps");
            return false;
        }

        console.info("[CRAFTMASTER-World] starting Update All Maps");
        return workspace.StartCraftMasterUpdateAll();
    },

    GetHostConfig: function () {
        var plugin = this;
        return {
            allowedCinterUISources: ["world_picker", "dimension_picker"],
            shouldUseCinterUISource: function (sourceId) {
                var source = String(sourceId || "").trim();
                return source === "world_picker" || source === "dimension_picker";
            },
            forgeUI: {
                sourceImagePanel: false,
                promptActions: true,
                promptPanel: {
                    mode: "title",
                    actions: true
                },
                panel: {
                    hideSourceImagePanel: true,
                    hidePromptActions: false,
                    promptTitleMode: true,
                    reverseControls: true,
                    filterGeneratedImageSections: false
                }
            },
            prepareCinterUI: function (metadata, workspace) {
                return plugin.EnsureInitializedAsync(workspace, metadata).then(function (ok) {
                    if (ok !== true) {
                        console.error("[CRAFTMASTER-World][FATAL] Worlds.json did not load; refusing to render stale/legacy World controls");
                        throw new Error("[CRAFTMASTER-World][FATAL] Worlds.json did not load");
                    }
                    if (typeof plugin.EnsureDefaultMapSelectionForMetadata !== "function") {
                        console.error("[CRAFTMASTER-World][FATAL] plugin missing EnsureDefaultMapSelectionForMetadata");
                        throw new Error("[CRAFTMASTER-World][FATAL] plugin missing EnsureDefaultMapSelectionForMetadata");
                    }
                    if (typeof plugin.PublishWorldPickerSources !== "function") {
                        console.error("[CRAFTMASTER-World][FATAL] plugin missing PublishWorldPickerSources");
                        throw new Error("[CRAFTMASTER-World][FATAL] plugin missing PublishWorldPickerSources");
                    }
                    plugin.EnsureDefaultMapSelectionForMetadata(metadata || {}, workspace || null);
                    var published = plugin.PublishWorldPickerSources(workspace || null, metadata || {});
                    if (!published || !published.worlds || !published.worlds.length) {
                        console.error("[CRAFTMASTER-World][FATAL] world_picker source is empty after Worlds.json load");
                        throw new Error("[CRAFTMASTER-World][FATAL] world_picker source is empty");
                    }
                    return true;
                });
            },

            onOperationComplete: function (workspace, payload, text, imageURL, op) {
                if (typeof plugin.RefreshWorldsJSONOnly !== "function") return false;
                plugin.RefreshWorldsJSONOnly(function () {
                    if (workspace && typeof workspace.UpdateGenViewers === "function") {
                        workspace.UpdateGenViewers();
                    }
                });
                return true;
            },
            refreshForCard: function (metadata, workspace, card) {
                return plugin.EnsureInitializedAsync(workspace || null, metadata || {}).then(function (ok) {
                    if (ok !== true) return false;
                    plugin.EnsureDefaultMapSelectionForMetadata(metadata || {}, workspace || null);
                    plugin.PublishWorldPickerSources(workspace || null, metadata || {});
                    return true;
                });
            },
            handleAction: plugin.HandleHostAction.bind(plugin),
            applyPanelChange: plugin.ApplyPanelChange.bind(plugin),
            prepareSaveMetadata: plugin.PrepareSaveMetadata.bind(plugin),
            getCardAssetsForSave: plugin.GetCardAssetsForSave.bind(plugin),
            cardAssetsForSave: plugin.GetCardAssetsForSave.bind(plugin),
            operations: {
                primary: {
                    id: "craftmaster-render-map",
                    label: "Render Map",
                    startCommand: function (workspace, form) {
                        var plugin =
                            (window.gCraftmasterWorldPlugin) ||
                            this;


                        if (!plugin) {
                            console.error("[CRAFTMASTER-World] plugin missing");
                            return "";
                        }

                        if (!plugin.worlds || !plugin.worlds.length) {
                            console.warn("[CRAFTMASTER-World] Worlds not loaded yet — initializing before render");

                            return plugin.EnsureInitializedAsync().then(function (ok) {
                                if (!ok) return "";
                                return plugin.BuildGenerateMapCommand(workspace);
                            });
                        }

                        return plugin.BuildGenerateMapCommand(workspace);
                    }.bind(this),
                    progress: {
                        mode: "single-image",
                        imageURL: function (workspace) {
                            var plugin = (window.gCraftmasterWorldPlugin) || this;
                            var card = workspace && workspace.gCinter ? workspace.gCinter.gCurrentControlCard : null;
                            var metadata = card && card.metadata ? card.metadata : {};
                            return plugin && typeof plugin.GetCurrentProgressMapArtworkURL === "function" ? plugin.GetCurrentProgressMapArtworkURL(metadata) : "";
                        }.bind(this),
                        statusCommand: function () {
                            return "/craftmaster?MCMapRenderStatus";
                        },
                        statusMode: "http",
                        statusTextFromPayload: function (workspace, payload) {
                            if (typeof payload === "string") return payload;
                            if (!payload) return "";
                            return payload.text || payload.status_text || payload.status || payload.state || "";
                        },
                        statusTextURLFromPayload: function (workspace, payload) {
                            if (!payload || typeof payload === "string" || !payload.map_state_url) return "";
                            return workspace.AbsoluteTemplateOperationURL(payload.map_state_url);
                        },
                        imageURLFromPayload: function (workspace, payload) {
                            if (!payload) return "";
                            var imageURL = payload.world_map_url || payload.color_contours_url || "";
                            if (!imageURL) return "";
                            return workspace.AbsoluteTemplateOperationURL(imageURL);
                        },
                        pollDelayMs: 1000,
                        requireStartTransition: true,
                        startupGraceMs: 4000,
                        statusLabel: "Rendering CraftMaster map",
                        onComplete: function (workspace) {
                            var plugin = (window.gCraftmasterWorldPlugin) || this;
                            if (!workspace || !plugin) return;

                            /*
                            Final handoff rule:
                            - Progress uses World Map.png.
                            - Final may use Color Contours.png, but ONLY after that image
                              has successfully decoded and is not blank/black.
                            - Until then, keep the last progress image visible.  Do not clear
                              Forge progress state before a safe final replacement exists.
                            */
                            var card = workspace.gCinter && workspace.gCinter.gCurrentControlCard ? workspace.gCinter.gCurrentControlCard : null;
                            var metadata = card && card.metadata ? card.metadata : {};
                            var finalCacheToken = Date.now();
                            plugin._assetCacheBust = finalCacheToken;

                            var selectedWorldName = metadata && (metadata.craftmaster_world_name || metadata.world_name || metadata.current_world_name);
                            var selectedDimension = metadata && (metadata.craftmaster_dimension || metadata.dimension || metadata.current_dimension);

                            function applyFinalMetadata() {
                                card = workspace.gCinter && workspace.gCinter.gCurrentControlCard ? workspace.gCinter.gCurrentControlCard : null;
                                if (!card) return;

                                card.metadata = plugin.ApplyMapSelectionToMetadata(
                                    card.metadata || {},
                                    selectedWorldName,
                                    selectedDimension
                                );
                                card.json_string = JSON.stringify(card.metadata || {});
                                card.save_intent = "new-card";
                                card.card_category = "CraftMaster";
                                card.cf_card_type = "craftmaster-world-card";
                                card.metadata.save_intent = "new-card";
                                card.metadata.card_category = "CraftMaster";
                                card.metadata.cf_card_type = "craftmaster-world-card";
                            }

                            function clearPluginImageCaches() {
                                plugin.cardAssetList = null;
                                plugin.cardAssetURLs = null;
                                plugin.cardAssetImages = null;
                                plugin.cardArtworkImages = null;
                            }

                            function renderAndSaveWithFinalImage() {
                                clearPluginImageCaches();
                                workspace.waitingForProgress = false;
                                workspace.isGenerating = false;
                                if (workspace.clearProgressPreview) workspace.clearProgressPreview();
                                workspace.UpdateGenViewers();
                            }

                            function renderAndSaveWithLastProgressImage(reason) {
                                console.warn("[CRAFTMASTER-World] keeping World Map progress image for final card; Color Contours not promoted:", reason);
                                clearPluginImageCaches();

                                /*
                                Forge's finishProgress has already set isGenerating=false before
                                calling onComplete. Turn progress rendering back on for this one
                                final render so GetRenderAssetList keeps replacing only the active
                                dimension layer with the last live World Map image.
                                */
                                workspace.waitingForProgress = true;
                                workspace.isGenerating = true;
                                workspace.UpdateGenViewers(function () {
                                    workspace.waitingForProgress = false;
                                    workspace.isGenerating = false;
                                });
                            }

                            function attemptFinalPromotion() {
                                applyFinalMetadata();

                                var latestMetadata = workspace.gCinter && workspace.gCinter.gCurrentControlCard ? (workspace.gCinter.gCurrentControlCard.metadata || {}) : {};
                                var finalURL = plugin.GetCurrentMapArtworkURL(latestMetadata);
                                finalURL = plugin.CacheBustURL(finalURL);

                                if (!finalURL || typeof plugin.ValidateRenderableImageURL !== "function") {
                                    renderAndSaveWithLastProgressImage("missing-final-url");
                                    return;
                                }

                                plugin.ValidateRenderableImageURL(finalURL, function (ok, reason) {
                                    if (ok) {
                                        renderAndSaveWithFinalImage();
                                    } else {
                                        renderAndSaveWithLastProgressImage(reason || "final-load-failed");
                                    }
                                });
                            }

                            if (typeof plugin.RefreshWorldsJSONOnly === "function") {
                                plugin.RefreshWorldsJSONOnly(function () {
                                    setTimeout(attemptFinalPromotion, 250);
                                }, { workspace: workspace, metadata: metadata });
                            } else {
                                setTimeout(attemptFinalPromotion, 250);
                            }
                        }.bind(this)
                    }
                }
            }
        };
    },


    GetCraftMasterCardCameraTarget: function (viewer, scene) {
        try {
            viewer = viewer || this.__cinter3DViewer || null;
            scene = scene || this.scene || (viewer && viewer.scene) || null;
            if (!scene || !window.BABYLON) return null;

            var meshes = [];
            try {
                if (viewer && typeof viewer.GetPrimaryCardPreviewMeshes === "function") {
                    meshes = viewer.GetPrimaryCardPreviewMeshes() || [];
                }
            } catch (_) { meshes = []; }

            if (!meshes.length && scene.meshes) {
                for (var i = 0; i < scene.meshes.length; i++) {
                    var mesh = scene.meshes[i];
                    if (!mesh || (mesh.isDisposed && mesh.isDisposed())) continue;
                    var name = String(mesh.name || "");
                    if (/craftmaster|character|map|player|skin|ground|minecraft/i.test(name)) continue;
                    if (/^carousel/i.test(name)) continue;
                    try {
                        if (typeof mesh.getTotalVertices === "function" && mesh.getTotalVertices() > 0) meshes.push(mesh);
                    } catch (_) { }
                }
            }

            var min = null;
            var max = null;
            for (var m = 0; m < meshes.length; m++) {
                var candidate = meshes[m];
                if (!candidate || !candidate.getBoundingInfo) continue;
                var bi = null;
                try { bi = candidate.getBoundingInfo(); } catch (_) { bi = null; }
                if (!bi || !bi.boundingBox) continue;
                var mn = bi.boundingBox.minimumWorld;
                var mx = bi.boundingBox.maximumWorld;
                if (!mn || !mx) continue;
                if (!min) {
                    min = mn.clone ? mn.clone() : new BABYLON.Vector3(mn.x || 0, mn.y || 0, mn.z || 0);
                    max = mx.clone ? mx.clone() : new BABYLON.Vector3(mx.x || 0, mx.y || 0, mx.z || 0);
                } else {
                    min = BABYLON.Vector3.Minimize(min, mn);
                    max = BABYLON.Vector3.Maximize(max, mx);
                }
            }

            if (!min || !max) return null;
            return min.add(max).scale(0.5);
        } catch (_) {
            return null;
        }
    },

    ApplyCraftMasterCardCameraFacing: function (reason) {
        try {
            var viewer = this.__cinter3DViewer || this.currentViewer || this.viewer || null;
            var scene = this.scene || (viewer && viewer.scene) || null;
            var camera = (viewer && viewer.camera) || (scene && scene.activeCamera) || null;
            if (!camera || !window.BABYLON) return false;

            /*
            CraftMaster cards need the opposite side of the normal card camera,
            but the pivot must stay on the real card, not the map plane.
            Reset the viewer camera, explicitly restore the card target from the
            base Card.gltf meshes, then swing the camera alpha by PI.
            */
            if (viewer && typeof viewer.ResetCameraToDefault === "function") {
                try { viewer.ResetCameraToDefault("CRAFTMASTER-World facing base " + String(reason || "card")); } catch (_) { }
            }

            var baseAlpha = camera.alpha;
            try {
                if (viewer && viewer._defaultCameraState && viewer._defaultCameraState.alpha !== undefined) {
                    baseAlpha = viewer._defaultCameraState.alpha;
                }
            } catch (_) { }

            var cardTarget = this.GetCraftMasterCardCameraTarget(viewer, scene);
            if (cardTarget) {
                camera.target = cardTarget.clone ? cardTarget.clone() : new BABYLON.Vector3(cardTarget.x || 0, cardTarget.y || 0, cardTarget.z || 0);
            }

            if (camera.alpha !== undefined) camera.alpha = Number(baseAlpha || 0) + Math.PI;
            try { if (scene && typeof scene.render === "function") scene.render(); } catch (_) { }
            return true;
        } catch (e) {
            console.warn("[CRAFTMASTER-World] ApplyCraftMasterCardCameraFacing failed", reason || "", e);
            return false;
        }
    },

    Render: function (viewerMode, artwork_image, renderBindings, callback) {
        var self = this;

        if (typeof renderBindings === "function" && callback === undefined) {
            callback = renderBindings;
            renderBindings = null;
        }

        if (String(viewerMode || "card").toLowerCase() === "card") {
            this.ApplyCraftMasterCardCameraFacing("render-card");
        }

        if (!artwork_image) {
            var fallbackURL = this.GetCurrentMapArtworkURL() || this.GetDimensionPlaceholderURL(this.currentDimension || "Overworld");
            this.compositor.DownloadTemplate(this.gCinter, this.templateURL, fallbackURL, function (loadedArtwork) {
                self.Render(viewerMode, loadedArtwork, renderBindings, callback);
            });
            return;
        }

        if (viewerMode == "card") {
            var metadata = (self.gCinter && self.gCinter.gCurrentControlCard && self.gCinter.gCurrentControlCard.metadata) ? self.gCinter.gCurrentControlCard.metadata : {};
            var bindings = renderBindings || self.GetRenderBindings(self.artworkURL || "", metadata);
            self.compositor.DrawCardToTexture(self.scene, 0, self.templateURL, artwork_image, bindings);
        } else if (viewerMode == "artwork") {
            var imageWidth = Number(artwork_image.naturalWidth || artwork_image.width || 1);
            var imageHeight = Number(artwork_image.naturalHeight || artwork_image.height || 1);
            if (!isFinite(imageWidth) || imageWidth <= 0) imageWidth = 1;
            if (!isFinite(imageHeight) || imageHeight <= 0) imageHeight = 1;

            if (self.scene && self.scene.meshes && self.scene.meshes.length > 0) {
                const firstMesh = self.scene.meshes[0];
                firstMesh.scaling.x = -3.5 / 2.5;
                firstMesh.scaling.y = imageHeight / imageWidth;
                firstMesh.scaling.z = 1;
            }

            self.compositor.DrawImageToTexture(self.scene, 0, artwork_image, {
                width: imageWidth,
                height: imageHeight,
                fit: "stretch",
                background: "black"
            });
        }
        self.compositor.GetComposite("image/jpeg").then(
            (jpeg_data) => {
                if (callback) callback(jpeg_data);
            },
            (error) => {
                console.error("GetComposite error:", error);
                if (callback) callback(null); // or: callback(undefined)
            }
        );
    },
    HandleHover(pickinfo) {
        if (!this.currentWorld) {
            return [0, 0, 0]
        }
        if (!this.currentWorldDepth || !this.currentWorldDepth.length) {
            return [0, 0, 0]
        }
        if (pickinfo) {
            var coords = pickinfo.getTextureCoordinates();
            var x = Math.round(coords.x * (this.currentWorld.right - this.currentWorld.left))
            var y = Math.round(coords.y * (this.currentWorld.bottom - this.currentWorld.top))
            var mapX = this.currentWorld.left + x
            var mapZ = this.currentWorld.top + y

            const index = (y * (this.currentWorld.right - this.currentWorld.left) + x) * 4;
            if (index < 0 || index >= this.currentWorldDepth.length) {
                return [mapX, 0, mapZ]
            }
            var mapY = this.currentWorldDepth[index];
            // console.log(`Height at (${scene.pointerX}, ${scene.pointerY}): ${mapY}`);
            if (this.debugHover === true) console.log("Hover: " + mapX + "," + mapY + "," + mapZ);
        }

    },
    HandleClick(pickinfo) {
        if (!this.currentWorld) {
            return [0, 0, 0]
        }
        if (!this.currentWorldDepth || !this.currentWorldDepth.length) {
            return [0, 0, 0]
        }

        if (pickinfo) {
            var coords = pickinfo.getTextureCoordinates();
            var x = Math.round(coords.x * (this.currentWorld.right - this.currentWorld.left))
            var y = Math.round(coords.y * (this.currentWorld.bottom - this.currentWorld.top))
            var mapX = this.currentWorld.left + x
            var mapZ = this.currentWorld.top + y

            const index = (y * (this.currentWorld.right - this.currentWorld.left) + x) * 4;
            if (index < 0 || index >= this.currentWorldDepth.length) {
                return [mapX, 0, mapZ]
            }
            var mapY = this.currentWorldDepth[index];
            // console.log(`Height at (${scene.pointerX}, ${scene.pointerY}): ${mapY}`);
            console.log("Click: " + mapX + "," + mapY + "," + mapZ);
            var command = "tp @p " + mapX + " " + mapY + " " + mapZ;
            this.copyTextToClipboard(command)
        }

    },
    fallbackCopyTextToClipboard: function (text) {
        const textArea = document.createElement("textarea");
        textArea.value = text;
        // Position the textarea off-screen to avoid disrupting the user interface
        textArea.style.position = "absolute";
        textArea.style.left = "-9999px";
        document.body.appendChild(textArea);
        textArea.focus();
        textArea.select();

        try {
            const successful = document.execCommand('copy');
            const msg = successful ? 'successful' : 'unsuccessful';
            console.log('Fallback: Copying text command was ' + msg);
        } catch (err) {
            console.error('Fallback: Oops, unable to copy', err);
        }

        document.body.removeChild(textArea);
    },

    copyTextToClipboard: function (text) {
        if (navigator.clipboard && navigator.clipboard.writeText) {
            // Attempt to use the modern Clipboard API
            navigator.clipboard.writeText(text)
                .then(() => {
                    console.log('Text successfully copied to clipboard');
                })
                .catch(err => {
                    // This catch block handles cases where the user denies permission
                    console.error('Failed to copy text: ', err);
                });
        } else {
            // Fallback for older browsers (or non-secure contexts, though API is preferred)
            console.warn('Clipboard API not supported, falling back to execCommand');
            this.fallbackCopyTextToClipboard(text);
        }
    },

    SetClickCallback: function (callback) {
        this.clickCallback = callback
    },
    SetHoverCallback: function (callback) {
        this.hoverCallback = callback
    },
    HandlePointerEvent: function (pointerInfo) {

    }
}
window.gCraftmasterWorldPlugin =
    window.gCraftmasterWorldPlugin || new CraftmasterWorldPlugin(Cinter);

Cinter.RegisterCinterForgePlugin("CRAFTMASTER-World", window.gCraftmasterWorldPlugin);


/* Register CraftMaster World session contract with Cinter. */
(function (global) {
    function register() {
        var cinter = global.Cinter;
        if (!cinter || typeof cinter.RegisterForgeSessionType !== "function") return false;
        cinter.RegisterForgeSessionType({
            id: "craftmaster-world",
            defaultTemplate: "CRAFTMASTER-World",
            templatePrefixes: ["CRAFTMASTER-World"],
            textTokens: ["craftmaster-world", "craftmaster map", "world map", "map", "world"],
            prepareCard: function (card) {
                card.metadata = card.metadata || {};
                card.card_category = "craftmaster";
                card.cf_card_type = "craftmaster-world";
                card.metadata.card_category = "craftmaster";
                card.metadata.cf_card_type = "craftmaster-world";
                return card;
            },
            preparePlugin: function (plugin, workspace, card) {
                return new Promise(function (resolve) {
                    if (!plugin || typeof plugin.Initialize !== "function") return resolve();
                    var done = false;
                    function finish() { if (done) return; done = true; resolve(); }
                    try {
                        plugin.Initialize(function () { finish(); }, { workspace: workspace, metadata: card && card.metadata ? card.metadata : {} });
                        setTimeout(finish, 5000);
                    } catch (e) {
                        console.warn("[CRAFTMASTER-World] preparePlugin failed", e);
                        finish();
                    }
                });
            }
        });
        return true;
    }
    if (!register()) setTimeout(register, 0);
})(typeof window !== "undefined" ? window : this);
