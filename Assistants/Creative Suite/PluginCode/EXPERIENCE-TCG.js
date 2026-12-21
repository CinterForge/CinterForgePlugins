/*
EXPERIENCE-TCG.js
-----------------
Experience / TCG template host plugin.

Purpose:
- A user picks or hands off a SRCI source-image card.
- This plugin creates an Experience card that displays/configures that image.
- The SRCI card itself is embedded into the Experience card bundle as a source
  card asset so it can be pulled back out later.

The plugin stays small and generic. Forge owns workspace/session/render/save flow;
this plugin owns Experience-card metadata normalization and bundled source-card
assets.
*/
(function () {
    var global = (function () { return this; }).call();
    global.ExperienceTCGPlugin = global.ExperienceTCGPlugin || {};
})();

ExperienceTCGPlugin = ExperienceTCGPlugin || function () { };

ExperienceTCGPlugin = function (cinter) {
    this.gCinter = cinter;
    this.compositor = new CinterCompositor(cinter);
    this.compositor.initialize("ExperienceTCGPlugin");
    this.scene = null;
    this.templateURL = "";
    this.artworkURL = "";
};

ExperienceTCGPlugin.prototype = {
    constructor: ExperienceTCGPlugin,

    // Experience-specific stage interactions belong to this registered plugin,
    // not the generic Forge workspace.
    AttachStage: function (workspace, frame) {
        this.DetachStage(workspace);
        var plugin = this;
        var switchButton = document.querySelector('[data-gen-toolbar] button[name="Swap Views"]');
        this._stageFrame = frame;
        this._stageSwitchButton = switchButton;
        this._stageSwitchHandler = function (event) {
            if (!frame.isConnected) return;
            event.preventDefault();
            event.stopImmediatePropagation();
            var currentURL = new URL(frame.src, window.location.href);
            var showingSources = currentURL.pathname.replace(/\/$/, "").endsWith("/sources");
            frame.src = showingSources ? "/creative-suite/" : "/creative-suite/sources";
        };
        this._stageMessageHandler = function (event) {
            if (event.source !== frame.contentWindow || event.origin !== window.location.origin) return;
            if (!event.data || event.data.type !== "cinterforge:creative-suite:add-asset") return;
            workspace.HandleCreativeSuiteMessage(event);
        };
        if (switchButton) switchButton.addEventListener("click", this._stageSwitchHandler, true);
        window.addEventListener("message", this._stageMessageHandler);
    },

    DetachStage: function () {
        if (this._stageSwitchButton && this._stageSwitchHandler) {
            this._stageSwitchButton.removeEventListener("click", this._stageSwitchHandler, true);
        }
        if (this._stageMessageHandler) window.removeEventListener("message", this._stageMessageHandler);
        this._stageFrame = null;
        this._stageSwitchButton = null;
        this._stageSwitchHandler = null;
        this._stageMessageHandler = null;
    },

    GetHostConfig: function () {
        var plugin = this;
        return {
            identityContract: {
                cf_card_type: "experience-tcg",
                uci_type_code: "EXPC",
                card_category: "TCG",
                card_section: "TCG",
                card_folder: "EXPC",
                kind: "experience-tcg"
            },
            fieldContract: {
                mainTextRole: "title",
                commitTextField: function (kind, value, metadata) {
                    var text = value == null ? "" : String(value);
                    if (kind === "title") {
                        metadata.title = text;
                        metadata.card_title = text;
                    } else if (kind === "prompt") {
                        metadata.prompt = text;
                        metadata.prompt_text = text;
                        metadata.description = text;
                    } else if (kind === "avoid") {
                        metadata.avoid_prompt = text;
                        metadata.avoid_text = text;
                    }
                    return metadata;
                }
            },
            forgeUI: {
                stylesheet: "forge-ui.css",
                stage: (typeof window !== "undefined" && window.CINTERFORGE_DESKTOP_HOST === true)
                    ? { mode: "canvas" }
                    : {
                        mode: "iframe",
                        startCommand: "/creative-suite/start",
                        url: "http://127.0.0.1:8090/",
                        title: "CinterForge Creative Suite"
                    },
                // Experience cards author a real source image card.  Do not hide
                // that panel the way AICTRL hides generation/input plumbing.
                sourceImagePanel: true,
                promptActions: false,
                promptPanel: {
                    mode: "title",
                    actions: false
                },
                panel: {
                    hideSourceImagePanel: false,
                    hidePromptActions: true,
                    promptTitleMode: true,
                    reverseOrder: true,
                    reverseControls: true,
                    filterGeneratedImageSections: true
                }
            },
            prepareCinterUI: function (metadata, workspace, card) {
                plugin.PrepareCardMetadata(workspace || null, metadata || {}, card || null);
                return Promise.resolve(true);
            },
            refreshForCard: function (metadata, workspace, card) {
                // Rebind the portable source identity before preparing the loaded card.
                // A prior editing session's source card must never be reused.
                if (card && metadata && (metadata.source_image_uci || metadata.source_uci || metadata.source_card_uci)) {
                    plugin.RestoreSourceCardReference(workspace || null, card);
                }
                plugin.PrepareCardMetadata(workspace || null, metadata || {}, card || null);
                return Promise.resolve(true);
            },
            applyPanelChange: plugin.ApplyPanelChange.bind(plugin),
            prepareSaveMetadata: plugin.PrepareSaveMetadata.bind(plugin),
            getCardAssetsForSave: plugin.GetCardAssetsForSave.bind(plugin),
            cardAssetsForSave: plugin.GetCardAssetsForSave.bind(plugin),
            operations: {}
        };
    },

    clean: function (value) {
        return String(value === undefined || value === null ? "" : value).trim();
    },

    canonicalId: function (id) {
        return this.clean(id).toLowerCase().replace(/-/g, "_").replace(/\s+/g, "_");
    },

    firstNonEmpty: function () {
        for (var i = 0; i < arguments.length; i++) {
            var v = this.clean(arguments[i]);
            if (v) return v;
        }
        return "";
    },

    blobToDataURL: function (blob) {
        return new Promise(function (resolve) {
            if (!(blob instanceof Blob)) { resolve(""); return; }
            try {
                var reader = new FileReader();
                reader.onload = function () { resolve(String(reader.result || "")); };
                reader.onerror = function () { resolve(""); };
                reader.readAsDataURL(blob);
            } catch (_) {
                resolve("");
            }
        });
    },

    GetCurrentCard: function (workspace) {
        try {
            if (workspace && typeof workspace.ensureDraftControlCard === "function") return workspace.ensureDraftControlCard();
        } catch (_) { }
        return (workspace && workspace.gCinter && workspace.gCinter.gCurrentControlCard) ||
            (this.gCinter && this.gCinter.gCurrentControlCard) ||
            (window.Cinter && window.Cinter.gCurrentControlCard) ||
            null;
    },

    GetMetadata: function (card) {
        if (!card) return {};
        if (!card.metadata || typeof card.metadata !== "object") card.metadata = {};
        return card.metadata;
    },

    GetCardUCIString: function (card) {
        var metadata = card && card.metadata ? card.metadata : {};
        var uci = this.firstNonEmpty(
            card && card.uci,
            card && card.card_uci,
            card && card.uci_string,
            metadata.uci,
            metadata.card_uci,
            metadata.uci_string
        );
        if (uci) return uci;
        try {
            if (card && card.uciObject && typeof card.uciObject.getCardUCIString === "function") {
                return this.clean(card.uciObject.getCardUCIString());
            }
        } catch (_) { }
        return "";
    },

    LooksLikeSRCICard: function (card) {
        if (!card) return false;
        var metadata = card.metadata || {};
        var joined = [
            card.cf_card_type, card.kind, card.card_category, card.card_section, card.uci_type_code,
            metadata.cf_card_type, metadata.kind, metadata.card_category, metadata.card_section, metadata.uci_type_code,
            this.GetCardUCIString(card)
        ].join(" ").toLowerCase();
        return joined.indexOf("srci") >= 0 ||
            joined.indexOf("source-image") >= 0 ||
            joined.indexOf("source image") >= 0 ||
            joined.indexOf("src-image") >= 0;
    },

    // Reconstruct the selected source card from portable UCI metadata on reload.
    // Never borrow a source card from the previous editing session.
    RestoreSourceCardReference: function (workspace, card) {
        if (!card || !card.metadata) return null;
        var metadata = card.metadata;
        var sourceUCI = this.firstNonEmpty(metadata.source_image_uci, metadata.source_uci, metadata.source_card_uci);
        if (!sourceUCI) return null;
        var existing = card.source_image_card;
        if (existing && this.GetCardUCIString(existing) === sourceUCI) return existing;
        if (typeof UCI !== "function") throw new Error("UCI resolver unavailable for Experience source card");
        var serviceBase = workspace && workspace.viewerServiceBase;
        var cardURL = new UCI(sourceUCI).getURL(serviceBase);
        if (!cardURL) throw new Error("Cannot resolve saved Experience source UCI: " + sourceUCI);
        var restored = {
            uci: sourceUCI,
            card_uci: sourceUCI,
            metadata: { uci: sourceUCI, uci_type_code: "SRCI" },
            card_url: cardURL,
            url: cardURL
        };
        card.source_image_card = restored;
        return restored;
    },

    GetSourceImageCard: function (workspace, card) {
        card = card || this.GetCurrentCard(workspace);
        var metadata = card && card.metadata ? card.metadata : {};

        if (card && metadata && (metadata.source_image_uci || metadata.source_uci || metadata.source_card_uci)) {
            return this.RestoreSourceCardReference(workspace, card);
        }

        var candidates = [
            card && card.source_image_card,
            card && card.sourceImageCard,
            card && card.source_card,
            card && card.sourceCard,
            card && card.src_card,
            card && card.srcCard,
            metadata.source_image_card,
            metadata.sourceImageCard,
            metadata.source_card,
            metadata.sourceCard,
            metadata.src_card,
            metadata.srcCard,
        ];

        for (var i = 0; i < candidates.length; i++) {
            if (candidates[i] && typeof candidates[i] === "object") return candidates[i];
        }

        // When Collection hands off a SRCI card directly, the current/draft card is
        // the source image card. Treat it as source material before this plugin
        // rewrites metadata to Experience/TCG during save.
        if (this.LooksLikeSRCICard(card)) return card;
        return null;
    },

    GetSourceCardBlob: function (sourceCard) {
        if (!sourceCard) return null;
        return (sourceCard.file instanceof Blob ? sourceCard.file : null) ||
            (sourceCard.blob instanceof Blob ? sourceCard.blob : null) ||
            (sourceCard.card_blob instanceof Blob ? sourceCard.card_blob : null) ||
            (sourceCard.cardBlob instanceof Blob ? sourceCard.cardBlob : null) ||
            (sourceCard.jpeg instanceof Blob ? sourceCard.jpeg : null) ||
            (sourceCard.image_blob instanceof Blob ? sourceCard.image_blob : null) ||
            (sourceCard.imageBlob instanceof Blob ? sourceCard.imageBlob : null) ||
            null;
    },

    GetSourceCardURL: function (sourceCard) {
        if (!sourceCard) return "";
        var metadata = sourceCard.metadata || {};
        return this.firstNonEmpty(
            sourceCard.card_url, sourceCard.cardUrl, sourceCard.url, sourceCard.src,
            sourceCard.dataUrl, sourceCard.dataURL,
            metadata.card_url, metadata.cardUrl, metadata.url, metadata.src
        );
    },

    GetSourceArtworkBlob: function (sourceCard, card) {
        if (sourceCard && sourceCard.art_original instanceof Blob) return sourceCard.art_original;
        if (sourceCard && sourceCard.artwork instanceof Blob) return sourceCard.artwork;
        if (card && card.source_image instanceof Blob) return card.source_image;
        if (card && card.source_art_original instanceof Blob) return card.source_art_original;
        if (card && card.art_original instanceof Blob && this.LooksLikeSRCICard(card)) return card.art_original;
        return null;
    },

    GetEmbeddedSourceArtworkURL: function (card) {
        if (!card || typeof card !== "object") return "";
        var extra = card.extra_json_blobs || {};
        var assets = Array.isArray(extra.assets) ? extra.assets :
            (Array.isArray(extra.asset_list) ? extra.asset_list : []);

        for (var i = 0; i < assets.length; i++) {
            var asset = assets[i] || {};
            var identity = [
                asset.role, asset.id, asset.key, asset.path, asset.name,
                asset.display_name, asset.category, asset.source_card_type
            ].join(" ").toLowerCase();
            var isSourceArtwork =
                identity.indexOf("experiencesourceimageartwork") >= 0 ||
                identity.indexOf("source image artwork") >= 0 ||
                identity.indexOf("source-image-artwork") >= 0 ||
                identity.indexOf("source/image") >= 0;
            if (!isSourceArtwork) continue;

            var url = this.firstNonEmpty(
                asset.dataUrl, asset.dataURL, asset.url, asset.src,
                asset.image_url, asset.imageURL,
                asset.variants && asset.variants.full,
                asset.variants && asset.variants.preview,
                asset.variants && asset.variants.thumb
            );
            if (url) return url;
        }
        return "";
    },

    GetSourceArtworkURL: function (sourceCard, card) {
        var metadata = card && card.metadata ? card.metadata : {};
        var srcMeta = sourceCard && sourceCard.metadata ? sourceCard.metadata : {};
        return this.firstNonEmpty(
            this.GetEmbeddedSourceArtworkURL(card),
            card && card.source_image_art_url,
            card && card.source_image_url,
            metadata.source_image_art_url,
            metadata.source_image_url,
            sourceCard && sourceCard.artDataUrl,
            sourceCard && sourceCard.artDataURL,
            sourceCard && sourceCard.artwork_url,
            sourceCard && sourceCard.artworkUrl,
            sourceCard && sourceCard.art_original_url,
            sourceCard && sourceCard.artOriginalUrl,
            srcMeta.artDataUrl,
            srcMeta.artwork_url,
            metadata.source_image_art_url,
            metadata.sourceImageArtUrl,
            metadata.source_image_url,
            metadata.sourceImageUrl
        );
    },

    GetPrimaryArtworkURL: function (value) {
        if (!value) return "";
        if (typeof value === "string") return this.clean(value);
        if (value instanceof Blob) {
            try {
                if (!value.__experienceObjectURL) value.__experienceObjectURL = URL.createObjectURL(value);
                return value.__experienceObjectURL;
            } catch (_) { return ""; }
        }
        if (typeof value === "object") {
            /*
            Experience cards are source-card driven.  Forge passes the normal
            primary image_url for legacy templates, but for EXPERIENCE-TCG the
            authored source image may be carried in the deterministic asset list.
            Prefer the Experience/SRCI artwork asset over the generic primary URL
            so the visible card art is the selected source image, not a stale
            placeholder/card-back fallback.
            */
            var assets = Array.isArray(value.assets) ? value.assets : [];
            var firstAssetURL = "";
            for (var i = 0; i < assets.length; i++) {
                var asset = assets[i] || {};
                var url = this.firstNonEmpty(asset.url, asset.src, asset.image_url, asset.imageURL, asset.variants && asset.variants.full, asset.variants && asset.variants.preview, asset.variants && asset.variants.thumb);
                if (!url) continue;
                if (!firstAssetURL) firstAssetURL = url;
                var joined = [asset.role, asset.id, asset.key, asset.path, asset.name, asset.source_card_type].join(" ").toLowerCase();
                if (joined.indexOf("experiencesourceimageartwork") >= 0 ||
                    joined.indexOf("source-image") >= 0 ||
                    joined.indexOf("source/image") >= 0 ||
                    joined.indexOf("srci") >= 0 ||
                    joined.indexOf("input image") >= 0) {
                    return url;
                }
            }
            if (firstAssetURL) return firstAssetURL;

            var direct = this.firstNonEmpty(value.image_url, value.imageURL, value.progress_url, value.progressURL, value.url, value.src);
            if (direct) return direct;
        }
        return "";
    },

    EnsureSourceArtworkObjectURL: function (sourceCard, card) {
        var blob = this.GetSourceArtworkBlob(sourceCard, card);
        if (blob && blob.size) {
            try {
                if (!sourceCard.__experienceArtworkObjectURL) {
                    sourceCard.__experienceArtworkObjectURL = URL.createObjectURL(blob);
                }
                return sourceCard.__experienceArtworkObjectURL;
            } catch (_) { }
        }
        return this.GetSourceArtworkURL(sourceCard, card);
    },

    PrepareCardMetadata: function (workspace, metadata, card) {
        metadata = metadata || {};
        card = card || this.GetCurrentCard(workspace);
        var sourceCard = this.GetSourceImageCard(workspace, card);
        var sourceMeta = sourceCard && sourceCard.metadata ? sourceCard.metadata : {};
        // The prepared card metadata is authoritative. Never let a stale source
        // object from another card replace the thumbnail selected for this card.
        var sourceUCI = this.firstNonEmpty(metadata.source_image_uci, metadata.source_uci, metadata.source_card_uci) || this.GetCardUCIString(sourceCard);

        // The family plugin owns behavior, not the face identity. Retain the
        // concrete authored template selected by ApplicationState/Forge.
        var candidates = [metadata.template_name, metadata.template, metadata.template_id,
            metadata.templateId, card && card.template_name, card && card.template,
            workspace && workspace.gCinter && workspace.gCinter.gCurrentTemplateName,
            this.gCinter && this.gCinter.gCurrentTemplateName];
        var templateName = candidates.map(this.clean).find(function (name) {
            return /^EXPERIENCE-TCG(?:-[A-Za-z0-9_-]+)?$/.test(name);
        });
        if (!templateName) throw new Error("Experience Card template identity is missing");
        metadata.template_name = templateName;
        metadata.template = templateName;
        metadata.template_id = templateName;
        metadata.templateId = templateName;

        metadata.card_category = "TCG";
        metadata.card_section = "TCG";
        metadata.card_folder = "EXPC";
        metadata.collection_card_type = "experience-tcg";
        metadata.card_session_type = "experience-tcg";
        metadata.forge_template_kind = "experience-tcg";
        metadata.allowed_template_kind = "experience-tcg";
        metadata.uci_type_code = metadata.uci_type_code || "EXPC";

        metadata.title = this.firstNonEmpty(metadata.title, metadata.card_title, sourceMeta.title, sourceMeta.card_title, "Experience Card");
        metadata.card_title = metadata.title;
        metadata.number = this.firstNonEmpty(metadata.number, metadata.card_number, card && card.number);
        metadata.description = this.firstNonEmpty(metadata.description, metadata.prompt, metadata.prompt_text, sourceMeta.description, sourceMeta.prompt, sourceMeta.prompt_text);
        metadata.prompt = metadata.description;
        metadata.prompt_text = metadata.description;

        metadata.steam_name = this.firstNonEmpty(metadata.steam_name, metadata.steam_user_name, this.gCinter && this.gCinter.gSteamUser, window.Cinter && window.Cinter.gSteamUser);
        metadata.machine_name = this.firstNonEmpty(metadata.machine_name, this.gCinter && this.gCinter.gMachineName, window.Cinter && window.Cinter.gMachineName);
        metadata.powered_by = this.firstNonEmpty(metadata.powered_by, "Powered by CinterForge");

        if (sourceUCI) {
            metadata.source_uci = sourceUCI;
            metadata.source_image_uci = sourceUCI;
            metadata.source_card_uci = sourceUCI;
            metadata.base_uci = sourceUCI;
            metadata.original_uci = sourceUCI;
        }
        metadata.source_card_type = "SRCI";
        metadata.source_card_role = "experienceSourceImageCard";

        var sourceArtworkURL = this.EnsureSourceArtworkObjectURL(sourceCard, card);
        if (sourceArtworkURL && !sourceArtworkURL.startsWith("blob:")) {
            metadata.source_image_art_url = sourceArtworkURL;
            metadata.source_image_url = sourceArtworkURL;
        } else if (sourceUCI) {
            // The UCI is portable; blob: URLs are not valid after reopening.
            delete metadata.source_image_art_url;
            delete metadata.source_image_url;
        }

        if (card) {
            card.metadata = metadata;
            card.template_name = templateName;
            card.template = templateName;
            card.card_category = metadata.card_category;
            card.cf_card_type = "experience-tcg";
            card.kind = "experience-tcg";
            if (sourceCard && sourceCard !== card) card.source_image_card = sourceCard;
            try { card.json_string = JSON.stringify(metadata || {}); } catch (_) { }
        }
        return metadata;
    },

    ApplyPanelChange: function (changeInfo, metadata, workspace) {
        metadata = metadata || {};
        if (!changeInfo) return metadata;

        var rawId = this.clean(changeInfo.id || changeInfo.name || "");
        var id = this.canonicalId(rawId);
        var value = changeInfo.value;

        // Generic field contract: every committed panel field writes its own id
        // and its normalized id.  Template text bindings can then use any new
        // field name without plugin code changes.
        if (rawId) metadata[rawId] = value;
        if (id) metadata[id] = value;

        this.PrepareCardMetadata(workspace || null, metadata, this.GetCurrentCard(workspace || null));
        return metadata;
    },

    PrepareSaveMetadata: function (workspace, saveData, card) {
        saveData = saveData || {};
        var metadata = saveData.metadata || (card && card.metadata) || saveData;
        metadata = this.PrepareCardMetadata(workspace || null, metadata || {}, card || null);

        saveData.metadata = metadata;
        saveData.template_name = metadata.template_name;
        saveData.template = metadata.template;
        saveData.template_id = metadata.template_id;
        saveData.templateId = metadata.templateId;
        saveData.card_category = "TCG";
        saveData.card_section = "TCG";
        saveData.card_folder = "EXPC";
        saveData.cf_card_type = "experience-tcg";
        saveData.kind = "experience-tcg";
        saveData.uci_type_code = metadata.uci_type_code || "EXPC";
        return saveData;
    },

    GetCollectionAction: function (context) {
        return context === "thumbnail" ? "thumbnail" : "payload";
    },

    SetThumbnailFromCollection: function (workspace, selectedCard, currentCard) {
        if (!currentCard) throw new Error("No active Experience Card");
        var selectedMetadata = selectedCard && selectedCard.metadata || {};
        var sourceUCI = String(selectedMetadata.uci || "").trim();
        if (!sourceUCI) throw new Error("Selected thumbnail card has no UCI");
        var sourceURL = new UCI(sourceUCI).getURL(workspace.viewerServiceBase);
        if (!sourceURL) throw new Error("Cannot resolve thumbnail card URL");
        var entry = {
            scope: "source-image",
            uci: sourceUCI,
            imageUrl: sourceURL,
            cardUrl: sourceURL,
            title: selectedMetadata.title || sourceUCI
        };
        if (!workspace.applySourceImageCardEntry(entry, currentCard)) {
            throw new Error("Could not assign thumbnail source card");
        }
        currentCard.metadata.source_uci = sourceUCI;
        currentCard.metadata.source_image_uci = sourceUCI;
        currentCard.metadata.source_card_uci = sourceUCI;
        currentCard.json_string = JSON.stringify(currentCard.metadata);
        return true;
    },

    // Collection additions belong to the template plugin, not generic Forge.
    AddCardAssetFromCollection: async function (workspace, selectedCard, currentCard) {
        if (!currentCard) throw new Error("No active Experience Card");
        var selectedMetadata = selectedCard && selectedCard.metadata || {};
        var uciString = String(selectedMetadata.uci || "").trim();
        if (!uciString) throw new Error("Selected Collection card has no UCI");
        if (typeof UCI !== "function") throw new Error("UCI resolver is unavailable");

        var sourceUrl = new UCI(uciString).getURL(workspace.viewerServiceBase);
        if (!sourceUrl) throw new Error("Cannot resolve Collection card source");
        var fileName = uciString.replace(/[^a-zA-Z0-9_-]/g, "_") + ".jpg";
        var asset = {
            id: uciString,
            name: fileName,
            path: "assets/collection/" + fileName,
            mime: "image/jpeg",
            kind: "image",
            role: "collection-card",
            url: sourceUrl,
            required: true
        };
        var resolved = await workspace.FetchCardAssetBlob(asset);
        if (!resolved || !(resolved.blob instanceof Blob) || !resolved.blob.size) {
            throw new Error("Cannot retrieve Collection card JPEG: " + uciString);
        }
        if (resolved.blob.type && resolved.blob.type !== "image/jpeg") {
            throw new Error("Collection item is not a JPEG card");
        }
        currentCard.metadata = currentCard.metadata || {};
        var assets = this.GetPayloadAssets(currentCard);
        if (assets.some(function (entry) {
            return entry.id === uciString || String(entry.path || "") === asset.path;
        })) {
            throw new Error("Collection card is already in Payload");
        }
        // Keep the validated JPEG available for Save even when the registry is offline.
        if (!workspace._experienceAssetBlobCache) workspace._experienceAssetBlobCache = new Map();
        workspace._experienceAssetBlobCache.set(asset.path, resolved.blob);
        currentCard.metadata.experience_payload_assets = assets.concat([asset]);
        currentCard.json_string = JSON.stringify(currentCard.metadata);
        return true;
    },


    GetPayloadAssets: function (card) {
        var metadata = card && card.metadata ? card.metadata : card;
        return metadata && Array.isArray(metadata.experience_payload_assets)
            ? metadata.experience_payload_assets : [];
    },

    RemovePayloadAsset: function (asset, card, workspace) {
        if (!card || !card.metadata) throw new Error("No active card metadata");
        var assets = this.GetPayloadAssets(card);
        // A Payload entry is identified by its portable path. Older cards may
        // have stored the same entry under a different display/id field.
        var selectedPath = String(asset.path || asset.id || "");
        if (!selectedPath) throw new Error("Payload asset has no portable identity");
        var remaining = assets.filter(function (entry) {
            return String(entry.path || entry.id || "") !== selectedPath;
        });
        if (remaining.length === assets.length) return false;
        card.metadata.experience_payload_assets = remaining;
        card.json_string = JSON.stringify(card.metadata);
        if (card._experienceModelBlobs) card._experienceModelBlobs.delete(selectedPath);
        if (workspace && workspace._experienceAssetBlobCache) {
            workspace._experienceAssetBlobCache.delete(selectedPath);
        }
        return true;
    },

    // A native library model is not a source-image JPEG. Embed the actual
    // verified GLB using the existing Card payload writer, keyed by asset UCI.
    LibraryAssetCommand: async function (operation, values) {
        if (window.CINTERFORGE_DESKTOP_HOST !== true) throw new Error("Native Assets library is unavailable");
        var response = await fetch("/assets/command", {
            method: "POST", credentials: "same-origin",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(Object.assign({ operation: operation }, values || {}))
        });
        var result = await response.json();
        if (!response.ok || result.ok !== true) throw new Error(result.error || "Assets library request failed");
        return result;
    },

    ListLibraryModels: async function () {
        var result = await this.LibraryAssetCommand("saved-list");
        var groups = result.groups || {};
        var folders = (groups.Objects || []).concat((groups.Animated || {}).Fixed || []);
        return folders.filter(function (row) {
            return /^CINTERASST[A-Za-z0-9#_-]{5,90}$/.test(String(row.uci || ""));
        }).map(function (row) {
            return { uci: String(row.uci), name: String(row.name || row.uci), category: String(row.category || "") };
        }).sort(function (a, b) { return a.name.localeCompare(b.name) || a.uci.localeCompare(b.uci); });
    },

    VerifyLibraryModelBlob: async function (blob, digest, size) {
        if (!(blob instanceof Blob) || blob.size !== size || size < 12 || size > 128 * 1024 * 1024 || !/^[a-f0-9]{64}$/.test(digest)) {
            throw new Error("Invalid portable GLB size or digest");
        }
        var bytes = await blob.arrayBuffer();
        var view = new DataView(bytes);
        if (view.getUint32(0, true) !== 0x46546c67 || view.getUint32(4, true) !== 2 || view.getUint32(8, true) !== bytes.byteLength) {
            throw new Error("Payload is not a complete GLB v2 model");
        }
        var sha = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)), function (b) {
            return b.toString(16).padStart(2, "0");
        }).join("");
        if (sha !== digest) throw new Error("Portable GLB SHA-256 mismatch");
        return blob;
    },

    AddLibraryModel: async function (workspace, card, uci, stillActive) {
        if (!card || !card.metadata) throw new Error("No active Experience Card");
        if (!/^CINTERASST[A-Za-z0-9#_-]{5,90}$/.test(uci)) throw new Error("Select a canonical 3D asset");
        if (this.GetPayloadAssets(card).some(function (entry) { return entry.id === uci; })) {
            throw new Error("Asset is already in Payload: " + uci);
        }
        var model = (await this.LibraryAssetCommand("experience-model", { uci: uci })).model;
        if (!model || model.uci !== uci) throw new Error("Assets library returned a different identity");
        var url = new URL(model.url, window.location.origin);
        if (url.origin !== window.location.origin || !url.pathname.startsWith("/assets-library/SVG/Assets/") || !url.pathname.toLowerCase().endsWith(".glb")) {
            throw new Error("Invalid canonical model URL");
        }
        if (!Number.isInteger(model.size) || model.size < 12 || model.size > 128 * 1024 * 1024 || !/^[a-f0-9]{64}$/.test(model.sha256)) {
            throw new Error("Invalid canonical model descriptor");
        }
        var response = await fetch(url.href, { credentials: "same-origin", cache: "no-store" });
        if (!response.ok) throw new Error("Model read failed: HTTP " + response.status);
        var blob = new Blob([await response.blob()], { type: "model/gltf-binary" });
        await this.VerifyLibraryModelBlob(blob, model.sha256, model.size);
        // A card switch, removal or second Add while I/O was pending must not
        // modify a different draft or replace a model already in the payload.
        if (!workspace.gCinter || workspace.gCinter.gCurrentControlCard !== card ||
                (typeof stillActive === "function" && !stillActive())) throw new Error("Active Card changed before model was added");
        var assets = this.GetPayloadAssets(card);
        if (assets.some(function (entry) { return entry.id === uci; })) throw new Error("Asset is already in Payload: " + uci);
        var path = "assets/models/" + uci + ".glb";
        var entry = { id: uci, name: model.name || uci, path: path, mime: "model/gltf-binary",
            kind: "model", role: "experience-model", required: true,
            metadata: Object.assign({}, model.provenance || {}, { asset_uci: uci, sha256: model.sha256,
                size: model.size, category: model.category || "", source_filename: model.filename || "" }) };
        // Never persist a machine-specific path or live URL as the payload's
        // byte source. Keep blobs on this card, not a workspace-global cache.
        if (!card._experienceModelBlobs) card._experienceModelBlobs = new Map();
        card._experienceModelBlobs.set(path, blob);
        card.metadata.experience_payload_assets = assets.concat([entry]);
        card.json_string = JSON.stringify(card.metadata);
        return entry;
    },

    ResolveLibraryModelBlob: async function (card, asset) {
        var blob = card && card._experienceModelBlobs && card._experienceModelBlobs.get(asset.path);
        if (!blob) {
            var embedded = card && card.extra_json_blobs && card.extra_json_blobs.asset_list;
            var matches = (Array.isArray(embedded) ? embedded : []).filter(function (entry) {
                return entry.path === asset.path && entry.role === "experience-model" && entry.id === asset.id;
            });
            if (matches.length !== 1) throw new Error("Embedded model missing or ambiguous: " + asset.path);
            blob = matches[0].blob;
        }
        // On a reopened Card, the embedded bytes are authoritative, even if
        // the local library has changed or is offline. No live URL fallback.
        var meta = asset.metadata || {};
        if (meta.asset_uci !== asset.id || asset.path !== "assets/models/" + asset.id + ".glb") throw new Error("Invalid portable model identity");
        return this.VerifyLibraryModelBlob(blob, meta.sha256, meta.size);
    },

    AddDataSourceAsset: async function (workspace, card, result) {
        var cinter = (workspace && workspace.gCinter) || this.gCinter;
        if (!cinter || typeof cinter.CreateOrReuseSourceCardFromFile !== "function") {
            throw new Error("Source-card import service is unavailable");
        }
        if (!card || !card.metadata) {
            throw new Error("No active card metadata for payload assignment");
        }

        var sourceURL = String(result.mediaURL || "").trim();
        if (!sourceURL) throw new Error("Search result has no downloadable media URL");
        var parsedURL = new URL(sourceURL, window.location.origin);
        if (parsedURL.protocol !== "https:" && parsedURL.protocol !== "http:") {
            throw new Error("Unsupported source URL protocol");
        }

        var provider = String(result.provider || "source");
        var sourceIdentity = provider + ":" + String(result.id || parsedURL.href);
        var currentAssets = this.GetPayloadAssets(card);
        if (currentAssets.some(function (asset) {
            return asset.metadata && asset.metadata.source_identity === sourceIdentity;
        })) {
            throw new Error("This source is already in the Payload");
        }

        var response = await fetch(parsedURL.href);
        if (!response.ok) throw new Error("Source download failed: HTTP " + response.status);
        var downloadedBlob = await response.blob();
        if (!downloadedBlob.size) throw new Error("Source download returned empty data");
        var mime = String(downloadedBlob.type || result.mime || "application/octet-stream");
        var filename = String(result.name || parsedURL.pathname.split("/").pop() || "source");
        filename = filename.replace(/[^a-zA-Z0-9._-]/g, "_");
        if (!/\.[a-zA-Z0-9]+$/.test(filename)) {
            var extensions = { "image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "image/gif": ".gif", "audio/mpeg": ".mp3", "audio/wav": ".wav", "application/pdf": ".pdf" };
            filename += extensions[mime] || ".bin";
        }

        // The shared source-card service persists and registers the SRC card in Assets.
        // Do not mutate the Experience payload until that operation succeeds.
        var sourceFile = new File([downloadedBlob], filename, { type: mime });
        var imported = await cinter.CreateOrReuseSourceCardFromFile(
            { name: filename, type: mime },
            sourceFile,
            { workspace: "Forge", owner: "EXPERIENCE-TCG", preserveOriginalArtwork: true }
        );
        if (!imported || imported.ok !== true || !imported.uci) {
            throw new Error((imported && imported.error) || "Source card creation failed");
        }

        var sourceUCI = String(imported.uci);
        if (currentAssets.some(function (entry) {
            return String(entry.metadata && entry.metadata.source_uci || entry.id || "") === sourceUCI;
        })) {
            throw new Error("Source card already exists in Payload: " + sourceUCI);
        }

        var asset = {
            id: sourceUCI,
            name: filename,
            path: "assets/sources/" + sourceUCI.replace(/[^a-zA-Z0-9._#-]/g, "_") + ".jpg",
            mime: "image/jpeg",
            kind: "card",
            role: "data-source",
            required: true,
            metadata: {
                source_uci: sourceUCI,
                source_identity: sourceIdentity,
                provider: provider,
                source_url: String(result.sourceURL || "")
            }
        };

        // Save the actual SRC card JPEG, not the original downloaded media.
        // The registry URL is resolved from the persisted UCI by the shared service.
        if (typeof UCI !== "function") throw new Error("UCI resolver is unavailable");
        asset.url = new UCI(sourceUCI).getURL(
            cinter.GetViewerServiceBase ? cinter.GetViewerServiceBase() : cinter.viewerServiceBase
        );
        if (!asset.url) throw new Error("Source card URL could not be resolved");

        // The newly persisted SRCI may not yet be available through the remote
        // registry. Retain the local card JPEG when the import service returns it.
        var localCardBlob = imported.cardBlob || imported.card_blob || imported.blob;
        if (localCardBlob instanceof Blob && localCardBlob.size) {
            if (localCardBlob.type && localCardBlob.type !== "image/jpeg") {
                throw new Error("Source-card service returned a non-JPEG card");
            }
            if (!workspace._experienceAssetBlobCache) workspace._experienceAssetBlobCache = new Map();
            workspace._experienceAssetBlobCache.set(asset.path, localCardBlob);
        }
        card.metadata.experience_payload_assets = currentAssets.concat([asset]);
        card.json_string = JSON.stringify(card.metadata);
        return asset;
    },

    GetCompatibleEditors: async function (asset) {
        var name = String(asset.role === "experience-model" ? asset.path : asset.name || asset.path || "asset");
        var response = await fetch("/creative-suite/api/editors?name=" + encodeURIComponent(name));
        if (!response.ok) throw new Error("Editor discovery failed: HTTP " + response.status);
        var result = await response.json();
        if (!Array.isArray(result.editors)) throw new Error("Invalid editor list");
        return result.editors;
    },

    EditCardAssetIn: async function (asset, editor, workspace) {
        var cached = workspace._experienceAssetBlobCache && workspace._experienceAssetBlobCache.get(asset.path || asset.id);
        var resolved = asset.role === "experience-model"
            ? { blob: await this.ResolveLibraryModelBlob(workspace.gCinter.gCurrentControlCard, asset) }
            : cached ? { blob: cached } : await workspace.FetchCardAssetBlob(asset);
        if (!resolved || !resolved.blob || !resolved.blob.size) throw new Error("Cannot retrieve asset bytes");
        var response = await fetch("/creative-suite/api/edit-asset", {
            method: "POST",
            headers: {
                "Content-Type": "application/octet-stream",
                "X-CinterForge-Editor": editor.name,
                "X-CinterForge-Filename": String(asset.role === "experience-model" ? asset.path : asset.name || asset.path || "asset").split("/").pop()
            },
            body: resolved.blob
        });
        var result = await response.json();
        if (!response.ok || !result.ok) throw new Error(result.error || "Editor launch failed");
        return result;
    },

    GetCardAssetsForSave: async function (workspace, metadata, card) {
        metadata = metadata || (card && card.metadata) || {};
        card = card || this.GetCurrentCard(workspace || null);
        metadata = this.PrepareCardMetadata(workspace || null, metadata, card);

        var assets = [];
        var sourceCard = this.GetSourceImageCard(workspace || null, card);
        // Prepared metadata is authoritative; an old in-memory source must not
        // override the source selected for the card being saved.
        var sourceUCI = this.firstNonEmpty(metadata.source_image_uci, metadata.source_uci, metadata.source_card_uci) || this.GetCardUCIString(sourceCard);
        if (sourceUCI && sourceCard && this.GetCardUCIString(sourceCard) !== sourceUCI) {
            sourceCard = null;
        }
        if (sourceUCI && !sourceCard) {
            if (typeof UCI !== "function") throw new Error("UCI resolver unavailable for saved Experience source");
            var serviceBase = workspace && workspace.viewerServiceBase;
            var resolvedURL = new UCI(sourceUCI).getURL(serviceBase);
            if (!resolvedURL) throw new Error("Cannot resolve saved Experience source: " + sourceUCI);
            sourceCard = { uci: sourceUCI, card_url: resolvedURL, metadata: { uci: sourceUCI } };
        }
        var safeUCI = (sourceUCI || "source-image-card").replace(/[^A-Za-z0-9._#-]+/g, "_");

        if (sourceCard) {
            var cardBlob = this.GetSourceCardBlob(sourceCard);
            var cardURL = this.GetSourceCardURL(sourceCard);
            var sourceCardAsset = {
                id: "source/cards/" + safeUCI + ".jpg",
                key: "source/cards/" + safeUCI + ".jpg",
                path: "source/cards/" + safeUCI + ".jpg",
                name: safeUCI + ".jpg",
                display_name: "Source Image Card",
                type: "card",
                kind: "card",
                mime: "image/jpeg",
                role: "experienceSourceImageCard",
                category: "Source Cards",
                source_card_type: "SRCI",
                source_uci: sourceUCI,
                required: true,
                metadata: {
                    source_uci: sourceUCI,
                    source_card_type: "SRCI",
                    extract_as: "source-image-card"
                }
            };
            if (cardBlob && cardBlob.size) sourceCardAsset.blob = cardBlob;
            else if (cardURL) { sourceCardAsset.url = cardURL; sourceCardAsset.src = cardURL; }
            else if (sourceCard.dataUrl || sourceCard.dataURL) { sourceCardAsset.url = sourceCard.dataUrl || sourceCard.dataURL; sourceCardAsset.src = sourceCardAsset.url; }

            if (!sourceCardAsset.blob && !sourceCardAsset.url && !sourceCardAsset.src) {
                throw new Error("Experience source card cannot be resolved for Save: " + sourceUCI);
            }
            assets.push(sourceCardAsset);
        } else if (sourceUCI) {
            throw new Error("Experience source card reference cannot be resolved for Save: " + sourceUCI);
        }

        var artBlob = this.GetSourceArtworkBlob(sourceCard, card);
        var artURL = this.GetSourceArtworkURL(sourceCard, card);
        if (artBlob || artURL) {
            var artworkAsset = {
                id: "source/artwork/source-image.jpg",
                key: "source/artwork/source-image.jpg",
                path: "source/artwork/source-image.jpg",
                name: "source-image.jpg",
                display_name: "Source Image Artwork",
                type: "image",
                kind: "image",
                mime: artBlob && artBlob.type ? artBlob.type : "image/jpeg",
                role: "experienceSourceImageArtwork",
                category: "Source Image",
                source_uci: sourceUCI,
                optional: true
            };
            if (artBlob && artBlob.size) artworkAsset.blob = artBlob;
            else { artworkAsset.url = artURL; artworkAsset.src = artURL; }
            assets.push(artworkAsset);
        }

        // Payload ownership stays with the Experience plugin. The Forge save
        // pipeline only resolves the asset definitions returned by plugins.
        // Save uses the metadata passed by Forge, which can be a distinct object
        // from the currently displayed card. Never silently omit its payload.
        var payloadAssets = this.GetPayloadAssets(metadata);
        var savedPaths = new Set(assets.map(function (asset) {
            return String(asset.path || asset.id || "");
        }));
        for (var payloadIndex = 0; payloadIndex < payloadAssets.length; payloadIndex++) {
            var payloadAsset = payloadAssets[payloadIndex];
            if (!payloadAsset || typeof payloadAsset !== "object") {
                throw new Error("Invalid Experience payload asset at index " + payloadIndex);
            }
            var payloadPath = String(payloadAsset.path || payloadAsset.id || "");
            if (!payloadPath) {
                throw new Error("Experience payload asset has no portable identity");
            }
            if (savedPaths.has(payloadPath)) continue;
            if (payloadAsset.role === "experience-model") {
                var modelBlob = await this.ResolveLibraryModelBlob(card, payloadAsset);
                assets.push(Object.assign({}, payloadAsset, { blob: modelBlob, required: true }));
                savedPaths.add(payloadPath);
                continue;
            }
            // A locally imported SRCI may not yet be reachable through the
            // registry. The Forge asset cache is an equally valid byte source.
            var cachedPayload = workspace && workspace._experienceAssetBlobCache &&
                workspace._experienceAssetBlobCache.get(payloadPath);
            if (!payloadAsset.blob && !payloadAsset.url && !payloadAsset.src && !cachedPayload) {
                throw new Error("Experience payload asset cannot be resolved: " + payloadPath);
            }
            // Give the generic save pipeline the actual bytes when available.
            // The persisted descriptor remains portable and never contains a Blob.
            var saveAsset = Object.assign({ required: true }, payloadAsset);
            if (cachedPayload instanceof Blob && cachedPayload.size) {
                saveAsset.blob = cachedPayload;
            }
            assets.push(saveAsset);
            savedPaths.add(payloadPath);
        }

        console.log("[EXPERIENCE-TCG] card assets for save", assets.map(function (a) { return a.role + ":" + a.path; }));
        return assets;
    },

    GetRenderAssetList: function (artworkURL, metadata, card) {
        card = card || this.GetCurrentCard(null);
        var sourceCard = this.GetSourceImageCard(null, card);
        var sourceURL = this.EnsureSourceArtworkObjectURL(sourceCard, card) || artworkURL || "";
        if (!sourceURL) return [];
        return [{
            key: "Artwork (artwork)",
            id: "Artwork (artwork)",
            name: "Artwork (artwork)",
            path: "Artwork (artwork)",
            type: "image",
            kind: "image",
            mime: "image/jpeg",
            role: "artwork",
            url: sourceURL,
            src: sourceURL,
            variants: { full: sourceURL, preview: sourceURL, thumb: sourceURL }
        }];
    },

    ShouldInheritCardArtworkForSave: function () {
        return false;
    },

    ShouldUseCardAssetAsLegacyArtworkFallback: function () {
        return false;
    },

    GetCardArtworkBlobForSave: function (workspace, metadata, card) {
        // The Experience card saves its composed card face plus a bundled SRCI
        // card. Do not turn the source image artwork into legacy art_original.
        return Promise.resolve(null);
    },

    HandleSourceFileImported: function (workspace, fileInfo, file) {
        workspace = workspace || null;
        var cinter = (workspace && workspace.gCinter) || this.gCinter || window.Cinter || null;
        var name = this.clean((fileInfo && (fileInfo.name || fileInfo.fileName || fileInfo.file_name)) || (file && file.name) || "");
        var mime = this.clean((fileInfo && fileInfo.type) || (file && file.type) || "").toLowerCase();
        var isImage = mime.indexOf("image/") === 0 || /\.(png|jpe?g|webp|gif|bmp)$/i.test(name);
        if (!isImage || !cinter || typeof cinter.CreateOrReuseSourceCardFromFile !== "function") return false;

        var card = this.GetCurrentCard(workspace);
        if (!card) return false;
        var self = this;
        if (cinter.UpdateStatusBar) cinter.UpdateStatusBar("Creating SRCI source card…", { origin: "EXPERIENCE-TCG.SourceImport", state: "loading" });

        var objectURL = "";
        try { if (file instanceof Blob) objectURL = URL.createObjectURL(file); } catch (_) { objectURL = ""; }
        if (objectURL) {
            card.source_image_url = objectURL;
            card.source_image_art_url = objectURL;
            card.source_art_original = file;
            card.source_image_blob = file;
        }

        cinter.CreateOrReuseSourceCardFromFile(fileInfo || {}, file, { workspace: "Forge", owner: "EXPERIENCE-TCG" }).then(function (payload) {
            if (!payload || payload.ok === false) throw new Error((payload && payload.error) || "SRCI source-card import failed");
            var sourceUCI = self.clean(payload.uci || (payload.metadata && payload.metadata.uci) || "");
            var sourceCardURL = "";
            try { if (sourceUCI && typeof UCI === "function") sourceCardURL = new UCI(sourceUCI).getURL(cinter.GetViewerServiceBase ? cinter.GetViewerServiceBase() : cinter.viewerServiceBase); } catch (_) { sourceCardURL = ""; }
            var sourceCard = {
                uci: sourceUCI,
                card_uci: sourceUCI,
                metadata: payload.metadata || { uci: sourceUCI, uci_type_code: "SRCI", cf_card_type: "source-image" },
                card_url: sourceCardURL,
                url: sourceCardURL,
                art_original: file instanceof Blob ? file : null,
                artwork: file instanceof Blob ? file : null,
                artDataUrl: objectURL,
                artwork_url: objectURL
            };
            card.source_image_card = sourceCard;
            card.sourceCard = sourceCard;
            card.source_uci = sourceUCI;
            card.source_image_uci = sourceUCI;
            card.source_card_uci = sourceUCI;
            if (objectURL) {
                card.source_image_url = objectURL;
                card.source_image_art_url = objectURL;
            }
            card.metadata = card.metadata || {};
            card.metadata.source_uci = sourceUCI;
            card.metadata.source_image_uci = sourceUCI;
            card.metadata.source_card_uci = sourceUCI;
            if (objectURL) {
                card.metadata.source_image_url = objectURL;
                card.metadata.source_image_art_url = objectURL;
            }
            try { window.Cinter.gLastSourceImageCard = sourceCard; window.Cinter.gLastImportedSourceCard = sourceCard; } catch (_) { }
            self.PrepareCardMetadata(workspace, card.metadata, card);
            try { card.json_string = JSON.stringify(card.metadata || {}); } catch (_) { }
            if (workspace && typeof workspace.refreshSourceImagePreviewFromState === "function") workspace.refreshSourceImagePreviewFromState();
            if (workspace && typeof workspace.queueDraftPreviewRefresh === "function") workspace.queueDraftPreviewRefresh(0);
            if (cinter.UpdateStatusBar) cinter.UpdateStatusBar("Using SRCI source card " + sourceUCI, { origin: "EXPERIENCE-TCG.SourceImport", state: "success" });
        }).catch(function (err) {
            console.warn("[EXPERIENCE-TCG] source image import failed", err);
            if (cinter.UpdateStatusBar) cinter.UpdateStatusBar("Experience source import failed: " + (err && err.message ? err.message : String(err)), { origin: "EXPERIENCE-TCG.SourceImport", state: "error" });
        });
        return true;
    },

    OnSourceImageChanged: function (workspace, info, card) {
        card = card || this.GetCurrentCard(workspace);
        if (!card) return false;
        var raw = (info && info.raw) || info || {};
        var url = this.firstNonEmpty(raw.dataUrl, raw.dataURL, raw.url, raw.src, raw.source_image_url, raw.sourceImageUrl);
        if (url) {
            card.source_image_url = url;
            card.source_image_art_url = url;
            card.metadata = card.metadata || {};
            card.metadata.source_image_url = url;
            card.metadata.source_image_art_url = url;
            this.PrepareCardMetadata(workspace || null, card.metadata, card);
        }
        return true;
    },

    Initialize: function (callback) {
        if (callback) callback();
    },

    Load: function (scene, templateURL, artworkURL, callback_i) {
        var callback = callback_i;
        this.scene = scene;
        this.templateURL = templateURL;
        this.artworkURL = artworkURL;

        var card = this.GetCurrentCard(null);
        this.PrepareCardMetadata(null, this.GetMetadata(card), card);
        var sourceCard = this.GetSourceImageCard(null, card);
        var resolvedArtworkURL = this.GetPrimaryArtworkURL(this.EnsureSourceArtworkObjectURL(sourceCard, card)) || this.GetPrimaryArtworkURL(artworkURL) || artworkURL;

        if (scene !== undefined && scene.materials !== undefined && scene.materials.length > 0) {
            this.compositor.DownloadTemplate(this.gCinter, templateURL, resolvedArtworkURL, function (artwork_image) {
                if (callback) callback(artwork_image || null);
            });
        } else if (callback) {
            callback(null);
        }
    },

    Render: function (viewerMode, artwork_image, callback) {
        var self = this;
        if (viewerMode == "card") {
            if (self.scene && self.scene.meshes && self.scene.meshes.length > 0) {
                const mesh = self.scene.meshes[0];
                mesh.scaling.x = -1;
                mesh.scaling.y = 1;
                mesh.scaling.z = 1;
            }
            // Match AICTRL rendering behavior for this AICTRL-derived PSD.
            // Do not install a custom assetMap/renderBindings here: that changes
            // the compositor path and can break PSD text layout parity.
            self.compositor.DrawCardToTexture(self.scene, 0, self.templateURL, artwork_image);
        } else if (viewerMode == "artwork") {
            if (!artwork_image) {
                if (callback) callback(null);
                return;
            }
            if (self.scene && self.scene.meshes && self.scene.meshes.length > 0) {
                const mesh = self.scene.meshes[0];
                mesh.scaling.x = -3.5 / 2.5;
                mesh.scaling.y = artwork_image.height / artwork_image.width;
                mesh.scaling.z = 1;
            }
            self.compositor.DrawImageToTexture(self.scene, 0, artwork_image);
        }

        self.compositor.GetComposite("image/jpeg").then(
            function (jpeg_data) { if (callback) callback(jpeg_data); },
            function (error) { console.error("[EXPERIENCE-TCG] GetComposite error", error); if (callback) callback(null); }
        );
    }
};

Cinter.RegisterCinterForgePlugin("EXPERIENCE-TCG", new ExperienceTCGPlugin(Cinter));

/* Register Experience/TCG session contract with Cinter. */
; (function (global) {
    function register() {
        var cinter = global.Cinter;
        if (!cinter || typeof cinter.RegisterForgeSessionType !== "function") return false;
        cinter.RegisterForgeSessionType({
            id: "experience-tcg",
            defaultTemplate: "EXPERIENCE-TCG",
            templateNames: ["EXPERIENCE-TCG"],
            templatePrefixes: ["EXPERIENCE-TCG"],
            textTokens: ["experience-tcg", "experience card", "expc", "tcg experience"],
            prepareCard: function (card) {
                card.metadata = card.metadata || {};
                card.cf_card_type = "experience-tcg";
                card.kind = "experience-tcg";
                card.card_category = "TCG";
                card.card_section = "TCG";
                card.card_folder = "EXPC";
                card.uci_type_code = card.uci_type_code || "EXPC";
                card.metadata.collection_card_type = "experience-tcg";
                card.metadata.card_session_type = "experience-tcg";
                card.metadata.forge_template_kind = "experience-tcg";
                card.metadata.allowed_template_kind = "experience-tcg";
                card.metadata.card_category = "TCG";
                card.metadata.card_section = "TCG";
                card.metadata.card_folder = "EXPC";
                card.metadata.uci_type_code = card.metadata.uci_type_code || "EXPC";
                return card;
            }
        });
        return true;
    }
    if (!register()) setTimeout(register, 0);
})(typeof window !== "undefined" ? window : this);
