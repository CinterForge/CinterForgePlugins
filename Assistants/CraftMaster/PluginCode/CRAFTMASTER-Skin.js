

/*
CRAFTMASTER-Skin.js
------------------------
CraftMaster Skin template host plugin.

This plugin owns Skin-mode behavior for Forge:
- reads CraftMaster/Players.json from disk
- normalizes player skin records into skin-picker options
- publishes runtime skin picker sources for PanelRenderer
- updates the 3D character preview when the skin picker changes
- writes selected-skin metadata and save-time asset lists for cards

Collection should display saved Skin cards from the loaded card payload.
Forge Skin mode should reflect current disk state from Players.json.
*/
(function () {
    // Declare global-to-page object to contain global-to-viewer elements.
    var global = (function () { return this; }).call();
    global.CraftmasterSkinPlugin = {};
})();




CraftmasterSkinPlugin = CraftmasterSkinPlugin || function () { }; // keep existing namespace if defined

CraftmasterSkinPlugin = function (cinter) {
    this.gCinter = cinter
    this.compositor = new CinterCompositor(cinter)

    this.serviceHost = (window.location && window.location.hostname) ? window.location.hostname : "127.0.0.1";
    this.viewerServiceBase = this.gCinter.GetViewerServiceBase()

    // Exact PSD/compositor layer used for the rendered character artwork.
    // This must match the template layer name exactly.  Do not infer from
    // generic artwork/frame names.
    this.characterArtworkLayerName = "Skin Image (artwork)";
    this.allowCharacterArtworkLayerFallback = false;

    // Tune these first.  Card view is the small/panel card render.
    // Artwork view is the large center Forge view.
    this.cardCharacterPlacement = {
        scale: 0.7,
        x: 0.0,
        y: 1.6,
        z: -0.02,
        // Card-mode only: the CraftMaster card camera now views the correct side
        // of the card, so the embedded character needs to face that camera.
        // Do not change artworkCharacterPlacement; artwork render is already correct.
        rotationY: Math.PI,
        useArtworkBounds: true,
        artworkBoundsXScale: 2.6,
        artworkBoundsYScale: 1.8,
        minX: -0.75,
        maxX: 0.75,
        minY: 1.35,
        maxY: 2.35,
        minScale: 0.30,
        maxScale: 0.7,
        boundsScaleFactor: 1.7
    };

    this.artworkCharacterPlacement = {
        scale: 1,
        x: 0.0,
        y: 0.0,
        z: 0.0,
        rotationY: 0,
        cameraYOffset: 1,
        showGround: true
    };

    this.compositor.initialize("CraftmasterSkinPlugin")
};
CraftmasterSkinPlugin.prototype = {

    constructor: CraftmasterSkinPlugin,


    GetHostConfig: function () {
        var plugin = this;
        return {
            identityContract: {
                cf_card_type: "craftmaster-skin",
                uci_type_code: "SKIN",
                card_category: "craftmaster-skin",
                card_section: "Skin",
                card_folder: "Skin",
                kind: "craftmaster-skin"
            },
            allowedCinterUISources: ["skin_picker"],
            shouldUseCinterUISource: function (sourceId) {
                return String(sourceId || "").trim() === "skin_picker";
            },
            forgeUI: {
                stylesheet: "forge-ui.css",
                promptActions: false,
                panel: {
                    hideSourceImagePanel: true,
                    hidePromptActions: true,
                    promptTitleMode: true,
                    reverseControls: true,
                    filterGeneratedImageSections: true
                }
            },
            prepareCinterUI: plugin.PrepareCinterUI.bind(plugin),
            onPopulateUI: function (workspace) {
                try {
                    var card = workspace && workspace.gCinter ? workspace.gCinter.gCurrentControlCard : null;
                    var metadata = card && card.metadata ? card.metadata : {};
                    plugin.PublishSkinPickerSources(workspace || null);
                    plugin.SyncSkinDrivenPanelFields(workspace || null, metadata || {});
                } catch (e) {
                    console.warn("[CRAFTMASTER-Skin] onPopulateUI sync failed", e);
                }
                return true;
            },
            refreshForCard: function (metadata, workspace, card) {
                return plugin.PrepareCinterUI(metadata || {}, workspace || null, card || null);
            },
            applyPanelChange: plugin.ApplyPanelChange.bind(plugin),
            prepareSaveMetadata: plugin.PrepareSaveMetadata.bind(plugin),
            getCardAssetsForSave: plugin.GetCardAssetsForSave.bind(plugin),
            cardAssetsForSave: plugin.GetCardAssetsForSave.bind(plugin),
            operations: {}
        };
    },

    /*
    Refreshes disk-backed Skin state before Forge renders the panel.

    The skin picker is intentionally driven by current Players.json data, not by
    whatever skin list happened to be embedded in a previously saved card.  Saved
    card metadata may seed the selection only when that skin still exists on disk.
    */
    PrepareCinterUI: function (metadata, workspace) {
        var self = this;
        return new Promise(function (resolve) {
            try {
                self.LoadPlayersJSON(function (response, normalized) {
                    normalized = normalized || self.NormalizePlayersJSON(response || {});

                    var currentSkinID = response && (
                        response.currentSkinHash || response.current_skin_hash ||
                        response.currentSkinID || response.current_skin_id ||
                        response.current_player_uuid || response.currentPlayerUUID
                    ) || "";

                    if (!currentSkinID && self.currentSkinPath) {
                        var currentOption = self.FindSkinPickerOptionByPath(self.currentSkinPath);
                        if (currentOption) currentSkinID = currentOption.skin_hash || currentOption.value || currentOption.path || "";
                    }

                    if (!currentSkinID && metadata) {
                        var metadataPath = self.NormalizeAssetPath(metadata.craftmaster_skin_picker || metadata.skin_picker || metadata.craftmaster_current_skin_path || "");
                        var metadataOption = self.FindSkinPickerOptionByPath(metadataPath);
                        if (metadataOption) currentSkinID = metadataOption.skin_hash || metadataOption.value || metadataOption.path || "";
                    }

                    if (!currentSkinID && normalized.skins.length) {
                        var firstSkin = normalized.skins[0] || {};
                        currentSkinID = firstSkin.hash || firstSkin.skin_hash || firstSkin.uuid || firstSkin.id || "";
                    }

                    self.SetCurrentSkin(currentSkinID);
                    if (!self.currentSkinPath) {
                        var pickerOptions = self.BuildSkinPickerOptions();
                        if (pickerOptions.length) self.SelectSkinByPath(pickerOptions[0].value, pickerOptions[0]);
                    }

                    try {
                        var selectedOption = self.FindSkinPickerOptionByPath(self.currentSkinPath);
                        if (selectedOption) {
                            self.ApplySkinSelectionToMetadata(metadata || {}, selectedOption);
                            var card = workspace && workspace.gCinter ? workspace.gCinter.gCurrentControlCard : null;
                            if (card) {
                                card.metadata = Object.assign(card.metadata || {}, metadata || {});
                                self.ApplySkinSelectionToMetadata(card.metadata, selectedOption);
                                try { card.json_string = JSON.stringify(card.metadata || {}); } catch (_) { }
                            }
                        }
                    } catch (e) {
                        console.warn("[CRAFTMASTER-Skin] default skin metadata sync failed", e);
                    }

                    try { self.PublishSkinPickerSources(workspace); } catch (_) { }
                    try { self.SyncSkinDrivenPanelFields(workspace, metadata || {}); } catch (_) { }
                    resolve(response || {});
                });
            } catch (e) {
                console.warn("[CRAFTMASTER-Skin] prepareCinterUI failed", e);
                resolve({});
            }
        });
    },

    /*
    Publishes the normalized skin picker options into Cinter.cinteruiSources.

    PanelRenderer stays generic; it asks the host for options by source id.  This
    plugin owns the meaning and shape of skin picker options.
    */
    PublishSkinPickerSources: function (workspace) {
        var skinOptions = this.BuildSkinPickerOptions();
        var sourceCinter = (workspace && workspace.gCinter) || this.gCinter || (typeof window !== "undefined" ? window.Cinter : null);
        if (sourceCinter) {
            sourceCinter.cinteruiSources = sourceCinter.cinteruiSources || {};
            sourceCinter.cinteruiSources["CRAFTMASTER-Skin::skin_picker"] = skinOptions.slice();
            sourceCinter.cinteruiSources.skin_picker = skinOptions.slice();
        }
        console.log("[CRAFTMASTER-Skin] published skin_picker count=", skinOptions.length);
        return skinOptions;
    },

    /*
    Builds the Skin-specific Forge panel schema.

    The returned CinterUI schema replaces the template's generic panel for Forge
    because Skin mode needs a disk-backed skin picker and live preview
    behavior.  Collection still uses the saved card/template schema for display.
    */
    BuildForgeCinterUI: function () {
        console.error("[CRAFTMASTER-Skin][FATAL] Legacy BuildForgeCinterUI was called. Forge panels must come from PSD-generated CinterUI JSON.");
        throw new Error("[CRAFTMASTER-Skin][FATAL] Legacy BuildForgeCinterUI was called");
    },

    ApplyPanelChange: function (eventInfo, metadata, workspace) {
        metadata = metadata || {};
        var id = String(eventInfo && (eventInfo.id || (eventInfo.ctrl && eventInfo.ctrl.id)) || "").trim();
        var value = eventInfo && eventInfo.value !== undefined ? eventInfo.value : null;
        if (value === null && eventInfo && eventInfo.values) value = eventInfo.values[id];

        var sourceId = String((eventInfo && eventInfo.ctrl && eventInfo.ctrl.source) || (eventInfo && eventInfo.source) || "").trim();
        var controlType = String((eventInfo && eventInfo.ctrl && eventInfo.ctrl.type) || (eventInfo && eventInfo.type) || "").trim();

        if (id === "skin" && (sourceId === "skin_picker" || controlType === "select:skin_picker")) {
            var selectedPath = this.NormalizeAssetPath(value || "");
            var selectedOption = this.FindSkinPickerOptionByPath(selectedPath) || (eventInfo && eventInfo.option) || null;
            if (!selectedPath || !selectedOption) {
                console.error("[CRAFTMASTER-Skin][FATAL] selected skin is not present in current CraftMaster Players.json", {
                    selectedPath: selectedPath,
                    optionValue: selectedOption && selectedOption.value,
                    optionPath: selectedOption && selectedOption.path
                });
                throw new Error("[CRAFTMASTER-Skin][FATAL] selected skin is not present in current CraftMaster Players.json");
            }
            this.SelectSkinByPath(selectedPath, selectedOption);
            this.ApplySkinSelectionToMetadata(metadata, selectedOption);
            this.ApplyCurrentSkinMetadata(workspace && workspace.gCinter ? workspace.gCinter.gCurrentControlCard : null);
            this.SyncSkinDrivenPanelFields(workspace, metadata);

            try {
                if (workspace && typeof workspace.UpdateGenViewers === "function") {
                    workspace.controlCardDirty = true;
                    workspace.UpdateGenViewers(function () { workspace.controlCardDirty = false; });
                }
            } catch (e) {
                console.warn("[CRAFTMASTER-Skin] skin preview refresh failed", e);
            }
        }

        if ((id === "title" || id === "card_title") && value !== null && value !== undefined) {
            metadata.card_title = String(value || "");
            metadata.title = String(value || "");
        }
        metadata.template_name = "CRAFTMASTER-Skin";
        metadata.template = "CRAFTMASTER-Skin";
        metadata.template_id = "CRAFTMASTER-Skin";
        metadata.templateId = "CRAFTMASTER-Skin";
        metadata.card_category = "craftmaster-skin";
        metadata.cf_card_type = "craftmaster-skin";
        metadata.card_section = "Skin";
        metadata.card_folder = "Skin";
        metadata.kind = "craftmaster-skin";
        return metadata;
    },

    NormalizePlayersJSON: function (response) {
        response = response || {};
        function mapToArray(value) {
            if (Array.isArray(value)) return value.slice();
            if (!value || typeof value !== "object") return [];
            var out = [];
            Object.keys(value).forEach(function (key) {
                var item = value[key];
                if (!item || typeof item !== "object") item = { value: item };
                if (item.id === undefined) item.id = key;
                if (item.key === undefined) item.key = key;
                out.push(item);
            });
            return out;
        }
        var players = mapToArray(response.players);
        var skins = mapToArray(response.skins);
        var skinsById = Object.create(null);
        skins.forEach(function (skin) {
            if (!skin) return;
            [skin.id, skin.key, skin.hash, skin.uuid, skin.skin_hash].forEach(function (k) {
                if (k !== undefined && k !== null && String(k).trim()) skinsById[String(k)] = skin;
            });
        });
        return {
            players: players,
            skins: skins,
            skinsById: skinsById,
            candidateNamesFromLogs: Array.isArray(response.candidateNamesFromLogs) ? response.candidateNamesFromLogs.slice() : [],
            raw: response
        };
    },

    LoadPlayersJSON: function (callback) {
        var baseURL = this.viewerServiceBase.replace(/\/$/, "") + "/user?/CraftMaster/Players.json";
        var json_url = baseURL + (baseURL.indexOf("?") >= 0 ? "&_=" : "?_= ").replace(" ", "") + Date.now();
        var self = this;
        try {
            if (this.gCinter && typeof this.gCinter.UncacheItem === "function") {
                this.gCinter.UncacheItem(baseURL);
                this.gCinter.UncacheItem(json_url);
            }
        } catch (_) { }
        this.gCinter.DownloadItem(json_url, json_url, 'json', function (response) {
            var normalized = self.NormalizePlayersJSON(response || {});
            self.players = normalized.players;
            self.skins = normalized.skins;
            self.skinsById = normalized.skinsById;
            self.logNames = normalized.candidateNamesFromLogs;
            self.playersJSON = normalized.raw;
            if (typeof callback === "function") callback(normalized.raw, normalized);
        });
    },

    Initialize: function (callback_i, options) {
        var self = this;
        var initOptions = options || {};

        function loadPlayersAfterRuntime() {
            self.LoadPlayersJSON(function (response, normalized) {
                normalized = normalized || self.NormalizePlayersJSON(response || {});
                var currentSkinID = response && (response.currentSkinHash || response.current_skin_hash || response.currentSkinID || response.current_skin_id || response.current_player_uuid || response.currentPlayerUUID) || "";
                if (!currentSkinID && normalized.players.length) {
                    var firstPlayer = normalized.players[0] || {};
                    currentSkinID = firstPlayer.currentSkinHash || firstPlayer.current_skin_hash || firstPlayer.uuid || firstPlayer.id || "";
                }
                if (!currentSkinID && normalized.skins.length) {
                    var firstSkin = normalized.skins[0] || {};
                    currentSkinID = firstSkin.hash || firstSkin.uuid || firstSkin.id || "";
                }
                self.SetCurrentSkin(currentSkinID);
                if (!self.currentSkinPath) {
                    var pickerOptions = self.BuildSkinPickerOptions();
                    if (pickerOptions.length) self.SelectSkinByPath(pickerOptions[0].value, pickerOptions[0]);
                }
                if (initOptions.workspace || initOptions.metadata) {
                    try { self.RefreshForgeCharacterUI(initOptions.workspace || null, initOptions.metadata || null); } catch (e) { console.warn("[CRAFTMASTER-Skin] refresh after initialize failed", e); }
                }
                if (callback_i) callback_i(response || {});
            });
        }

        var cinter = this.gCinter || (typeof window !== "undefined" ? window.Cinter : null);
        if (!cinter || typeof cinter.EnsureCraftMasterInitialized !== "function") {
            console.error("[CRAFTMASTER-Skin][FATAL] Cinter.EnsureCraftMasterInitialized missing; cannot initialize CraftMaster safely.");
            if (callback_i) callback_i({});
            return;
        }

        cinter.EnsureCraftMasterInitialized(function (ok) {
            if (ok !== true) {
                console.error("[CRAFTMASTER-Skin][FATAL] CraftMaster native initialization failed; refusing to load Players.json.");
                if (callback_i) callback_i({});
                return;
            }
            loadPlayersAfterRuntime();
        }, {
            origin: "CRAFTMASTER-Skin.Initialize",
            label: "CraftMaster"
        });
    },

    SetCurrentSkin: function (currentSkinID) {
        this.currentSkin = null
        this.currentSkinPath = null

        if (!currentSkinID) return

        var players = Array.isArray(this.players) ? this.players : []
        var skins = Array.isArray(this.skins) ? this.skins : []

        for (var playerIndex = 0; playerIndex < players.length; playerIndex++) {
            var player = players[playerIndex]
            if (!player) continue

            var playerID = player.uuid || player.hash || player.id || ""
            var playerCurrentSkinID = player.currentSkinHash || player.current_skin_hash || player.skin_hash || ""
            if (currentSkinID == playerID || currentSkinID == playerCurrentSkinID) {
                this.currentSkin = player
                this.currentSkinPath = player.copiedPath || player.downloadedCurrentSkinPath || player.path || player.url || null
                console.log("[CRAFTMASTER-Skin] current player skin", this.currentSkinPath)
                return
            }
        }

        for (var skinIndex = 0; skinIndex < skins.length; skinIndex++) {
            var skin = skins[skinIndex]
            if (!skin) continue

            var skinID = skin.hash || skin.uuid || skin.id || ""
            if (currentSkinID == skinID) {
                this.currentSkin = skin
                this.currentSkinPath = skin.downloadedCurrentSkinPath || skin.copiedPath || skin.path || skin.url || null
                console.log("[CRAFTMASTER-Skin] current skin", this.currentSkinPath)
                return
            }
        }

        console.warn("[CRAFTMASTER-Skin] no matching skin for", currentSkinID)
    },

    GetCharacterArtworkURL: function (fallbackArtworkURL) {
        /*
        The Forge panel plugin and the Cinter3D viewer plugin are separate plugin
        instances.  The panel-side instance owns the current disk skin selection
        and passes it to the viewer through the artwork payload asset list.
        Therefore the viewer-side instance must prefer an explicit
        craftmasterCurrentSkin asset over its own cached currentSkinPath, which
        may still reflect the skin selected when that viewer instance was first
        initialized.
        */
        var fromPayload = this.GetSkinArtworkURLFromPayload(fallbackArtworkURL);
        if (fromPayload) return fromPayload;

        var currentURL = this.BuildCraftMasterAssetURL(this.currentSkinPath);
        if (currentURL) return currentURL;

        return fallbackArtworkURL;
    },

    GetSkinArtworkURLFromPayload: function (payload) {
        if (!payload || typeof payload !== "object") return "";

        var assets = Array.isArray(payload.assets) ? payload.assets : [];
        var fallback = "";

        for (var i = 0; i < assets.length; i++) {
            var asset = assets[i] || {};
            var role = String(asset.role || asset.kind || asset.id || asset.key || "").trim().toLowerCase();
            var candidate = String(asset.url || asset.src || asset.image_url || asset.path || "").trim();
            if (!candidate) continue;

            if (!fallback) fallback = candidate;

            if (asset.is_current === true ||
                role === "craftmastercurrentskin" ||
                role === "craftmaster-current-skin" ||
                role.indexOf("craftmastercurrentskin") >= 0 ||
                role.indexOf("current-skin") >= 0 ||
                role.indexOf("current_skin") >= 0) {
                return candidate;
            }
        }

        return fallback;
    },

    NormalizeAssetPath: function (path) {
        var text = String(path || "").trim();
        if (!text || text === "undefined" || text === "null") return "";
        text = text.replace(/\\/g, "/");
        if (/^(https?:|data:|blob:|file:)/i.test(text)) return text;
        text = text.replace(/^\.\//, "").replace(/^\/+/, "");
        text = text.replace(/^CraftMaster\//i, "");
        return text;
    },

    BuildCraftMasterAssetURL: function (path) {
        var text = this.NormalizeAssetPath(path);
        if (!text) return "";
        if (/^(https?:|data:|blob:|file:)/i.test(text)) return text;
        return this.viewerServiceBase.replace(/\/$/, "") + "/user?/CraftMaster/" + text.split("/").map(encodeURIComponent).join("/");
    },

    IsHexLikeIdentifier: function (value) {
        var text = String(value || "").trim();
        if (!text) return false;
        // Skin hashes / UUIDs should never become user-visible titles.
        return /^[0-9a-f]{16,}$/i.test(text) || /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(text);
    },

    CleanPlayerName: function (value) {
        var text = String(value || "").trim();
        if (!text || text === "undefined" || text === "null") return "";
        if (this.IsHexLikeIdentifier(text)) return "";
        return text;
    },

    GetPlayerNameFromObject: function (obj) {
        obj = obj || {};
        return this.CleanPlayerName(
            obj.bestName || obj.best_name ||
            obj.playerName || obj.player_name || obj.player ||
            obj.userName || obj.user_name || obj.username ||
            obj.displayName || obj.display_name || obj.profileName || obj.profile_name ||
            obj.name || obj.gamertag || obj.minecraftName || obj.minecraft_name || ""
        );
    },

    FindPlayerForSkin: function (skin) {
        skin = skin || {};
        var players = Array.isArray(this.players) ? this.players : [];
        if (!players.length) return null;

        var skinPath = this.GetSkinPath ? this.GetSkinPath(skin) : this.NormalizeAssetPath(skin.downloadedCurrentSkinPath || skin.copiedPath || skin.path || skin.url || "");
        var skinHash = String(skin.hash || skin.skin_hash || skin.currentSkinHash || skin.current_skin_hash || "").trim();
        var skinUUID = String(skin.uuid || skin.player_uuid || skin.playerUUID || skin.bestUUID || skin.best_uuid || "").trim();

        for (var i = 0; i < players.length; i++) {
            var player = players[i] || {};
            var playerPath = this.GetSkinPath ? this.GetSkinPath(player) : this.NormalizeAssetPath(player.downloadedCurrentSkinPath || player.copiedPath || player.path || player.url || "");
            var playerHash = String(player.currentSkinHash || player.current_skin_hash || player.hash || player.skin_hash || "").trim();
            var playerUUID = String(player.uuid || player.player_uuid || player.playerUUID || "").trim();
            var playerSkinIndexes = Array.isArray(player.skins) ? player.skins : [];

            if (skinPath && playerPath && skinPath === playerPath) return player;
            if (skinHash && playerHash && skinHash === playerHash) return player;
            if (skinUUID && playerUUID && (skinUUID === playerUUID || skinUUID.replace(/-/g, "") === playerUUID.replace(/-/g, ""))) return player;
            if (skin.id !== undefined && playerSkinIndexes.indexOf(skin.id) >= 0) return player;
        }

        // Common case for local CraftMaster authoring: Players.json has one
        // logged-in player and the skins list is just that player's available skins.
        if (players.length === 1) return players[0];
        return null;
    },

    ResolveCurrentPlayerName: function (skin) {
        skin = skin || this.currentSkin || {};

        // Prefer the name attached to the selected skin/current player object.
        // Do not fall back to candidateNamesFromLogs here: that array can contain
        // multiple players from old logs, and the first entry may be someone else.
        var direct = this.GetPlayerNameFromObject(skin);
        if (direct) return direct;

        var player = this.FindPlayerForSkin(skin);
        var fromPlayer = this.GetPlayerNameFromObject(player);
        if (fromPlayer) return fromPlayer;

        return "";
    },

    GetSkinDisplayName: function (skin, fallbackIndex) {
        var playerName = this.ResolveCurrentPlayerName(skin);
        if (playerName) return playerName;

        skin = skin || {};
        var nonPlayerName = this.CleanPlayerName(skin.label || skin.display_label || skin.fileName || skin.filename || "");
        if (nonPlayerName) return nonPlayerName;

        return "Skin " + String((Number(fallbackIndex) || 0) + 1);
    },

    IsPlaceholderTitle: function (value) {
        var text = String(value || "").trim();
        if (!text) return true;
        var lower = text.toLowerCase();
        return lower === "hello" || lower === "untitled" || lower === "new card" || lower === "character";
    },


    SyncVisibleTitleFields: function (title) {
        title = String(title || "").trim();
        if (!title) return;
        var ids = ["title", "card-title", "card_title", "title-descriptor"];
        for (var i = 0; i < ids.length; i++) {
            try {
                var el = document.getElementById(ids[i]);
                if (el && this.IsPlaceholderTitle(el.value || el.textContent || "")) {
                    if (el.value !== undefined) el.value = title;
                    else el.textContent = title;
                    try { el.dispatchEvent(new Event("input", { bubbles: true })); } catch (_) { }
                    try { el.dispatchEvent(new Event("change", { bubbles: true })); } catch (_) { }
                }
            } catch (_) { }
        }
    },

    ApplyCurrentSkinMetadata: function (card) {
        try {
            card = card || (this.gCinter && this.gCinter.gCurrentControlCard) || null;
            if (!card) return;
            var metadata = card.metadata || card;
            var playerName = this.currentSkin ? this.GetSkinDisplayName(this.currentSkin, 0) : "";
            if (!playerName) return;

            metadata.player_name = playerName;
            metadata.craftmaster_player_name = playerName;
            metadata.craftmaster_current_skin_path = this.NormalizeAssetPath(this.currentSkinPath);

            if (this.IsPlaceholderTitle(metadata.card_title || metadata.title)) {
                metadata.card_title = playerName;
                metadata.title = playerName;
                this.SyncVisibleTitleFields(playerName);
                this.SyncVisibleTitleFields(playerName);
            } else {
                if (!metadata.card_title) metadata.card_title = metadata.title;
                if (!metadata.title) metadata.title = metadata.card_title;
            }

            card.metadata = metadata;
            try { card.json_string = JSON.stringify(metadata || {}); } catch (_) { }
        } catch (e) {
            console.warn("[CRAFTMASTER-Skin] failed to apply skin metadata", e);
        }
    },

    GetSkinPath: function (skin) {
        skin = skin || {};
        return this.NormalizeAssetPath(
            skin.downloadedCurrentSkinPath || skin.copiedPath || skin.path || skin.url || skin.skinPath || skin.skin_path || ""
        );
    },

    GetSkinDateFromObject: function (obj) {
        obj = obj || {};
        var value = obj.skinDate || obj.skin_date || obj.timestamp || obj.firstUsedDate || obj.first_used_date || obj.firstUsed || obj.first_used || obj.importedDate || obj.imported_date || obj.date || obj.created || obj.created_at || "";
        return String(value || "").trim();
    },

    BuildSkinDescription: function (skinName, playerName, skinDate) {
        skinName = String(skinName || "").trim() || "<skin_name>";
        playerName = String(playerName || "").trim() || "<player_name>";
        skinDate = String(skinDate || "").trim() || "<skin_date>";
        return skinName + " is a skin owned by " + playerName + "\nwhich was first used on " + skinDate;
    },

    BuildSkinPickerOptions: function () {
        var options = [];
        var self = this;
        var players = Array.isArray(this.players) ? this.players : [];
        var skins = Array.isArray(this.skins) ? this.skins : [];
        var skinsById = this.skinsById || Object.create(null);
        var seen = Object.create(null);

        function pushOption(player, skin, label, index) {
            skin = skin || {};
            player = player || self.FindPlayerForSkin(skin) || {};
            var path = self.GetSkinPath(skin) || self.GetSkinPath(player);
            path = self.NormalizeAssetPath(path);
            if (!path || seen[path]) return;
            seen[path] = true;

            var playerName = self.GetPlayerNameFromObject(player) || self.GetPlayerNameFromObject(skin) || "";
            var skinName = self.CleanPlayerName(skin.skinName || skin.skin_name || skin.label || skin.display_label || skin.name || "") || label || ("Skin " + String((Number(index) || 0) + 1));
            var skinDate = self.GetSkinDateFromObject(skin) || self.GetSkinDateFromObject(player);
            var url = self.BuildCraftMasterAssetURL(path);
            options.push({
                value: path,
                label: skinName,
                title: skinName,
                info: playerName + (skinDate ? " • " + skinDate : ""),
                meta: playerName + (skinDate ? " • " + skinDate : ""),
                thumbnail: url,
                image: url,
                thumb: url,
                playerName: playerName,
                skinName: skinName,
                skinDate: skinDate,
                source_path: path,
                path: path,
                skin_hash: String(skin.hash || skin.skin_hash || player.currentSkinHash || player.current_skin_hash || ""),
                player_uuid: String(player.uuid || player.player_uuid || player.playerUUID || ""),
                layout: "entity",
                kind: "skin"
            });
        }

        for (var p = 0; p < players.length; p++) {
            var player = players[p] || {};
            pushOption(player, player, "Current Skin", 0);
            var ids = Array.isArray(player.skins) ? player.skins : [];
            for (var i = 0; i < ids.length; i++) {
                var skin = skinsById[String(ids[i])] || (typeof ids[i] === "object" ? ids[i] : null);
                if (skin) pushOption(player, skin, "Skin " + String(i + 1), i);
            }
        }

        for (var s = 0; s < skins.length; s++) {
            pushOption(null, skins[s], "Skin " + String(s + 1), s);
        }

        return options;
    },

    BuildSkinListForMetadata: function () {
        return this.BuildSkinPickerOptions().map(function (opt) {
            return {
                path: opt.path,
                source_path: opt.source_path,
                label: opt.label,
                player_name: opt.playerName,
                skin_name: opt.skinName,
                skin_date: opt.skinDate,
                skin_hash: opt.skin_hash,
                player_uuid: opt.player_uuid
            };
        });
    },

    FindSkinPickerOptionByPath: function (path) {
        path = this.NormalizeAssetPath(path);
        var options = this.BuildSkinPickerOptions();
        for (var i = 0; i < options.length; i++) {
            if (this.NormalizeAssetPath(options[i].value || options[i].path) === path) return options[i];
        }
        return null;
    },

    SelectSkinByPath: function (path, option) {
        path = this.NormalizeAssetPath(path);
        option = option || this.FindSkinPickerOptionByPath(path) || {};
        if (!path) return false;
        this.currentSkinPath = path;
        this.currentSkin = Object.assign({}, option.skin || {}, {
            copiedPath: path,
            path: path,
            playerName: option.playerName,
            skinName: option.skinName,
            skinDate: option.skinDate,
            hash: option.skin_hash
        });
        return true;
    },

    ApplySkinSelectionToMetadata: function (metadata, option) {
        metadata = metadata || {};
        option = option || this.FindSkinPickerOptionByPath(this.currentSkinPath) || {};
        var path = this.NormalizeAssetPath(option.value || option.path || this.currentSkinPath);
        var playerName = String(option.playerName || this.ResolveCurrentPlayerName(this.currentSkin) || "").trim();
        var skinName = String(option.skinName || "").trim();
        var skinDate = String(option.skinDate || "").trim();
        var description = this.BuildSkinDescription(skinName, playerName, skinDate);

        metadata.craftmaster_skin_picker = path;
        metadata.skin_picker = path;
        metadata.skin = path;
        metadata.craftmaster_current_skin_path = path;
        metadata.craftmaster_current_skin_hash = option.skin_hash || "";
        metadata.craftmaster_skin_name = skinName;
        metadata.skin_name = skinName;
        metadata.craftmaster_player_name = playerName;
        metadata.player_name = playerName;
        metadata.craftmaster_skin_date = skinDate;
        metadata.skin_date = skinDate;
        metadata.description = description;
        metadata.card_description = description;
        metadata.prompt_text = description;
        metadata.skin_picker_description = description;
        metadata["select:skin_picker"] = description;
        metadata.craftmaster_available_skins = this.BuildSkinListForMetadata();
        metadata.craftmaster_skin_asset_count = metadata.craftmaster_available_skins.length;
        return metadata;
    },

    SyncSkinDrivenPanelFields: function (workspace, metadata) {
        metadata = metadata || (workspace && workspace.gCinter && workspace.gCinter.gCurrentControlCard ? workspace.gCinter.gCurrentControlCard.metadata : null) || {};
        var option = this.FindSkinPickerOptionByPath(this.currentSkinPath) || {};
        this.ApplySkinSelectionToMetadata(metadata, option);
        var values = {
            skin: metadata.craftmaster_skin_picker || metadata.skin_picker || metadata.craftmaster_current_skin_path || "",
            skin_picker: metadata.craftmaster_skin_picker || metadata.skin_picker || metadata.craftmaster_current_skin_path || "",
            craftmaster_skin_picker: metadata.craftmaster_skin_picker || "",
            craftmaster_player_name: metadata.craftmaster_player_name || "",
            player_name: metadata.player_name || metadata.craftmaster_player_name || "",
            craftmaster_current_skin_path: metadata.craftmaster_current_skin_path || "",
            craftmaster_skin_name: metadata.craftmaster_skin_name || metadata.skin_name || "",
            craftmaster_skin_asset_count: String(metadata.craftmaster_skin_asset_count || 0),
            description: metadata.description || "",
            title: metadata.title || metadata.card_title || metadata.craftmaster_player_name || "",
            card_title: metadata.card_title || metadata.title || metadata.craftmaster_player_name || "",
            card_type: metadata.cf_card_type || "craftmaster-skin",
            template_name: "CRAFTMASTER-Skin"
        };
        try {
            if (workspace && workspace.panelRenderer && typeof workspace.panelRenderer.setControlValues === "function") {
                workspace.panelRenderer.setControlValues(values);
            }
        } catch (_) { }
        return values;
    },

    RefreshForgeCharacterUI: function (workspace, metadata) {
        // Plugin contract: do not re-enter Forge panel rendering from inside the
        // Skin plugin. Keep the existing 3D scene/render path intact; only sync
        // metadata, visible control values, and request one preview update.
        if (!workspace) return false;
        try {
            var card = workspace.gCinter && workspace.gCinter.gCurrentControlCard ? workspace.gCinter.gCurrentControlCard : null;
            if (card && metadata && card.metadata !== metadata) card.metadata = metadata;
            this.SyncSkinDrivenPanelFields(workspace, (card && card.metadata) || metadata || {});
            if (workspace.controlCardDirty !== undefined) workspace.controlCardDirty = true;
            if (typeof workspace.UpdateGenViewers === "function") {
                workspace.UpdateGenViewers(function () {
                    if (workspace.controlCardDirty !== undefined) workspace.controlCardDirty = false;
                });
            }
            return true;
        } catch (e) {
            console.warn("[CRAFTMASTER-Skin] RefreshForgeCharacterUI failed", e);
            return false;
        }
    },

    GetAllSkinAssetEntries: function () {
        var entries = [];
        var seen = {};
        var self = this;

        function addSkin(skin, source, index) {
            if (!skin) return;
            var path = self.GetSkinPath(skin);
            if (!path) return;
            var key = path.toLowerCase();
            if (seen[key]) return;
            seen[key] = true;

            var hash = String(skin.hash || skin.uuid || skin.id || "").trim();
            var displayName = self.GetSkinDisplayName(skin, index);
            var safeName = displayName.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^_+|_+$/g, "") || ("skin_" + String(index + 1));
            var fileName = (hash || safeName) + ".png";
            if (/\.png$/i.test(path.split("/").pop() || "")) fileName = path.split("/").pop();

            entries.push({
                skin: skin,
                source: source || "skin",
                path: path,
                url: self.BuildCraftMasterAssetURL(path),
                hash: hash,
                displayName: displayName,
                fileName: fileName,
                isCurrent: path === self.NormalizeAssetPath(self.currentSkinPath) || (hash && self.currentSkin && hash === String(self.currentSkin.hash || self.currentSkin.uuid || self.currentSkin.id || ""))
            });
        }

        var skins = Array.isArray(this.skins) ? this.skins : [];
        var players = Array.isArray(this.players) ? this.players : [];

        // Current skin first so legacy artwork fallback remains the rendered skin.
        if (this.currentSkin) addSkin(this.currentSkin, "current", 0);

        for (var p = 0; p < players.length; p++) addSkin(players[p], "player", p);
        for (var s = 0; s < skins.length; s++) addSkin(skins[s], "skin", s);

        return entries;
    },

    GetRenderAssetList: function (artworkURL, metadata, card) {
        var currentURL = this.BuildCraftMasterAssetURL(this.currentSkinPath) || this.GetCharacterArtworkURL(artworkURL);
        if (!currentURL) return [];
        return [{
            key: "craftmaster/skins/current.png",
            id: "craftmaster-current-skin",
            name: "Current Skin",
            path: "craftmaster/skins/current.png",
            type: "image",
            kind: "image",
            mime: "image/png",
            role: "craftmasterCurrentSkin",
            url: currentURL,
            src: currentURL,
            variants: { full: currentURL, preview: currentURL, thumb: currentURL }
        }];
    },

    ShouldInheritCardArtworkForSave: function () {
        // Skin cards must save the rendered character artwork surface.
        // The loaded card's art_original may be stale, and the raw skin atlas is
        // only source material for rendering, not the card artwork itself.
        return false;
    },

    ShouldUseCardAssetAsLegacyArtworkFallback: function () {
        // The skin assets embedded by GetCardAssetsForSave are source skins.
        // They should not become the legacy art_original fallback.
        return false;
    },

    GetCardArtworkBlobForSave: function (workspace, metadata, card) {
        /*
        Skin cards intentionally do not write a bundled artwork/original-art
        asset.  The saved card JPEG itself is the card image, and
        GetCardAssetsForSave(...) embeds the CraftMaster skin source images.

        This avoids carrying stale rendered character artwork forward when a
        Skin card is edited or republished.  Forge already honors
        ShouldInheritCardArtworkForSave() and
        ShouldUseCardAssetAsLegacyArtworkFallback(), so returning null here means
        the Skin card bundle contains the card image, its generated card
        thumbnails, and the skin assets only.
        */
        return Promise.resolve(null);
    },

    GetCardAssetsForSave: function (workspace, metadata, card) {
        var entries = this.GetAllSkinAssetEntries();
        if (!entries.length) {
            console.error("[CRAFTMASTER-Skin][FATAL] no CraftMaster skin assets available for save", {
                currentSkinPath: this.currentSkinPath || "",
                players: Array.isArray(this.players) ? this.players.length : 0,
                skins: Array.isArray(this.skins) ? this.skins.length : 0
            });
            throw new Error("[CRAFTMASTER-Skin][FATAL] no CraftMaster skin assets available for save");
        }
        var assets = [];
        for (var i = 0; i < entries.length; i++) {
            var entry = entries[i];
            if (!entry.url) {
                console.error("[CRAFTMASTER-Skin][FATAL] skin asset has no resolvable URL for save", entry);
                throw new Error("[CRAFTMASTER-Skin][FATAL] skin asset has no resolvable URL for save");
            }
            var assetPath = "craftmaster/skins/" + String(i).padStart(3, "0") + "-" + entry.fileName;
            assets.push({
                key: assetPath,
                id: assetPath,
                name: entry.displayName,
                display_name: entry.displayName,
                path: assetPath,
                filename: entry.fileName,
                type: "image",
                kind: "image",
                mime: "image/png",
                role: entry.isCurrent ? "craftmasterCurrentSkin" : "craftmasterSkin",
                category: "CraftMaster Skins",
                url: entry.url,
                src: entry.url,
                required: entry.isCurrent === true,
                optional: entry.isCurrent !== true,
                source_path: entry.path,
                skin_hash: entry.hash,
                is_current: entry.isCurrent === true,
                variants: { full: entry.url, preview: entry.url, thumb: entry.url }
            });
        }
        if (!assets.length) {
            console.error("[CRAFTMASTER-Skin][FATAL] skin asset scan produced entries but no assets", { entryCount: entries.length });
            throw new Error("[CRAFTMASTER-Skin][FATAL] skin asset scan produced entries but no assets");
        }
        console.log("[CRAFTMASTER-Skin] card skin assets for save", assets.length);
        return assets;
    },

    PrepareSaveMetadata: function (workspace, saveData, card) {
        saveData = saveData || {};
        var metadata = saveData.metadata || (card && card.metadata) || {};
        metadata.template_name = "CRAFTMASTER-Skin";
        metadata.template = "CRAFTMASTER-Skin";
        metadata.template_id = "CRAFTMASTER-Skin";
        metadata.card_category = "craftmaster-skin";
        metadata.cf_card_type = "craftmaster-skin";
        metadata.card_section = "Skin";
        metadata.card_folder = "Skin";
        metadata.kind = "craftmaster-skin";
        metadata.craftmaster_current_skin_path = this.NormalizeAssetPath(metadata.craftmaster_skin_picker || this.currentSkinPath);
        var selectedOption = this.FindSkinPickerOptionByPath(metadata.craftmaster_current_skin_path);
        if (!metadata.craftmaster_current_skin_path || !selectedOption) {
            console.error("[CRAFTMASTER-Skin][FATAL] cannot save CraftMaster Skin card without an authoritative current skin from Players.json", {
                craftmaster_current_skin_path: metadata.craftmaster_current_skin_path || "",
                currentSkinPath: this.currentSkinPath || "",
                availableSkins: this.BuildSkinPickerOptions().length
            });
            throw new Error("[CRAFTMASTER-Skin][FATAL] cannot save CraftMaster Skin card without an authoritative current skin from Players.json");
        }
        this.SelectSkinByPath(selectedOption.value, selectedOption);
        this.ApplySkinSelectionToMetadata(metadata, selectedOption);
        metadata.craftmaster_skin_asset_count = this.GetAllSkinAssetEntries().length;
        var playerName = this.currentSkin ? this.GetSkinDisplayName(this.currentSkin, 0) : String(metadata.player_name || metadata.craftmaster_player_name || "").trim();
        if (playerName) {
            metadata.player_name = playerName;
            metadata.craftmaster_player_name = playerName;
            if (this.IsPlaceholderTitle(metadata.card_title || metadata.title)) {
                metadata.card_title = playerName;
                metadata.title = playerName;
            }
        }
        saveData.metadata = metadata;
        saveData.template_name = "CRAFTMASTER-Skin";
        saveData.template = "CRAFTMASTER-Skin";
        saveData.template_id = "CRAFTMASTER-Skin";
        saveData.card_category = "craftmaster-skin";
        saveData.cf_card_type = "craftmaster-skin";
        saveData.card_section = "Skin";
        saveData.card_folder = "Skin";
        saveData.kind = "craftmaster-skin";
        if (card) {
            card.metadata = metadata;
            card.card_category = "craftmaster-skin";
            card.cf_card_type = "craftmaster-skin";
            card.card_section = "Skin";
            card.card_folder = "Skin";
            card.kind = "craftmaster-skin";
            try { card.json_string = JSON.stringify(metadata || {}); } catch (_) { }
        }
        return saveData;
    },

    OnDeactivate: function () {
        try {
            this.SetTemplateMeshesVisible(true);
            if (this._characterRoot && !this._characterRoot.isDisposed()) this._characterRoot.setEnabled(false);
            if (this._artworkGround && !this._artworkGround.isDisposed()) this._artworkGround.setEnabled(false);
            this.ResetCharacterCardCamera("deactivate");
        } catch (e) {
            console.warn("[CRAFTMASTER-Skin] OnDeactivate failed", e);
        }
    },

    FindTemplateArtworkBounds: function () {
        try {
            var templateSource = this.compositor.ResolveTemplateSource(this.templateURL);
            var cacheKey = templateSource ? templateSource.cacheKey : this.templateURL;
            var template = this.gCinter && this.gCinter.templateCache ? this.gCinter.templateCache[cacheKey] : null;
            if (!template || !Array.isArray(template.layers)) return null;

            if (template.document && template.width == null && template.height == null) {
                template.width = template.document.right - template.document.left;
                template.height = template.document.bottom - template.document.top;
            }

            var exactName = String(this.characterArtworkLayerName || "").trim();
            var exactLayer = null;
            var exactBounds = null;
            var self = this;

            function visit(layer) {
                if (!layer) return;
                var name = String(layer.name || "");
                if (!exactLayer && exactName && name === exactName) {
                    var b = self.compositor.GetLayerBounds ? self.compositor.GetLayerBounds(layer) : null;
                    if ((!b || b.width <= 0 || b.height <= 0) && self.compositor.GetLayerBoundsIncludingChildren) {
                        b = self.compositor.GetLayerBoundsIncludingChildren(layer);
                    }
                    if (b && b.width > 0 && b.height > 0) {
                        exactLayer = layer;
                        exactBounds = b;
                    }
                }
                if (Array.isArray(layer.layers)) {
                    for (var i = 0; i < layer.layers.length; i++) visit(layer.layers[i]);
                }
            }

            for (var i = 0; i < template.layers.length; i++) visit(template.layers[i]);

            if (!exactBounds) {
                console.warn("[CRAFTMASTER-Skin] exact character artwork layer not found", {
                    expectedLayerName: exactName,
                    templateWidth: Number(template.width || 0),
                    templateHeight: Number(template.height || 0)
                });
                if (this.allowCharacterArtworkLayerFallback !== true) return null;
            }

            if (!exactBounds && this.allowCharacterArtworkLayerFallback === true) {
                var best = null;
                function visitFallback(layer) {
                    if (!layer) return;
                    try {
                        if (self.compositor.IsArtworkLayer && self.compositor.IsArtworkLayer(layer)) {
                            var b = self.compositor.GetLayerBounds ? self.compositor.GetLayerBounds(layer) : null;
                            if ((!b || b.width <= 0 || b.height <= 0) && self.compositor.GetLayerBoundsIncludingChildren) {
                                b = self.compositor.GetLayerBoundsIncludingChildren(layer);
                            }
                            if (b && b.width > 0 && b.height > 0) {
                                if (!best || (b.width * b.height) > (best.width * best.height)) best = b;
                            }
                        }
                    } catch (_) { }
                    if (Array.isArray(layer.layers)) {
                        for (var j = 0; j < layer.layers.length; j++) visitFallback(layer.layers[j]);
                    }
                }
                for (var f = 0; f < template.layers.length; f++) visitFallback(template.layers[f]);
                exactBounds = best;
            }

            if (!exactBounds) return null;
            var result = {
                x: exactBounds.x,
                y: exactBounds.y,
                width: exactBounds.width,
                height: exactBounds.height,
                templateWidth: Number(template.width || 0),
                templateHeight: Number(template.height || 0),
                layerName: exactName,
                exactLayer: exactLayer ? true : false
            };
            console.log("[CRAFTMASTER-Skin] artwork bounds resolved from exact layer", result);
            return result;
        } catch (e) {
            console.warn("[CRAFTMASTER-Skin] artwork bounds lookup failed", e);
            return null;
        }
    },

    EnsureCharacterRoot: function () {
        if (!this.scene || !window.BABYLON) return null;
        if (this._characterRoot && !this._characterRoot.isDisposed()) return this._characterRoot;

        var scene = this.scene;
        var root = new BABYLON.TransformNode("CraftMasterCharacterRoot", scene);
        this._characterRoot = root;

        var meshStart = Number(this._characterMeshStartIndex || 0);
        var meshEnd = Number(this._characterMeshEndIndex || (scene.meshes ? scene.meshes.length : 0));
        var transformStart = Number(this._characterTransformStartIndex || 0);
        var transformEnd = Number(this._characterTransformEndIndex || (scene.transformNodes ? scene.transformNodes.length : 0));

        var appended = {};
        for (var m = meshStart; scene.meshes && m < meshEnd; m++) {
            if (scene.meshes[m]) appended[scene.meshes[m].uniqueId] = true;
        }
        for (var t = transformStart; scene.transformNodes && t < transformEnd; t++) {
            var tn = scene.transformNodes[t];
            if (tn && tn !== root) appended[tn.uniqueId] = true;
        }

        function isAppendedParent(node) {
            var p = node ? node.parent : null;
            while (p) {
                if (appended[p.uniqueId]) return true;
                p = p.parent;
            }
            return false;
        }

        for (var ti = transformStart; scene.transformNodes && ti < transformEnd; ti++) {
            var transformNode = scene.transformNodes[ti];
            if (!transformNode || transformNode === root || isAppendedParent(transformNode)) continue;
            transformNode.parent = root;
        }

        for (var mi = meshStart; scene.meshes && mi < meshEnd; mi++) {
            var mesh = scene.meshes[mi];
            if (!mesh || isAppendedParent(mesh)) continue;
            mesh.parent = root;
        }

        console.log("[CRAFTMASTER-Skin] character root created", {
            meshStart: meshStart,
            meshEnd: meshEnd,
            transformStart: transformStart,
            transformEnd: transformEnd
        });
        return root;
    },

    SetTemplateMeshesVisible: function (visible) {
        if (!this.scene || !this.scene.meshes) return;
        var end = Number(this._characterMeshStartIndex || this.scene.meshes.length);
        for (var i = 0; i < end; i++) {
            var mesh = this.scene.meshes[i];
            if (!mesh) continue;
            mesh.setEnabled ? mesh.setEnabled(visible === true) : (mesh.isVisible = visible === true);
        }
    },

    EnsureArtworkGround: function () {
        if (!this.scene || !window.BABYLON) return null;
        if (this._artworkGround && !this._artworkGround.isDisposed()) return this._artworkGround;
        var ground = BABYLON.MeshBuilder.CreateGround("CraftMasterCharacterGround", { width: 3.0, height: 3.0 }, this.scene);
        ground.position.y = -0.02;
        ground.position.z = 0;
        var mat = new BABYLON.StandardMaterial("CraftMasterCharacterGroundMaterial", this.scene);
        mat.diffuseColor = new BABYLON.Color3(0.18, 0.18, 0.18);
        mat.specularColor = new BABYLON.Color3(0.02, 0.02, 0.02);
        ground.material = mat;
        this._artworkGround = ground;
        return ground;
    },

    Clamp: function (value, minValue, maxValue) {
        value = Number(value);
        if (!isFinite(value)) value = 0;
        return Math.max(Number(minValue), Math.min(Number(maxValue), value));
    },

    ApplyCharacterPlacement: function (viewerMode) {
        if (!this.scene || !this.scene.meshes) return;

        var root = this.EnsureCharacterRoot();
        if (!root) return;

        var mode = String(viewerMode || "card").toLowerCase();
        var cardPlacement = this.cardCharacterPlacement || {};
        var artworkPlacement = this.artworkCharacterPlacement || {};
        var ground = this.EnsureArtworkGround();

        if (mode === "artwork") {
            this.SetTemplateMeshesVisible(false);
            if (ground) ground.setEnabled(artworkPlacement.showGround !== false);
            root.setEnabled(true);

            var artworkScale = Number(artworkPlacement.scale || 1.0);
            root.scaling.x = artworkScale;
            root.scaling.y = artworkScale;
            root.scaling.z = artworkScale;
            root.position.x = Number(artworkPlacement.x || 0);
            root.position.y = Number(artworkPlacement.y || 0);
            root.position.z = Number(artworkPlacement.z || 0);
            root.rotation.y = Number(artworkPlacement.rotationY || 0);
            this.CenterViewerCameraOnCharacter(Number(artworkPlacement.cameraYOffset || 0));
            console.log("[CRAFTMASTER-Skin] placed character", { mode: mode, placement: artworkPlacement });
            return;
        }

        this.SetTemplateMeshesVisible(true);
        if (ground) ground.setEnabled(false);
        root.setEnabled(true);

        var scale = Number(cardPlacement.scale || 0.42);
        var x = Number(cardPlacement.x || 0);
        var y = Number(cardPlacement.y || 1.85);
        var z = Number(cardPlacement.z || 0);
        var bounds = cardPlacement.useArtworkBounds === false ? null : this.FindTemplateArtworkBounds();

        if (bounds && bounds.templateWidth > 0 && bounds.templateHeight > 0) {
            var nx = ((bounds.x + bounds.width * 0.5) / bounds.templateWidth) - 0.5;
            var ny = 0.5 - ((bounds.y + bounds.height * 0.5) / bounds.templateHeight);
            x = this.Clamp(Number(cardPlacement.x || 0) + nx * Number(cardPlacement.artworkBoundsXScale || 2.6), Number(cardPlacement.minX || -0.75), Number(cardPlacement.maxX || 0.75));
            y = this.Clamp(Number(cardPlacement.y || 1.85) + ny * Number(cardPlacement.artworkBoundsYScale || 1.8), Number(cardPlacement.minY || 1.35), Number(cardPlacement.maxY || 2.35));
            scale = this.Clamp(
                Math.min(bounds.width / bounds.templateWidth, bounds.height / bounds.templateHeight) * Number(cardPlacement.boundsScaleFactor || 1.7),
                Number(cardPlacement.minScale || 0.30),
                Number(cardPlacement.maxScale || 0.46)
            );
        }

        root.scaling.x = scale;
        root.scaling.y = scale;
        root.scaling.z = scale;
        root.position.x = x;
        root.position.y = y;
        root.position.z = z;
        root.rotation.y = Number(cardPlacement.rotationY || 0);
        console.log("[CRAFTMASTER-Skin] placed character", { mode: mode, x: x, y: y, z: z, scale: scale, rotationY: root.rotation.y, artworkBounds: bounds, placement: cardPlacement });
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
            but the pivot must stay on the real card, not the character/map.
            Reset the viewer camera, explicitly restore the card target from the
            base Card.gltf meshes, then swing the camera alpha by PI.
            */
            if (viewer && typeof viewer.ResetCameraToDefault === "function") {
                try { viewer.ResetCameraToDefault("CRAFTMASTER-Skin facing base " + String(reason || "card")); } catch (_) { }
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
            console.warn("[CRAFTMASTER-Skin] ApplyCraftMasterCardCameraFacing failed", reason || "", e);
            return false;
        }
    },

    ResetCharacterCardCamera: function (reason) {
        try {
            var viewer = this.__cinter3DViewer || (this.gCinter && this.gCinter.g3D) || null;
            var scene = this.scene || (viewer && viewer.scene) || null;
            var camera = (viewer && viewer.camera) || (scene && scene.activeCamera) || null;
            if (!camera || !window.BABYLON) return false;

            // Prefer the viewer's own default camera state if the host has one.
            // Some recent builds have ResetCameraToDefault; older ones do not.
            if (viewer && typeof viewer.ResetCameraToDefault === "function") {
                try {
                    if (viewer.ResetCameraToDefault("CRAFTMASTER-Skin " + String(reason || "card")) !== false) return true;
                } catch (_) { }
            }

            // Hard reset to the base CinterForge card-scene camera from Cinter3D.createScene.
            // Character artwork view is allowed to move the camera, but card mode and
            // deactivation must put it back so control cards and card previews do not
            // inherit the character-centered camera.
            camera.alpha = Math.PI;
            camera.beta = 0;
            camera.radius = 3.14;
            camera.target = new BABYLON.Vector3(0, 0, 0);
            try { camera.position = new BABYLON.Vector3(0, -1, 4.8); } catch (_) { }
            try { camera.setTarget(BABYLON.Vector3.Zero()); } catch (_) { }
            try { if (scene && typeof scene.render === "function") scene.render(); } catch (_) { }
            console.log("[CRAFTMASTER-Skin] reset card camera", reason || "card");
            return true;
        } catch (e) {
            console.warn("[CRAFTMASTER-Skin] reset card camera failed", reason || "", e);
            return false;
        }
    },

    CenterViewerCameraOnCharacter: function (yOffset) {
        try {
            var viewer = this.__cinter3DViewer || (this.gCinter && this.gCinter.g3D) || null;
            if (!viewer || typeof viewer.SetOrbitTargetToMeshBounds !== "function") return false;
            return viewer.SetOrbitTargetToMeshBounds(/CraftMaster|Steve|steve|Alex|alex|Character/i, Number(yOffset || 0));
        } catch (_) {
            return false;
        }
    },





    DrawCharacterSnapshotIntoCardArtwork: function (done) {
        done = typeof done === "function" ? done : function () { };
        try {
            if (!this.scene || !this.compositor) { done(null); return; }
            if (!window.BABYLON) { done(null); return; }

            var engine = this.scene.getEngine ? this.scene.getEngine() : null;
            var canvas = engine && engine.getRenderingCanvas ? engine.getRenderingCanvas() : null;
            if (!engine || !canvas) { done(null); return; }

            var bounds = this.FindTemplateArtworkBounds ? this.FindTemplateArtworkBounds() : null;
            if (!bounds || bounds.width <= 0 || bounds.height <= 0) { done(null); return; }

            var root = this.EnsureCharacterRoot ? this.EnsureCharacterRoot() : this._characterRoot;
            var ground = this._artworkGround || null;
            var camera = this.scene.activeCamera || null;
            if (!root || !camera) { done(null); return; }

            var oldClear = this.scene.clearColor && this.scene.clearColor.clone ? this.scene.clearColor.clone() : this.scene.clearColor;
            var oldAutoClear = this.scene.autoClear;
            var oldGroundEnabled = ground && ground.isEnabled ? ground.isEnabled() : false;
            var oldCanvasWidth = canvas.width;
            var oldCanvasHeight = canvas.height;
            var oldCanvasStyleWidth = canvas.style ? canvas.style.width : "";
            var oldCanvasStyleHeight = canvas.style ? canvas.style.height : "";

            var oldRootPosition = root.position && root.position.clone ? root.position.clone() : null;
            var oldRootScaling = root.scaling && root.scaling.clone ? root.scaling.clone() : null;
            var oldRootRotation = root.rotation && root.rotation.clone ? root.rotation.clone() : null;
            var oldRootEnabled = root.isEnabled ? root.isEnabled() : true;
            var oldActiveCamera = this.scene.activeCamera || camera;
            var oldCameraState = {
                position: camera.position && camera.position.clone ? camera.position.clone() : null,
                target: camera.target && camera.target.clone ? camera.target.clone() : null,
                alpha: camera.alpha,
                beta: camera.beta,
                radius: camera.radius,
                fov: camera.fov,
                minZ: camera.minZ,
                maxZ: camera.maxZ,
                mode: camera.mode,
                orthoLeft: camera.orthoLeft,
                orthoRight: camera.orthoRight,
                orthoTop: camera.orthoTop,
                orthoBottom: camera.orthoBottom
            };

            function restoreAll(self) {
                try { if (self.scene && oldActiveCamera) self.scene.activeCamera = oldActiveCamera; } catch (_) { }
                try {
                    if (oldRootPosition) root.position.copyFrom(oldRootPosition);
                    if (oldRootScaling) root.scaling.copyFrom(oldRootScaling);
                    if (oldRootRotation) root.rotation.copyFrom(oldRootRotation);
                    if (root.setEnabled) root.setEnabled(oldRootEnabled !== false);
                } catch (_) { }
                try {
                    if (camera && oldCameraState) {
                        if (oldCameraState.position && camera.position) camera.position.copyFrom(oldCameraState.position);
                        if (oldCameraState.target && camera.target) camera.target.copyFrom(oldCameraState.target);
                        if (oldCameraState.alpha !== undefined) camera.alpha = oldCameraState.alpha;
                        if (oldCameraState.beta !== undefined) camera.beta = oldCameraState.beta;
                        if (oldCameraState.radius !== undefined) camera.radius = oldCameraState.radius;
                        if (oldCameraState.fov !== undefined) camera.fov = oldCameraState.fov;
                        if (oldCameraState.minZ !== undefined) camera.minZ = oldCameraState.minZ;
                        if (oldCameraState.maxZ !== undefined) camera.maxZ = oldCameraState.maxZ;
                        if (oldCameraState.mode !== undefined) camera.mode = oldCameraState.mode;
                        camera.orthoLeft = oldCameraState.orthoLeft;
                        camera.orthoRight = oldCameraState.orthoRight;
                        camera.orthoTop = oldCameraState.orthoTop;
                        camera.orthoBottom = oldCameraState.orthoBottom;
                    }
                } catch (_) { }
                try { if (self.SetTemplateMeshesVisible) self.SetTemplateMeshesVisible(true); } catch (_) { }
                try { if (ground && ground.setEnabled) ground.setEnabled(oldGroundEnabled); } catch (_) { }
                try { if (oldClear) self.scene.clearColor = oldClear; } catch (_) { }
                try { self.scene.autoClear = oldAutoClear; } catch (_) { }
                try {
                    if (engine && typeof engine.setSize === "function") engine.setSize(oldCanvasWidth, oldCanvasHeight, true);
                    else { canvas.width = oldCanvasWidth; canvas.height = oldCanvasHeight; }
                    if (canvas.style) {
                        canvas.style.width = oldCanvasStyleWidth;
                        canvas.style.height = oldCanvasStyleHeight;
                    }
                } catch (_) { }
                try { self.scene.render(); } catch (_) { }
            }

            this.SetTemplateMeshesVisible(false);
            if (ground && ground.setEnabled) ground.setEnabled(false);
            if (root.setEnabled) root.setEnabled(true);

            // Snapshot placement is isolated from live Forge artwork placement,
            // but it uses the normal card camera path. Do not create a new
            // ArcRotateCamera here: that is what produced the sideways/top-down
            // character. Reset the existing card camera, render, then restore it.
            root.position.x = 0;
            root.position.y = 0;
            root.position.z = 0;
            root.scaling.x = 1;
            root.scaling.y = 1;
            root.scaling.z = 1;
            root.rotation.x = 0;
            // Saved Skin cards render the character through this isolated artwork
            // snapshot path.  Keep the snapshot facing consistent with the normal
            // card placement instead of resetting to the model's raw import yaw,
            // which shows the back of the Minecraft character on the saved card.
            root.rotation.y = Number((this.cardCharacterPlacement && this.cardCharacterPlacement.rotationY) || 0);
            root.rotation.z = 0;
            root.computeWorldMatrix && root.computeWorldMatrix(true);

            var min = new BABYLON.Vector3(Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY);
            var max = new BABYLON.Vector3(Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY);
            var found = false;
            var meshStart = Number(this._characterMeshStartIndex || 0);
            var meshEnd = Number(this._characterMeshEndIndex || (this.scene.meshes ? this.scene.meshes.length : 0));
            for (var i = meshStart; this.scene.meshes && i < meshEnd; i++) {
                var mesh = this.scene.meshes[i];
                if (!mesh || (mesh.isEnabled && !mesh.isEnabled())) continue;
                try {
                    mesh.computeWorldMatrix(true);
                    var bb = mesh.getBoundingInfo && mesh.getBoundingInfo().boundingBox;
                    if (!bb) continue;
                    min = BABYLON.Vector3.Minimize(min, bb.minimumWorld);
                    max = BABYLON.Vector3.Maximize(max, bb.maximumWorld);
                    found = true;
                } catch (_) { }
            }
            if (!found) { restoreAll(this); done(null); return; }

            var center = min.add(max).scale(0.5);
            var size = max.subtract(min);
            var aspect = bounds.width / bounds.height;
            var fov = Number(camera.fov || 0.8);
            var fill = 0.82;
            var distY = (size.y / fill) / (2 * Math.tan(fov * 0.5));
            var distX = (size.x / fill) / (2 * Math.tan(fov * 0.5) * aspect);
            var radius = Math.max(distY, distX, 0.5) * 1.05;
            var snapshotTarget = center.clone();

            try {
                if (this.scene && oldActiveCamera) this.scene.activeCamera = oldActiveCamera;
                camera = this.scene.activeCamera || camera;
                camera.mode = BABYLON.Camera.PERSPECTIVE_CAMERA;
                camera.fov = fov;
                camera.minZ = 0.01;
                camera.maxZ = 1000;

                if (camera.alpha !== undefined && camera.beta !== undefined && camera.radius !== undefined) {
                    camera.alpha = 0;
                    camera.beta = Math.PI / 2;
                    camera.radius = radius;
                    camera.target = snapshotTarget.clone ? snapshotTarget.clone() : snapshotTarget;
                    if (camera.setTarget) camera.setTarget(snapshotTarget);
                } else {
                    camera.position = new BABYLON.Vector3(snapshotTarget.x, snapshotTarget.y, snapshotTarget.z + radius);
                    if (camera.setTarget) camera.setTarget(snapshotTarget);
                }
            } catch (_) { }

            if (BABYLON.Color4) this.scene.clearColor = new BABYLON.Color4(0, 0, 0, 0);
            this.scene.autoClear = true;

            var renderW = Math.max(64, Math.round(bounds.width));
            var renderH = Math.max(64, Math.round(bounds.height));
            try {
                if (typeof engine.setSize === "function") engine.setSize(renderW, renderH, true);
                else { canvas.width = renderW; canvas.height = renderH; }
            } catch (_) { }

            try {
                if (engine && typeof engine.clear === "function" && BABYLON.Color4) {
                    engine.clear(new BABYLON.Color4(0, 0, 0, 0), true, true, true);
                }
            } catch (_) { }
            this.scene.render();

            var characterSurface = document.createElement("canvas");
            characterSurface.width = canvas.width;
            characterSurface.height = canvas.height;
            var surfaceCtx = characterSurface.getContext("2d");
            if (surfaceCtx) {
                // Do not flip here. CinterCompositor/BeginComposite owns the texture
                // Y-axis correction. Flipping this surface here makes only the
                // character upside down while the rest of the card remains correct.
                surfaceCtx.drawImage(canvas, 0, 0);
            }

            console.log("[CRAFTMASTER-Skin] rendered character artwork surface", {
                artworkBounds: bounds,
                renderW: renderW,
                renderH: renderH,
                center: center,
                size: size,
                radius: radius,
                snapshotTarget: snapshotTarget,
                flipped: false,
                camera: "existing-card-camera-reset"
            });

            restoreAll(this);
            done(characterSurface);
            return;
        } catch (e) {
            console.warn("[CRAFTMASTER-Skin] failed to render character artwork surface", e);
        }
        done(null);
    },


    LoadCharacterGLTF: function (gltfURL, binURL, callback) {
        var self = this
        var cinter = this.gCinter
        cinter.DownloadItem(gltfURL, gltfURL, "arraybuffer", (gltfBytes) => {

            cinter.DownloadItem(binURL, binURL, "arraybuffer", (binBytes) => {
                try {
                    // Create ONE per-instance glTF blob URL that already contains the BIN
                    var self2 = self
                    const gltf = JSON.parse(cinter.g3D.ArrayBufferToSanitizedJsonText(gltfBytes));
                    console.log("BIN bytes", new Uint8Array(binBytes).byteLength, "expected", gltf.buffers[0].byteLength);

                    self.characterDataURL = cinter.g3D.MakeSingleFileGltfBlobUrl(gltfBytes, binBytes);
                    cinter.g3D.MakeSelfContainedGltfUrl_NoAwait(cinter, gltfURL, gltfBytes, binBytes, (finalGltfUrl) => {
                        self2.characterDataURL = finalGltfUrl;
                        BABYLON.SceneLoader.AppendAsync(
                            "",
                            self2.characterDataURL,
                            self2.scene,
                            (evt) => {
                                if (evt?.lengthComputable) console.log("GLTF progress:", evt.loaded, "/", evt.total);
                                else if (evt) console.log("GLTF progress:", evt.loaded);
                            },
                            ".gltf"
                        ).then(() => {
                            callback?.(self2.scene);
                        }).catch((err) => {
                            console.error(" AppendSceneAsync rejected:", err);
                        });

                    });
                } catch (e) {
                    console.error("Failed to build single-file glTF:", e);
                }
            });
        });

    },
    Load: function (scene, templateURL, artworkURL, callback_i) {
        var callback = callback_i

        // The plugin object is a singleton, but Forge/Collection create different
        // Cinter3D scenes.  Do not carry appended-character state from one scene into
        // another; otherwise returning from Collection can think Steve is already
        // appended and skip the actual character/card render for the new viewer.
        if (this._loadedScene !== scene) {
            this._loadedScene = scene
            this._characterGltfLoaded = false
            this._characterGltfLoading = false
            this._pendingLoadCallbacks = []
            this._characterRoot = null
            this._artworkGround = null
            this._characterMeshStartIndex = 0
            this._characterMeshEndIndex = 0
            this._characterTransformStartIndex = 0
            this._characterTransformEndIndex = 0
        }

        this.scene = scene
        this.templateURL = templateURL
        this.artworkURL = artworkURL

        if (scene != undefined && scene.materials != undefined && scene.materials.length > 0) {
            var gltfURL = "./Assets/3D/CraftMasterCharacter/steve.gltf"
            var binURL = "./Assets/3D/CraftMasterCharacter/steve.bin"
            var self = this
            self.characterScene = scene

            var characterArtworkURL = self.GetCharacterArtworkURL(artworkURL)
            console.log("[CRAFTMASTER-Skin] Load artworkURL", artworkURL, "characterArtworkURL", characterArtworkURL)
            self.ApplyCurrentSkinMetadata();

            self.compositor.DownloadTemplate(self.gCinter, templateURL, characterArtworkURL, (artwork_image_i) => {
                var artwork_image = artwork_image_i

                // Forge can render this template in both card and artwork passes.
                // Append the character asset at most once per scene; otherwise we get duplicate Steves.
                if (self._characterGltfLoaded === true) {
                    if (callback) callback(artwork_image)
                    return
                }

                if (self._characterGltfLoading === true) {
                    self._pendingLoadCallbacks = self._pendingLoadCallbacks || []
                    self._pendingLoadCallbacks.push(function () {
                        if (callback) callback(artwork_image)
                    })
                    return
                }

                self._characterGltfLoading = true
                self._pendingLoadCallbacks = self._pendingLoadCallbacks || []

                var meshCountBefore = self.scene && self.scene.meshes ? self.scene.meshes.length : 0
                var transformCountBefore = self.scene && self.scene.transformNodes ? self.scene.transformNodes.length : 0
                self.LoadCharacterGLTF(gltfURL, binURL, (scene) => {
                    self._characterGltfLoading = false
                    self._characterGltfLoaded = true
                    self._characterMeshStartIndex = meshCountBefore
                    self._characterMeshEndIndex = self.scene && self.scene.meshes ? self.scene.meshes.length : meshCountBefore
                    self._characterTransformStartIndex = transformCountBefore
                    self._characterTransformEndIndex = self.scene && self.scene.transformNodes ? self.scene.transformNodes.length : transformCountBefore
                    console.log("[CRAFTMASTER-Skin] appended character meshes", self._characterMeshStartIndex, self._characterMeshEndIndex, "transforms", self._characterTransformStartIndex, self._characterTransformEndIndex)
                    self.ApplyCharacterPlacement("card")

                    if (callback) callback(artwork_image)

                    var pending = self._pendingLoadCallbacks || []
                    self._pendingLoadCallbacks = []
                    for (var i = 0; i < pending.length; i++) {
                        try { pending[i]() } catch (e) { console.warn("[CRAFTMASTER-Skin] pending load callback failed", e) }
                    }
                })
            })
        }
    },

    ApplyExactSkinTexture: function (scene, textureIndex, image) {
        if (!scene || !image || !window.BABYLON) return false;

        var width = Number(image.naturalWidth || image.videoWidth || image.width || 0);
        var height = Number(image.naturalHeight || image.videoHeight || image.height || 0);

        if (!isFinite(width) || width <= 0) width = 64;
        if (!isFinite(height) || height <= 0) height = 64;

        width = Math.max(1, Math.round(width));
        height = Math.max(1, Math.round(height));

        var texture = null;
        try {
            texture = new BABYLON.DynamicTexture(
                "craftmasterCharacterSkinTexture_" + Date.now() + "_" + Math.floor(Math.random() * 1000000),
                { width: width, height: height },
                scene,
                false,
                BABYLON.Texture.NEAREST_SAMPLINGMODE
            );
            texture.__craftmasterExactSkinTexture = true;
            texture.hasAlpha = true;
            texture.wrapU = BABYLON.Texture.CLAMP_ADDRESSMODE;
            texture.wrapV = BABYLON.Texture.CLAMP_ADDRESSMODE;
            texture.updateSamplingMode(BABYLON.Texture.NEAREST_SAMPLINGMODE);
        } catch (e) {
            console.warn("[CRAFTMASTER-Skin] exact skin texture create failed", e);
            return false;
        }

        var ctx = texture.getContext ? texture.getContext() : null;
        if (!ctx) {
            try { texture.dispose && texture.dispose(); } catch (_) { }
            return false;
        }

        try {
            /*
            Always draw into a brand-new DynamicTexture and assign that texture to
            every material used by the appended character meshes.  Reusing a
            material-index texture was not enough: some skins have transparent
            overlay pixels, and some glTF imports expose multiple skin materials.
            A fresh exact-size texture plus material-wide replacement guarantees
            the new skin fully replaces the previous selection.
            */
            var canvas = ctx.canvas || null;
            var clearWidth = canvas && canvas.width ? Number(canvas.width) : width;
            var clearHeight = canvas && canvas.height ? Number(canvas.height) : height;
            if (!isFinite(clearWidth) || clearWidth <= 0) clearWidth = width;
            if (!isFinite(clearHeight) || clearHeight <= 0) clearHeight = height;

            ctx.save();
            ctx.setTransform(1, 0, 0, 1, 0, 0);
            ctx.globalAlpha = 1.0;
            ctx.globalCompositeOperation = "copy";
            ctx.imageSmoothingEnabled = false;
            if (ctx.mozImageSmoothingEnabled !== undefined) ctx.mozImageSmoothingEnabled = false;
            if (ctx.webkitImageSmoothingEnabled !== undefined) ctx.webkitImageSmoothingEnabled = false;
            if (ctx.msImageSmoothingEnabled !== undefined) ctx.msImageSmoothingEnabled = false;
            ctx.clearRect(0, 0, clearWidth, clearHeight);
            ctx.drawImage(image, 0, 0, width, height);
            ctx.restore();
            texture.update(false);
        } catch (e) {
            try { ctx.restore(); } catch (_) { }
            try { texture.dispose && texture.dispose(); } catch (_) { }
            console.warn("[CRAFTMASTER-Skin] exact skin texture upload failed", e);
            return false;
        }

        var materials = [];
        var seen = {};
        function addMaterial(mat) {
            if (!mat) return;
            var id = mat.uniqueId != null ? String(mat.uniqueId) : (mat.id || mat.name || String(materials.length));
            if (seen[id]) return;
            seen[id] = true;
            materials.push(mat);
        }

        var meshStart = Number(this._characterMeshStartIndex || 0);
        var meshEnd = Number(this._characterMeshEndIndex || (scene.meshes ? scene.meshes.length : 0));
        for (var mi = meshStart; scene.meshes && mi < meshEnd; mi++) {
            var mesh = scene.meshes[mi];
            if (!mesh) continue;
            var mat = mesh.material || null;
            if (mat && mat.subMaterials && mat.subMaterials.length) {
                for (var si = 0; si < mat.subMaterials.length; si++) addMaterial(mat.subMaterials[si]);
            } else {
                addMaterial(mat);
            }
        }

        if (!materials.length && scene.materials && scene.materials[textureIndex]) {
            addMaterial(scene.materials[textureIndex]);
        }

        var oldTextures = [];
        function rememberTexture(t) {
            if (!t || t === texture || t.__craftmasterExactSkinTexture !== true) return;
            if (oldTextures.indexOf(t) < 0) oldTextures.push(t);
        }

        for (var i = 0; i < materials.length; i++) {
            var material = materials[i];
            try {
                rememberTexture(material.albedoTexture);
                rememberTexture(material.diffuseTexture);
                if (material.albedoTexture !== undefined) material.albedoTexture = texture;
                if (material.diffuseTexture !== undefined) material.diffuseTexture = texture;
                if (material.emissiveTexture !== undefined && material.emissiveTexture && material.emissiveTexture.__craftmasterExactSkinTexture === true) material.emissiveTexture = null;
                if (material.opacityTexture !== undefined && material.opacityTexture && material.opacityTexture.__craftmasterExactSkinTexture === true) material.opacityTexture = null;
                if (material.useAlphaFromAlbedoTexture !== undefined) material.useAlphaFromAlbedoTexture = true;
                if (material.hasAlpha !== undefined) material.hasAlpha = true;
                if (material.markAsDirty) material.markAsDirty(BABYLON.Material.TextureDirtyFlag);
            } catch (assignError) {
                console.warn("[CRAFTMASTER-Skin] material skin assignment failed", assignError);
            }
        }

        for (var oi = 0; oi < oldTextures.length; oi++) {
            try { oldTextures[oi].dispose && oldTextures[oi].dispose(); } catch (_) { }
        }

        try { if (scene && typeof scene.render === "function") scene.render(); } catch (_) { }
        return materials.length > 0;
    },

    RenderSceneCanvasToJpeg: function (callback) {
        try {
            if (!this.scene || !this.scene.getEngine) {
                if (callback) callback(null);
                return;
            }

            var engine = this.scene.getEngine();
            var canvas = engine && engine.getRenderingCanvas ? engine.getRenderingCanvas() : null;
            if (!canvas || !canvas.toBlob) {
                if (callback) callback(null);
                return;
            }

            // Force one synchronous render before reading the canvas.  This is the
            // important distinction for Skin cards: the final card image should
            // be the actual 3D card render, with the character in front of the card,
            // not a 2D compositor pass with the raw skin texture in the artwork slot.
            try { this.scene.render(); } catch (_) { }

            canvas.toBlob(function (blob) {
                if (callback) callback(blob || null);
            }, "image/jpeg", 0.92);
        } catch (e) {
            console.error("[CRAFTMASTER-Skin] RenderSceneCanvasToJpeg failed", e);
            if (callback) callback(null);
        }
    },

    Render: function (viewerMode, artwork_image, renderBindings, callback) {
        if (typeof renderBindings === "function" && callback === undefined) {
            callback = renderBindings;
            renderBindings = null;
        }

        var self = this;
        var mode = String(viewerMode || "card").toLowerCase();

        self.ApplyCharacterPlacement(mode);
        if (mode === "card") {
            self.ResetCharacterCardCamera("render-card");
            if (self.ApplyCraftMasterCardCameraFacing) self.ApplyCraftMasterCardCameraFacing("render-card");
        }

        // The selected skin is for the 3D character material only.  It must not be
        // used as the template artwork, otherwise the saved card shows the raw
        // Minecraft skin atlas.  The model UVs handle the skin mapping.
        // IMPORTANT: Minecraft skins are tiny pixel art atlases.  Do not run them
        // through the generic card compositor path or through a scaled/mipmapped
        // texture.  Upload the skin as an exact-size DynamicTexture and force
        // nearest-neighbor sampling so the model stays sharp.
        if (self.scene && self.scene.materials && self.scene.materials.length > 3 && artwork_image) {
            self.ApplyExactSkinTexture(self.scene, 3, artwork_image);
        }

        if (mode === "card") {
            // Render the 3D character into an artwork-sized image first, then let
            // the normal compositor place that image into the exact artwork layer.
            // This keeps the character inside the real template layer order instead
            // of drawing it over text/frame layers after the card is finished.
            self.DrawCharacterSnapshotIntoCardArtwork(function (characterArtworkImage) {
                self.compositor.DrawCardToTexture(self.scene, 0, self.templateURL, characterArtworkImage || null, renderBindings || null);
                self.compositor.GetComposite("image/jpeg", 0.92).then(
                    function (blob) {
                        try {
                            // Export/capture temporarily changes scene/camera/canvas size.
                            // Nudge the live scene once after the JPEG has been read so
                            // Forge is not left showing the transient capture state.
                            if (self.scene && typeof self.scene.render === "function") {
                                setTimeout(function () { try { self.scene.render(); } catch (_) { } }, 0);
                            }
                        } catch (_) { }
                        if (callback) callback(blob);
                    },
                    function (error) {
                        console.error("[CRAFTMASTER-Skin] card composite export failed", error);
                        if (callback) callback(null);
                    }
                );
            });
            return;
        }

        if (mode === "artwork") {
            // Artwork view is the live 3D character on a simple ground plane.
            self.RenderSceneCanvasToJpeg(function (blob) {
                if (callback) callback(blob);
            });
            return;
        }

        self.RenderSceneCanvasToJpeg(function (blob) {
            if (callback) callback(blob);
        });
    },
    DrawMapImageToTexture: function (scene, textureIndex, image) {
        if (!scene || !scene.materials || !scene.materials[textureIndex] || !image) return;

        var mat = scene.materials[textureIndex];

        if (!mat.albedoTexture) {
            mat.albedoTexture = new BABYLON.DynamicTexture(
                "craftmasterMapTexture",
                { width: image.width, height: image.height },
                scene,
                false
            );
        }

        var tex = mat.albedoTexture;
        var ctx = tex.getContext();
        var canvas = tex.getSize();

        ctx.save();

        // Local-only map correction. Does not affect card compositor/saves.
        ctx.setTransform(-1, 0, 0, 1, canvas.width, 0);
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(image, 0, 0, canvas.width, canvas.height);

        ctx.restore();
        tex.update();
    },
    HandleHover(pickResult) {

        if (pickResult) {
            // Direct 3D World Coordinates
            const worldCoords = pickResult.pickedPoint;
            if (this.debugPointer === true) console.log("3D Position:", worldCoords.x, worldCoords.y, worldCoords.z);

            // Texture (UV) Coordinates
            const uvCoords = pickResult.getTextureCoordinates();
            if (this.debugPointer === true) console.log("UV Position:", uvCoords.x, uvCoords.y);

            // If you need Local Coordinates instead of World:
            const meshMatrix = pickResult.pickedMesh.getWorldMatrix();
            const invMatrix = meshMatrix.clone().invert();
            const localCoords = BABYLON.Vector3.TransformCoordinates(worldCoords, invMatrix);
            if (this.debugPointer === true) console.log("Local Position:", localCoords);
        }

    },
    HandleClick(pickResult) {
        if (pickResult) {
            // Direct 3D World Coordinates
            const worldCoords = pickResult.pickedPoint;
            if (this.debugPointer === true) console.log("3D Position:", worldCoords.x, worldCoords.y, worldCoords.z);

            // Texture (UV) Coordinates
            const uvCoords = pickResult.getTextureCoordinates();
            if (this.debugPointer === true) console.log("UV Position:", uvCoords.x, uvCoords.y);

            // If you need Local Coordinates instead of World:
            const meshMatrix = pickResult.pickedMesh.getWorldMatrix();
            const invMatrix = meshMatrix.clone().invert();
            const localCoords = BABYLON.Vector3.TransformCoordinates(worldCoords, invMatrix);
            if (this.debugPointer === true) console.log("Local Position:", localCoords);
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

var gCraftmasterSkinPlugin = new CraftmasterSkinPlugin(Cinter)
Cinter.RegisterCinterForgePlugin("CRAFTMASTER-Skin", gCraftmasterSkinPlugin);

/* Register CraftMaster Skin session contract with Cinter. */
(function (global) {
    function register() {
        var cinter = global.Cinter;
        if (!cinter || typeof cinter.RegisterForgeSessionType !== "function") return false;
        cinter.RegisterForgeSessionType({
            id: "craftmaster-skin",
            defaultTemplate: "CRAFTMASTER-Skin",
            templatePrefixes: ["CRAFTMASTER-Skin"],
            textTokens: ["craftmaster-skin", "craftmaster skin", "skin", "player"],
            prepareCard: function (card) {
                card.metadata = card.metadata || {};
                card.card_category = "craftmaster-skin";
                card.cf_card_type = "craftmaster-skin";
                card.metadata.card_category = "craftmaster-skin";
                card.metadata.cf_card_type = "craftmaster-skin";
                card.metadata.card_section = "Skin";
                card.metadata.card_folder = "Skin";
                card.metadata.kind = "craftmaster-skin";
                card.card_section = "Skin";
                card.card_folder = "Skin";
                card.kind = "craftmaster-skin";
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
                        console.warn("[CRAFTMASTER-Skin] preparePlugin failed", e);
                        finish();
                    }
                });
            }
        });
        return true;
    }
    if (!register()) setTimeout(register, 0);
})(typeof window !== "undefined" ? window : this);
