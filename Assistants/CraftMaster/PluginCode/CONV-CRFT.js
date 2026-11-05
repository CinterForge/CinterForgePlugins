/*
CONV template host plugin.

One implementation serves CONV-CINTER, CONV-SCRY, CONV-YGDB, and CONV-PTCG.
The PSDs may be copies of the same control-card layout, but the card identity is
first-class CONV: folder/type/UCI are CONV and the subtype is conv_type.
*/
(function () {
    var global = (function () { return this; }).call();
    global.CraftmasterConversationPlugin = global.CraftmasterConversationPlugin || function () { };
})();

CraftmasterConversationPlugin = function (cinter) {
    this.gCinter = cinter;
    this.compositor = new CinterCompositor(cinter);
    this.compositor.initialize("CraftmasterConversationPlugin");
};

CraftmasterConversationPlugin.Configs = {
    "CONV-CINTER": { label: "Cinter", title: "Cinter Conversation", rag: "CFHELP", data: "CNTR", game: "cinter", ragEnabled: false, pack: "CFHELP.strategy.v1" },
    "CONV-SCRY": { label: "Magic", title: "Magic Conversation", rag: "WIZCST", data: "SCRY", game: "magic", ragEnabled: true, pack: "WIZCST.strategy.v1" },
    "CONV-YGDB": { label: "Yu-Gi-Oh!", title: "Yu-Gi-Oh! Conversation", rag: "KONAMI", data: "YGDB", game: "yugioh", ragEnabled: true, pack: "KONAMI.strategy.v1" },
    "CONV-PTCG": { label: "Pokemon", title: "Pokemon Conversation", rag: "POKEMN", data: "PTCG", game: "pokemon", ragEnabled: true, pack: "POKEMN.strategy.v1" },
    "CONV-CRFT": { label: "Minecraft", title: "Minecraft Conversation", rag: "MOJANG", data: "CRFT", game: "minecraft", ragEnabled: true, pack: "MOJANG.strategy.v1" }
};


CraftmasterConversationPlugin.prototype = {
    constructor: CraftmasterConversationPlugin,

    Initialize: function (callback) {
        if (typeof callback === "function") callback();
    },

    NormalizeTemplateName: function (templateName) {
        var name = String(templateName || (this.gCinter && this.gCinter.gCurrentTemplateName) || "CONV-CRFT").trim().toUpperCase();
        return CraftmasterConversationPlugin.Configs[name] ? name : "CONV-CRFT";
    },

    GetConfig: function (templateName) {
        return CraftmasterConversationPlugin.Configs[this.NormalizeTemplateName(templateName)] || CraftmasterConversationPlugin.Configs["CONV-CRFT"];
    },

    GetHostConfig: function (templateName) {
        var plugin = this;
        var template = this.NormalizeTemplateName(templateName);
        return {
            identityContract: {
                cf_card_type: "conversation-card",
                uci_type_code: "CONV",
                card_category: "CONV",
                card_section: "CONV",
                card_folder: "CONV",
                kind: "conversation",
                card_session_type: "conversation"
            },
            fieldContract: {
                mainTextRole: "summary",
                commitTextField: function (kind, value, metadata) {
                    metadata = metadata || {};
                    var text = value == null ? "" : String(value);
                    if (kind === "title") {
                        metadata.title = text;
                        metadata.card_title = text;
                        metadata.conversation_title = text;
                    } else if (kind === "prompt" || kind === "summary") {
                        metadata.summary = text;
                        metadata.conversation_summary = text;
                        metadata.prompt = text;
                        metadata.prompt_text = text;
                    }
                    return metadata;
                }
            },
            forgeUI: {
                stylesheet: "forge-ui.css",
                editableRangeInputs: false,
                titleActions: true,
                seedActions: false,
                promptActions: true,
                panel: {
                    excludeSections: ["background", "backgrounds", "artwork", "artwork-framed", "image", "images", "image file"],
                    reverseOrder: false,
                    reverseControls: false,
                    filterGeneratedImageSections: false
                }
            },
            runtimeSources: {
                generative_models: {
                    url: "generative_models.json",
                    parser: this.ParseGenerativeModelsSource.bind(this)
                }
            },
            prepareSaveMetadata: function (workspace, saveData, card) { return plugin.PrepareSaveMetadata(workspace, saveData, card, template); },
            onPopulateUI: function () { return true; },
            actionBar: [],
            operations: {}
        };
    },

    ParseGenerativeModelsSource: function (payload) {
        var data = payload;
        if (typeof payload === "string") {
            try { data = JSON.parse(payload); } catch (_) { data = {}; }
        }
        var options = [];
        (data.buckets || []).forEach(function (bucket) {
            (bucket.models || []).forEach(function (m) {
                if (String(m.selection_kind || "").toLowerCase() !== "llm") return;
                options.push(Object.assign({}, m, {
                    value: m.id || m.value || m.name,
                    label: m.name || m.id || m.value,
                    selection_kind: "llm"
                }));
            });
        });
        return options;
    },

    PrepareSaveMetadata: function (workspace, saveData, card, templateName) {
        saveData = saveData || {};
        var metadata = saveData.metadata || (card && card.metadata) || saveData;
        if (!metadata || typeof metadata !== "object") metadata = {};

        var template = this.NormalizeTemplateName(templateName || metadata.template_name || metadata.template);
        var cfg = this.GetConfig(template);

        metadata.card_type = "CONV";
        metadata.uci_type_code = "CONV";
        metadata.cf_card_type = "conversation-card";
        metadata.kind = "conversation";
        metadata.card_category = "CONV";
        metadata.card_section = "CONV";
        metadata.card_folder = "CONV";
        metadata.card_session_type = "conversation";
        metadata.template_name = template;
        metadata.template = template;
        metadata.template_id = template;
        metadata.templateId = template;
        metadata.conv_type = template;
        metadata.workspace = "Cinter";

        metadata.rag_publisher = metadata.rag_publisher || cfg.rag;
        metadata.rag_name = metadata.rag_name || cfg.rag;
        metadata.data_code = metadata.data_code || cfg.data;
        metadata.data = metadata.data || cfg.data;
        metadata.game = metadata.game || cfg.game;
        metadata.rag_enabled = metadata.rag_enabled != null ? metadata.rag_enabled : (cfg.ragEnabled ? "1" : "0");
        metadata.rag_pack_ids = metadata.rag_pack_ids || cfg.pack;
        metadata.title = metadata.title || metadata.conversation_title || cfg.title;
        metadata.card_title = metadata.card_title || metadata.title;
        metadata.summary = metadata.summary || metadata.conversation_summary || "Saved Cinter conversation";
        metadata.prompt = metadata.prompt || metadata.summary;
        metadata.prompt_text = metadata.prompt_text || metadata.prompt;
        metadata.artwork_asset = metadata.artwork_asset || "ArtworkPlaceholder";

        /*
        The legacy control PSD layer named "Number" should render the allocated
        UCI/card number.  Do not set it here unless no allocator has populated it.
        */
        if (!metadata.number && metadata.uci) {
            var tail = String(metadata.uci).split("#")[1] || "";
            metadata.number = tail ? tail.slice(0, -2) : "";
        }

        saveData.metadata = metadata;
        saveData.card_category = metadata.card_category;
        saveData.card_section = metadata.card_section;
        saveData.card_folder = metadata.card_folder;
        saveData.cf_card_type = metadata.cf_card_type;
        saveData.kind = metadata.kind;
        saveData.template_name = template;
        saveData.template = template;
        saveData.template_id = template;
        saveData.templateId = template;

        if (card) {
            card.metadata = metadata;
            card.card_type = "CONV";
            card.cf_card_type = metadata.cf_card_type;
            card.kind = metadata.kind;
            card.card_category = metadata.card_category;
            card.card_section = metadata.card_section;
            card.card_folder = metadata.card_folder;
            card.card_session_type = metadata.card_session_type;
            try { card.json_string = JSON.stringify(metadata || {}); } catch (_) { }
        }
        return saveData;
    },

    GetCardPropertyAliases: function () {
        return {
            "Name Plate Text Area": ["conversation_title", "title", "card_title"],
            "Title": ["conversation_title", "title", "card_title"],
            "Title (text)": ["conversation_title", "title", "card_title"],
            "Title (display)": ["conversation_title", "title", "card_title"],
            "Number": ["number", "uci_number", "card_number"],
            "Number (display)": ["number", "uci_number", "card_number"],
            "Photorealistic": ["llm_model_name", "model_name", "model_id"],
            "Model Name": ["llm_model_name", "model_name", "model_id"],
            "Model Name (display)": ["llm_model_name", "model_name", "model_id"],
            "Model Preset": ["llm_model_name", "model_name", "model_id"],
            "Model Preset (select:generative_models)": ["llm_model_name", "model_name", "model_id"],
            "Prompt textarea": ["conversation_summary", "summary", "prompt_text", "prompt"],
            "Prompt": ["conversation_summary", "summary", "prompt_text", "prompt"],
            "Saved Cinter Conversation": ["conversation_summary", "summary", "prompt_text", "prompt"],
            "Saved Cinter Conversation (textarea)": ["conversation_summary", "summary", "prompt_text", "prompt"],
            "Seed 99999": ["rag_publisher", "rag_name"],
            "Seed": ["rag_publisher", "rag_name"],
            "RAG Name": ["rag_publisher", "rag_name"],
            "RAG Name (display)": ["rag_publisher", "rag_name"],
            "RAG Label": ["rag_label"],
            "Steps 100": ["data_code", "data"],
            "Steps": ["data_code", "data"],
            "Data Source": ["data_code", "data"],
            "Data Source (display)": ["data_code", "data"],
            "Data Label": ["data_label"],
            "Match 100": ["conversation_length", "length"],
            "Match": ["conversation_length", "length"],
            "Conversation Length": ["conversation_length", "length"],
            "Conversation Length (display)": ["conversation_length", "length"],
            "Conversation Length Label": ["conversation_length_label"],
            "UCI": ["uci"],
            "UCI (display)": ["uci"],
            "Machine Name": ["machine_name", "machineName"],
            "Machine Name (text)": ["machine_name", "machineName"]
        };
    },
    ResolveCardProperty: function (propName, metadata) {
        metadata = metadata || {};
        var aliases = this.GetCardPropertyAliases();
        var names = aliases[propName] || aliases[String(propName || "").trim()] || [propName];
        for (var i = 0; i < names.length; i++) {
            var value = metadata[names[i]];
            if (value !== undefined && value !== null && String(value) !== "") return String(value);
        }
        return "";
    },

    Load: function (scene, templateURL, artworkURL, callback) {
        // Cinter3D expects every render plugin to expose Load().  Keep this
        // as a thin adapter to the existing viewer initialization path so
        // CONV cards use the same compositor flow as the other template
        // plugins and never fall back to a blank/custom-rendered card.
        return this.InitializeViewer(scene, templateURL, artworkURL, callback);
    },

    InitializeViewer: function (scene, templateURL, artworkURL, callback) {
        this.scene = scene;
        this.templateURL = templateURL;
        this.artworkURL = artworkURL;
        if (scene && scene.materials && scene.materials.length > 0) {
            this.compositor.DownloadTemplate(this.gCinter, templateURL, artworkURL, function (artwork_image) {
                if (callback) callback(artwork_image || null);
            });
        } else if (callback) callback(null);
    },

    Render: function (viewerMode, artwork_image, renderBindings, callback) {
        if (typeof renderBindings === "function" && callback === undefined) {
            callback = renderBindings;
            renderBindings = null;
        }

        // Render through the shared compositor.  The active render bindings are
        // kept on Cinter by RenderCardWithTemplateAsync so text layers resolve via
        // Cinter.GetCardProperty / plugin aliases, just like Forge-rendered cards.
        if (viewerMode === "artwork" && artwork_image) {
            this.compositor.DrawImageToTexture(this.scene, 0, artwork_image);
        } else {
            this.compositor.DrawCardToTexture(this.scene, 0, this.templateURL, artwork_image || null, renderBindings || null);
        }
        this.compositor.GetComposite("image/jpeg").then(function (jpeg_data) {
            if (callback) callback(jpeg_data);
        }, function () { if (callback) callback(null); });
    }
};

(function (global) {
    function register() {
        var cinter = global.Cinter;
        if (!cinter || typeof cinter.RegisterCinterForgePlugin !== "function") return false;
        ["CONV-CRFT"].forEach(function (name) {
            cinter.RegisterCinterForgePlugin(name, new CraftmasterConversationPlugin(cinter));
        });
        if (typeof cinter.RegisterForgeSessionType === "function") {
            cinter.RegisterForgeSessionType({
                id: "conversation-craftmaster",
                defaultTemplate: "CONV-CRFT",
                templateNames: ["CONV-CRFT"],
                templatePrefixes: ["CONV-CRFT"],
                textTokens: ["craftmaster conversation", "minecraft conversation", "conv-crft"],
                prepareCard: function (card) {
                    card.metadata = card.metadata || {};
                    // Preserve the owning conversation session independently of the generic CONV type.
                    card.card_session_type = "conversation-craftmaster";
                    card.metadata.card_session_type = "conversation-craftmaster";
                    card.card_type = "CONV";
                    card.cf_card_type = "conversation-card";
                    card.kind = "conversation";
                    card.metadata.card_type = "CONV";
                    card.metadata.cf_card_type = "conversation-card";
                    card.metadata.kind = "conversation";
                    return card;
                }
            });
        }
        return true;
    }
    if (!register()) setTimeout(register, 0);
})(typeof window !== "undefined" ? window : this);
