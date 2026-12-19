

/*
AICTRL-Full.js
--------------
AIControl template host plugin.

This file owns AIControl-specific Forge behavior: generate payload preparation,
prompt/model field synchronization, and AI image
progress handling.  It does not own Collection selection state or template-card
package resolution; those are handled by Cinter and CinterApplicationState.
*/
// File scope: registers the AI Control plugin namespace and plugin implementations for Forge.
(function () {
    // Declare global-to-page object to contain global-to-viewer elements.
    var global = (function () { return this; }).call();
    global.AICTRLPlugin = {};
})();

AICTRLPlugin = AICTRLPlugin || function () { }; // keep existing namespace if defined

// Constructor: attach Cinter context and initialize this plugin's compositor instance.
AICTRLPlugin = function (cinter) {
    this.gCinter = cinter
    this.compositor = new CinterCompositor(cinter)
    this.compositor.initialize("AICTRLPlugin")
};
AICTRLPlugin.prototype = {

    constructor: AICTRLPlugin,

    // Host contract: declares Forge UI behavior, Generate operation, and progress polling.
    /*
    Returns the host contract consumed by Forge.

    Forge reads this contract to know which panel behaviors to enable, which
    operation starts AI generation, and which callbacks own AIControl semantics.
    */
    GetHostConfig: function () {
        var plugin = this;
        return {
            identityContract: {
                cf_card_type: "control-card",
                uci_type_code: "CTRL",
                card_category: "Control",
                card_section: "Control",
                kind: "control"
            },
            fieldContract: {
                mainTextRole: "prompt",
                commitTextField: function (kind, value, metadata) {
                    var text = value == null ? "" : String(value);
                    if (kind === "title") {
                        metadata.title = text;
                        metadata.card_title = text;
                    } else if (kind === "prompt") {
                        metadata.prompt = text;
                        metadata.prompt_text = text;
                    } else if (kind === "avoid") {
                        metadata.avoid_prompt = text;
                        metadata.avoid_text = text;
                    }
                    return metadata;
                }
            },
            forgeUI: {
                stylesheet: "forge-ui.css",
                editableRangeInputs: true,
                titleActions: true,
                seedActions: true,
                promptActions: true,
                panel: {
                    excludeSections: ["background", "backgrounds", "artwork", "artwork-framed", "artwork framed", "image", "images", "image file"],
                    hideNameContains: ["controlnet", "control net"],
                    reverseOrder: true,
                    reverseControls: true,
                    filterGeneratedImageSections: true
                }
            },
            applyPanelChange: this.ApplyPanelChange.bind(this),
            syncGenerateFields: this.SyncGenerateFields.bind(this),
            prepareGeneratePayload: this.PrepareGeneratePayload.bind(this),
            prepareSaveMetadata: this.PrepareSaveMetadata.bind(this),
            onPopulateUI: this.OnForgePopulateUI.bind(this),
            // Actions are rendered inline by Forge next to the controls they affect.
            // Actions are rendered inline by Forge next to the controls they affect.
            actionBar: [],
            handleAction: this.HandleHostAction.bind(this),
            operations: {
                primary: {
                    id: "ai-generate-image",
                    label: "Generate Image",
                    commandMode: "cinter",
                    // Method: startCommand.
                    startCommand: function (workspace, form) {
                        try {
                            if (workspace && typeof workspace.applyDraftMetadataFromUI === "function") workspace.applyDraftMetadataFromUI();
                        } catch (e) {
                            console.warn("[AICTRL] pre-submit metadata sync failed", e);
                        }

                        function buildCommand(allocatedUci) {
                            try {
                                if (allocatedUci && workspace && typeof workspace.ApplyUCIToCurrentCardAndUI === "function") {
                                    workspace.ApplyUCIToCurrentCardAndUI(allocatedUci);
                                }
                            } catch (e) {
                                console.warn("[AICTRL] UCI apply failed", e);
                            }

                            try { plugin.SyncGenerateFields(workspace, document); }
                            catch (e) { console.warn("[AICTRL] pre-submit generate field sync failed", e); }

                            var formData = new FormData(form);
                            var payload = Object.fromEntries(formData.entries());

                            try {
                                if (plugin && typeof plugin.PrepareGeneratePayload === "function") {
                                    payload = plugin.PrepareGeneratePayload(payload, workspace, document) || payload;
                                }
                            } catch (e) {
                                console.warn("[AICTRL] pre-submit image contract failed", e);
                                try {
                                    var msg = String(e && e.message ? e.message : e || "unknown error");
                                    if (workspace && workspace.gCinter && typeof workspace.gCinter.UpdateStatusBar === "function") workspace.gCinter.UpdateStatusBar(msg, { origin: "aictrl.generate", state: "error" });
                                    else if (workspace && workspace.gCinter && typeof workspace.gCinter.UpdateStatus === "function") workspace.gCinter.UpdateStatus(msg);
                                } catch (_) { }
                                throw e;
                            }

                            try {
                                var currentCard = workspace && typeof workspace.ensureDraftControlCard === "function" ? workspace.ensureDraftControlCard() : null;
                                if (currentCard) {
                                    currentCard.generation_payload = Object.assign({}, payload);
                                    currentCard.uci = workspace && workspace.gCinter && workspace.gCinter.gCurrentControlCardUCI && workspace.gCinter.gCurrentControlCardUCI.getCardUCIString
                                        ? workspace.gCinter.gCurrentControlCardUCI.getCardUCIString()
                                        : (currentCard.uci || "");
                                    if (!currentCard.date && workspace && typeof workspace.localISODateString === "function") currentCard.date = workspace.localISODateString();
                                }
                            } catch (e) {
                                console.warn("[AICTRL] generation payload card sync failed", e);
                            }

                            try {
                                if (workspace) workspace.gTotalSteps = Number(document.getElementById("steps-amount") && document.getElementById("steps-amount").value || workspace.gTotalSteps || 0);
                            } catch (_) { }

                            return "/image?" + encodeURIComponent(JSON.stringify(payload));
                        }

                        if (workspace && workspace.gCinter && typeof workspace.gCinter.GenerateUCI === "function") {
                            return workspace.gCinter.GenerateUCI().then(buildCommand).catch(function (e) {
                                console.warn("[AICTRL] UCI allocation failed; launching with current card state", e);
                                return buildCommand(null);
                            });
                        }

                        return buildCommand(null);
                    },
                    progress: {
                        mode: "step-images",
                        // Method: stepURL.
                        stepURL: function (workspace, stepName) {
                            return workspace.viewerServiceBase + "/aistep?" + encodeURIComponent(stepName) + "&_=" + Date.now();
                        },
                        finalStepName: "current_image",
                        onFinalImage: function (workspace, blob, op) {
                            /*
                            No speculative sidecar discovery here.  The image operation owns only
                            the generated image blob.  Extra workflow assets must be returned by an
                            explicit operation result/manifest and passed through metadata/assets;
                            the plugin must never probe Progress/Images for guessed files.
                            */
                            try { if (this && typeof this.ClearGeneratedAssetState === "function") this.ClearGeneratedAssetState(); } catch (_) { }
                            if (workspace && typeof workspace.CompleteTemplateImageOperation === "function") {
                                workspace.CompleteTemplateImageOperation(blob, op);
                            }
                        }.bind(this),
                        // Method: stepName.
                        stepName: function (counter) {
                            return String(counter).padStart(4, "0");
                        },
                        counterStart: 0,
                        counterIncrement: 2,
                        // Method: totalSteps.
                        totalSteps: function (workspace) { var t = Number(workspace.gTotalSteps || 0); return t > 0 ? t : 100; },
                        pollDelayMs: 1000,
                        renderDelayMs: 2000
                    }
                }
            }
        };
    },


    OnForgePopulateUI: function (workspace) {
        this._forgeWorkspace = workspace || this._forgeWorkspace || null;
        this.BindInstalledModelInventoryRefresh();
        /*
        AICTRL owns model/style panel side-effects.  Forge calls this generic
        plugin hook after the panel/viewer has been populated; no AI-specific
        model/style binding remains in Forge core.
        */
        try {
            var cardForDisplay = workspace && typeof workspace.ensureDraftControlCard === "function" ? workspace.ensureDraftControlCard() : null;
            if (cardForDisplay && cardForDisplay.metadata) this.PrepareCompositorDisplayText(cardForDisplay.metadata, workspace, document);
            this.SyncGenerateFields(workspace, document);
        } catch (e) {
            console.warn("[AICTRL] OnForgePopulateUI SyncGenerateFields failed", e);
        }
        // Model and Style menus are app-owned. Forge obtains the installed,
        // platform-valid menu from CinterSteam and passes only the selected values
        // into this template plugin. The plugin must not populate or refresh menus.
        return true;
    },


    RefreshInstalledModelInventory: function (reason) {
        // CinterSteam/Forge exclusively owns installed inventory and menu refresh.
        // AICTRL is a consumer of the selected values only.
        return Promise.resolve(false);
    },

    BindInstalledModelInventoryRefresh: function () {
        // App-level Forge/CinterSteam owns feature inventory events.
        return true;
    },

    GetControlByNames: function (doc, names) {
        doc = doc || document;
        names = names || [];

        function cssEscape(value) {
            value = String(value || "");
            if (window.CSS && typeof window.CSS.escape === "function") return window.CSS.escape(value);
            return value.replace(/[^a-zA-Z0-9_-]/g, function (ch) { return "\\" + ch; });
        }

        function isUsable(el) {
            if (!el) return false;
            if (el.tagName === "TEMPLATE") return false;
            if (el.disabled) return false;
            if (el.closest && el.closest("template,[hidden],[aria-hidden='true']")) return false;
            return true;
        }

        function visibleScore(el) {
            if (!isUsable(el)) return -1000;
            var score = 0;
            try { if (el.isConnected) score += 10; } catch (_) { }
            try { if (el.getClientRects && el.getClientRects().length) score += 100; } catch (_) { }
            try {
                var cs = window.getComputedStyle ? window.getComputedStyle(el) : null;
                if (cs && cs.display !== "none" && cs.visibility !== "hidden" && Number(cs.opacity || 1) !== 0) score += 20;
            } catch (_) { }
            try { if (el.closest && el.closest("#forge-workspace,.forge-workspace,[data-workspace='Forge'],[data-workspace='forge'],[data-control-type='popover-select'],[data-popover='dropdown']")) score += 30; } catch (_) { }
            return score;
        }

        var best = null;
        var bestScore = -1001;
        for (var i = 0; i < names.length; i++) {
            var name = String(names[i] || "");
            if (!name) continue;
            var candidates = [];
            try { candidates = candidates.concat(Array.prototype.slice.call(doc.querySelectorAll("#" + cssEscape(name)))); } catch (_) { }
            try { candidates = candidates.concat(Array.prototype.slice.call(doc.querySelectorAll("[name='" + name.replace(/'/g, "\'") + "']"))); } catch (_) { }
            // Forge can temporarily contain duplicate ids while rebuilding the
            // panel/popover. Pick the visible rendered control, not a stale
            // hidden clone returned by getElementById.
            try { var byId = doc.getElementById ? doc.getElementById(name) : null; if (byId) candidates.push(byId); } catch (_) { }
            for (var c = 0; c < candidates.length; c++) {
                var score = visibleScore(candidates[c]);
                if (score > bestScore) { best = candidates[c]; bestScore = score; }
            }
        }
        return bestScore > -1000 ? best : null;
    },

    GetCurrentModelOptionFromUI: function (workspace, doc) {
        doc = doc || document;
        var el = this.GetControlByNames(doc, ["model_preset", "model-preset", "model-select", "model_select"]);
        var value = el && el.value != null ? String(el.value || "") : "";
        var options = this._aiCtrlModelMenuOptions || this.GetGenerativeModelSourceOptions(workspace) || [];
        for (var i = 0; i < options.length; i++) {
            var o = options[i] || {};
            if (AICTRLPlugin.prototype.IsGroupHeaderOption(o)) continue;
            if (this.CleanModelPresetValue(o.value) === this.CleanModelPresetValue(value) || this.CleanModelPresetValue(o.id) === this.CleanModelPresetValue(value) || this.CleanModelPresetValue(o.logical_model_id) === this.CleanModelPresetValue(value) || this.CleanModelPresetValue(o.name) === this.CleanModelPresetValue(value)) return o;
        }
        return null;
    },

    IsGroupHeaderOption: function (option) {
        if (!option) return false;
        var kind = String(option.selection_kind || option.selectionKind || option.kind || option.type || "").trim().toLowerCase();
        var header = String(option.is_group_header || option.isGroupHeader || option.group_header || option.groupHeader || "").trim().toLowerCase();
        return header === "true" || header === "1" || kind === "group" || kind === "group_header" || kind === "section" || kind === "header";
    },

    NormalizeImagingOperationForModel: function (model) {
        if (!model) return "";
        function clean(v) { return String(v === undefined || v === null ? "" : v).trim().toLowerCase(); }
        var explicit = clean(model.imaging_operation || model.imagingOperation || model.operation_kind || model.operationKind);
        var text = [
            explicit,
            clean(model.id || model.value || model.logical_model_id || model.logicalModelId),
            clean(model.name || model.label || model.title),
            clean(model.model_runtime || model.modelRuntime),
            clean(model.model_family || model.modelFamily)
        ].join(" ");
        if (text.indexOf("rembg") >= 0 || text.indexOf("remove-background") >= 0 || text.indexOf("remove background") >= 0 || text.indexOf("remove_background") >= 0) return "rembg";
        if (text.indexOf("realesr") >= 0 || text.indexOf("real-esr") >= 0 || text.indexOf("upscale") >= 0 || text.indexOf("increase-resolution") >= 0 || text.indexOf("increase resolution") >= 0 || text.indexOf("increase_resolution") >= 0) return "realesr-upscale";
        if (text.indexOf("depth-anything") >= 0 || text.indexOf("depth anything") >= 0) return "depth-anything-medium";
        return explicit;
    },

    GetModelOptionByValue: function (value) {
        value = this.CleanModelPresetValue(value);
        if (!value) return null;
        var options = this._aiCtrlModelMenuOptions || [];
        for (var i = 0; i < options.length; i++) {
            var o = options[i] || {};
            if (AICTRLPlugin.prototype.IsGroupHeaderOption(o)) continue;
            if (this.CleanModelPresetValue(o.value) === value || this.CleanModelPresetValue(o.id) === value || this.CleanModelPresetValue(o.logical_model_id) === value || this.CleanModelPresetValue(o.name) === value) return o;
        }
        return null;
    },

    GetStyleLoraOptionByValue: function (value) {
        value = this.CleanModelPresetValue(value);
        if (!value || value === "Base" || value === "none") return null;
        var options = this._aiCtrlStyleLoraOptions || [];
        for (var i = 0; i < options.length; i++) {
            var o = options[i] || {};
            if (AICTRLPlugin.prototype.IsGroupHeaderOption(o)) continue;
            if (this.CleanModelPresetValue(o.value) === value || this.CleanModelPresetValue(o.id) === value || this.CleanModelPresetValue(o.logical_model_id) === value || this.CleanModelPresetValue(o.name) === value) return o;
        }
        return null;
    },

    FirstSelectableModelOption: function () {
        var options = this._aiCtrlModelMenuOptions || [];
        for (var i = 0; i < options.length; i++) {
            var o = options[i] || {};
            if (!AICTRLPlugin.prototype.IsGroupHeaderOption(o)) return o;
        }
        return null;
    },

    SetPopoverDisplayFromOption: function (inputEl, optionData) {
        var host = inputEl && inputEl.closest ? inputEl.closest('[data-popover="dropdown"], [data-control-type="popover-select"]') : null;
        if (!host || !optionData) return false;
        var trigger = host.querySelector('[data-role="trigger"]');
        if (!trigger) return false;
        var label = String(optionData.label || optionData.name || optionData.value || "");
        var desc = String(optionData.desc || optionData.info || optionData.meta || "");
        trigger.innerHTML = "";
        var center = document.createElement("span");
        center.setAttribute("data-slot", "center");
        var title = document.createElement("span");
        title.setAttribute("data-slot", "label-primary");
        title.textContent = label;
        center.appendChild(title);
        if (desc) {
            var info = document.createElement("span");
            info.setAttribute("data-slot", "label-meta");
            info.textContent = desc;
            center.appendChild(info);
        }
        trigger.appendChild(center);
        return true;
    },

    RebuildPopoverSelectOptions: function (inputEl, options, targetValue) {
        if (!inputEl) return false;
        var host = inputEl.closest ? inputEl.closest('[data-popover="dropdown"], [data-control-type="popover-select"]') : null;
        if (!host) return false;
        var list = host.querySelector('[data-role="list"]');
        if (!list) return false;
        options = Array.isArray(options) ? options : [];
        targetValue = this.CleanModelPresetValue(targetValue || inputEl.value || "");
        var selected = null;
        if (targetValue) selected = this.GetOptionByValueFromList(options, targetValue);
        if (!selected) {
            for (var i = 0; i < options.length; i++) {
                if (!AICTRLPlugin.prototype.IsGroupHeaderOption(options[i])) { selected = options[i]; break; }
            }
        }
        if (selected) targetValue = String(selected.value || selected.id || "");
        while (list.firstChild) list.removeChild(list.firstChild);
        var self = this;
        function setDataAttrs(button, data) {
            Object.keys(data || {}).forEach(function (key) {
                var v = data[key];
                if (v === undefined || v === null || typeof v === "object") return;
                var attr = "data-" + String(key).replace(/([A-Z])/g, "-$1").replace(/_/g, "-").toLowerCase();
                try { button.setAttribute(attr, String(v)); } catch (_) { }
            });
        }
        function makeStack(data, forHeader) {
            var center = document.createElement("span");
            center.setAttribute("data-slot", "center");
            var title = document.createElement("span");
            title.setAttribute("data-slot", forHeader ? "title" : "title");
            title.textContent = String(data.label || data.name || data.value || "");
            center.appendChild(title);
            var desc = String(data.desc || data.info || data.meta || "");
            if (desc && !forHeader) {
                var info = document.createElement("span");
                info.setAttribute("data-slot", "info");
                info.textContent = desc;
                center.appendChild(info);
            }
            return center;
        }
        options.forEach(function (data) {
            data = data || {};
            var item = document.createElement("li");
            item.setAttribute("data-role", "item");
            var button = document.createElement("button");
            button.type = "button";
            button.setAttribute("data-role", "option");
            button.setAttribute("role", "option");
            var value = String(data.value == null ? data.id || data.label || "" : data.value);
            button.setAttribute("data-value", value);
            button.setAttribute("aria-selected", String(value) === String(targetValue) ? "true" : "false");
            var isHeaderOption = self.IsGroupHeaderOption(data);
            button.setAttribute("data-layout", isHeaderOption ? "menu" : "option");
            if (isHeaderOption) {
                button.disabled = true;
                button.setAttribute("aria-disabled", "true");
            }
            setDataAttrs(button, data);
            button.appendChild(makeStack(data, isHeaderOption));
            button.addEventListener("click", function (event) {
                event.preventDefault();
                event.stopPropagation();
                if (button.disabled) return;
                inputEl.value = value;
                var all = list.querySelectorAll('[data-role="option"]');
                for (var ai = 0; ai < all.length; ai++) all[ai].setAttribute("aria-selected", all[ai] === button ? "true" : "false");
                self.SetPopoverDisplayFromOption(inputEl, data);
                try { inputEl.dispatchEvent(new Event("change", { bubbles: true })); } catch (_) { }
                try {
                    host.dispatchEvent(new CustomEvent("popover-dropdown:change", { bubbles: true, detail: { value: value, option: data, element: inputEl, optionElement: button } }));
                } catch (_) { }
                var panel = host.querySelector('[data-role="panel"]');
                if (panel && panel.hidePopover) { try { panel.hidePopover(); } catch (_) { } }
            });
            item.appendChild(button);
            list.appendChild(item);
        });
        if (selected) {
            inputEl.value = targetValue;
            this.SetPopoverDisplayFromOption(inputEl, selected);
        }
        return true;
    },

    GetOptionByValueFromList: function (options, value) {
        value = this.CleanModelPresetValue(value);
        for (var i = 0; i < (options || []).length; i++) {
            var o = options[i] || {};
            if (String(o.is_group_header || "") === "true" || String(o.selection_kind || "") === "group") continue;
            if (this.CleanModelPresetValue(o.value) === value || this.CleanModelPresetValue(o.id) === value || this.CleanModelPresetValue(o.name) === value) return o;
        }
        return null;
    },

    RefreshLiveModelAndStyleMenus: function (workspace, doc, reason) {
        // App-level Forge/CinterSteam owns menu construction and refresh.
        // The template plugin consumes the selected values only.
        return true;
    },

    BindModelStylePresetMenus: function (workspace, doc) {
        // Model and Style controls are rendered and refreshed exclusively by
        // Forge from CinterSteam-owned sources.  Do not bind plugin listeners that
        // reset selections, rebuild options, or issue additional inventory loads.
        // PanelRenderer calls ApplyPanelChange for the selected values, which is
        // the only model/style responsibility this template plugin retains.
        return true;
    },


    IsImagingModelOption: function (option) {
        return String(option && (option.selection_kind || option.selectionKind) || "") === "imaging_model";
    },

    GetCurrentSourceImageValue: function (workspace, doc) {
        doc = doc || document;
        function clean(v) { return String(v === undefined || v === null ? "" : v).trim(); }
        var value = "";
        var ids = ["source-image-uri", "source_image_uri", "source-image-id", "source_image_id"];
        for (var i = 0; i < ids.length; i++) {
            var el = this.GetControlByNames(doc, [ids[i]]);
            if (el && el.value != null) {
                value = clean(el.value);
                if (value) return value;
            }
        }
        try {
            var card = workspace && typeof workspace.ensureDraftControlCard === "function" ? workspace.ensureDraftControlCard() : null;
            value = clean(card && (card.source_image_uri || card.source_image_id));
            if (value) return value;
            value = clean(card && card.metadata && (card.metadata.source_image_uri || card.metadata.source_image_id));
            if (value) return value;
        } catch (_) { }
        try {
            var g = window.Cinter && window.Cinter.gLastImportedSourceImage ? window.Cinter.gLastImportedSourceImage : null;
            value = clean(g && (g.source_image_uri || g.source_image_id || g.scansPath || g.itemId));
            if (value) return value;
        } catch (_) { }
        return "";
    },

    RunSelectedImagingModelOperation: function (workspace, doc, optionsIn) {
        doc = doc || document;
        optionsIn = optionsIn || {};
        workspace = workspace || this._forgeWorkspace || (this.gCinter && this.gCinter.gCurrentWorkspace) || (window.Cinter && window.Cinter.gCurrentWorkspace) || (window.gForgeWorkspace || null);
        if (!workspace || typeof workspace.StartTemplateOperation !== "function") {
            console.warn("[AICTRL] imaging operation could not start: Forge workspace operation runner is unavailable", { hasWorkspace: !!workspace });
            return false;
        }

        var model = optionsIn.modelOverride || this.GetCurrentModelOptionFromUI(workspace, doc);
        if (!this.IsImagingModelOption(model)) return false;
        this._lastSelectedImagingModel = model;

        var sourceValue = this.GetCurrentSourceImageValue(workspace, doc);
        if (!sourceValue) {
            var waitMsg = "AI image editing is selected. Add/load a source image to run " + String(model.name || model.label || "the operation") + ".";
            try {
                if (workspace.gCinter && typeof workspace.gCinter.UpdateStatusBar === "function") workspace.gCinter.UpdateStatusBar(waitMsg, { origin: "aictrl.imaging", state: "info" });
            } catch (_) { }
            return false;
        }

        var operation = this.NormalizeImagingOperationForModel(model);
        var runKey = operation + "::" + sourceValue;
        if (!operation) {
            console.warn("[AICTRL] imaging model selected but no operation resolved", model);
            return false;
        }
        if (this._activeImagingOperationKey === runKey && workspace.isGenerating && optionsIn.force !== true) return false;
        this._activeImagingOperationKey = runKey;

        var plugin = this;
        var label = String(model.name || model.label || "Image operation").replace(/^\s*[✅⬇️🔧]\s*/, "");
        var form = doc.getElementById("prompt-form") || doc.querySelector("form");
        if (!form) {
            try { workspace.gCinter.UpdateStatusBar("AI image editing failed: prompt form is missing.", { origin: "aictrl.imaging", state: "error" }); } catch (_) { }
            return false;
        }

        var op = {
            id: "ai-imaging-preview",
            label: label,
            startCommand: function (ws, formElement) {
                try { if (ws && typeof ws.applyDraftMetadataFromUI === "function") ws.applyDraftMetadataFromUI(); } catch (_) { }
                try { plugin.SyncGenerateFields(ws, doc); } catch (_) { }
                var formData = new FormData(formElement || form);
                var payload = Object.fromEntries(formData.entries());
                payload.model_id = String(model.id || model.value || "");
                payload.model_name = String(model.name || label || payload.model_id);
                payload.model_runtime = String(model.model_runtime || model.modelRuntime || "imaging");
                payload.model_family = String(model.model_family || model.modelFamily || "imaging");
                payload.imaging_operation = operation;
                console.info("[AICTRL] launching imaging operation", { operation: operation, model: payload.model_id, source: sourceValue });
                payload.requires_source_image = "true";
                payload.source_image_uri = payload.source_image_uri || payload.source_image_id || sourceValue;
                payload.source_image_id = payload.source_image_id || payload.source_image_uri || sourceValue;
                payload.style_preset = "Base";
                payload.style_name = "Base";
                payload.style_lora_id = "none";
                payload.style_lora_preset = "none";
                payload.model_lora_model_id = "";
                payload.model_lora_path = "";
                payload.model_lora_runtime = "";
                payload.model_lora_family = "";
                payload.workflow = "";
                payload.workflow_runtime = "";
                payload.workflow_model_id = "";
                payload.workflow_path = "";
                payload.progress_run_token = "aictrl-imaging-" + Date.now() + "-" + Math.random().toString(36).slice(2);
                payload = plugin.PrepareGeneratePayload(payload, ws, doc) || payload;
                // PrepareGeneratePayload is shared with SD generation and may fill
                // model fields from hidden controls. Image operations are selected
                // by the visible AICTRL model row, so restore the one-step contract
                // after the shared payload sync runs.
                payload.model_id = String(model.value || model.id || operation || "");
                payload.model_name = String(model.name || label || payload.model_id);
                payload.model_runtime = "imaging";
                payload.model_family = "imaging";
                payload.imaging_operation = operation;
                payload.requires_source_image = "true";
                payload.source_image_uri = payload.source_image_uri || payload.source_image_id || sourceValue;
                payload.source_image_id = payload.source_image_id || payload.source_image_uri || sourceValue;
                payload.style_preset = "Base";
                payload.style_name = "Base";
                payload.style_lora_id = "none";
                payload.style_lora_preset = "none";
                payload.model_lora_model_id = "";
                payload.model_lora_path = "";
                payload.workflow = "";
                payload.workflow_runtime = "";
                payload.workflow_model_id = "";
                payload.workflow_path = "";
                if (!payload.progress_run_token) payload.progress_run_token = "aictrl-imaging-" + Date.now() + "-" + Math.random().toString(36).slice(2);
                console.info("[AICTRL] imaging operation payload", { operation: payload.imaging_operation, model: payload.model_id, source: payload.source_image_uri, token: payload.progress_run_token });
                return "/image?" + encodeURIComponent(JSON.stringify(payload));
            },
            progress: {
                mode: "step-images",
                statusLabel: label,
                stepURL: function (ws, stepName) { return ws.viewerServiceBase + "/aistep?" + encodeURIComponent(stepName) + "&_=" + Date.now(); },
                stepName: function (counter) { return String(counter).padStart(4, "0"); },
                counterStart: 0,
                counterIncrement: 1,
                totalSteps: function () { return 1; },
                finalStepName: "current_image",
                pollDelayMs: 500,
                renderDelayMs: 500,
                onFinalImage: function (ws, blob) {
                    plugin._activeImagingOperationKey = "";
                    try { ws.gCinter.UpdateStatusBar(label + " complete.", { origin: "aictrl.imaging", state: "success" }); } catch (_) { }
                }
            }
        };

        try { workspace.gCinter.UpdateStatusBar(label + " running…", { origin: "aictrl.imaging", state: "loading" }); } catch (_) { }
        return workspace.StartTemplateOperation(op, form);
    },


    PrepareSaveMetadata: function (workspace, saveData, card) {
        saveData = saveData || {};
        var metadata = saveData.metadata || (card && card.metadata) || saveData;
        if (!metadata || typeof metadata !== "object") metadata = {};

        var templateName = String(
            (workspace && workspace.gCinter && workspace.gCinter.gCurrentTemplateName) ||
            metadata.template_name || metadata.template ||
            saveData.template_name || saveData.template ||
            (card && (card.template_name || card.template)) ||
            ""
        ).trim();
        var folder = "Gold";
        if (templateName.indexOf("AICTRL-Full-") === 0) {
            folder = templateName.substring("AICTRL-Full-".length) || folder;
        }

        if (templateName) {
            metadata.template_name = templateName;
            metadata.template = templateName;
            metadata.template_id = templateName;
            metadata.templateId = templateName;
            saveData.template_name = templateName;
            saveData.template = templateName;
            saveData.template_id = templateName;
            saveData.templateId = templateName;
        }

        metadata.card_category = "Control";
        metadata.card_section = "Control";
        metadata.card_folder = folder;
        metadata.cf_card_type = "control-card";
        metadata.kind = "control";
        this.PrepareCompositorDisplayText(metadata, workspace, document);

        saveData.metadata = metadata;
        saveData.card_category = "Control";
        saveData.card_section = "Control";
        saveData.card_folder = folder;
        saveData.cf_card_type = "control-card";
        saveData.kind = "control";

        if (card) {
            card.metadata = metadata;
            card.card_category = metadata.card_category;
            card.card_section = metadata.card_section;
            card.card_folder = metadata.card_folder;
            card.cf_card_type = metadata.cf_card_type;
            card.kind = metadata.kind;
            try { card.json_string = JSON.stringify(metadata || {}); } catch (_) { }
        }

        return saveData;
    },


    // Plugin-owned AI generate-field sync. Forge stays generic; AICTRL owns model/LoRA/workflow semantics.
    // IMPORTANT: this must stay cheap.  Forge may call it while prompt text is changing.
    // Do not call workspace.syncCurrentCardMetadataFromPanel() here; that scans the whole panel
    // and can trigger expensive card/canvas work while typing.
    /*
    Synchronizes visible panel selections into hidden generate fields.

    This is intentionally plugin-owned because AIControl knows the meaning of
    model/style/workflow fields.  The function is kept cheap because Forge may
    call it while the prompt text is changing.
    */
    SyncGenerateFields: function (workspace, doc) {
        doc = doc || document;

        function set(id, v) {
            var el = doc.getElementById(id);
            if (!el && doc.querySelector) {
                try { el = doc.querySelector("[name='" + String(id).replace(/'/g, "\\'") + "']"); } catch (_) { }
            }
            if (el) el.value = v == null ? "" : String(v);
        }
        function clean(v) { return String(v === undefined || v === null ? "" : v).trim(); }
        function lower(v) { return clean(v).toLowerCase(); }
        function canonicalFieldId(v) { return lower(v).replace(/-/g, "_"); }

        var card = null;
        try {
            card = workspace && typeof workspace.ensureDraftControlCard === "function"
                ? workspace.ensureDraftControlCard()
                : null;
        } catch (_) {
            card = null;
        }
        var metadata = card && card.metadata ? card.metadata : {};

        function visibleValue(id) {
            var el = null;
            try {
                if (doc && typeof doc.getElementById === "function") el = doc.getElementById(id);
                if (!el && doc && typeof doc.querySelector === "function") {
                    el = doc.querySelector("[name='" + String(id).replace(/'/g, "\\'") + "']");
                }
                if (!el && String(id).indexOf("-") >= 0 && doc && typeof doc.querySelector === "function") {
                    el = doc.querySelector("[name='" + String(id).replace(/-/g, "_").replace(/'/g, "\\'") + "']");
                }
                if (!el && String(id).indexOf("_") >= 0 && doc && typeof doc.querySelector === "function") {
                    el = doc.querySelector("[name='" + String(id).replace(/_/g, "-").replace(/'/g, "\\'") + "']");
                }
            } catch (_) {
                el = null;
            }
            return el && el.value != null ? String(el.value || "") : "";
        }

        function selectedOptionByNames(names) {
            names = names || [];
            function cssEscapeName(value) { return String(value || "").replace(/'/g, "\\'"); }
            function valueFromControl(el) {
                if (!el) return "";
                if (el.selectedOptions && el.selectedOptions.length) return clean(el.selectedOptions[0].value || el.value || "");
                return clean(el.value || el.getAttribute && el.getAttribute("data-value") || "");
            }
            function optionFromControl(el) {
                if (!el) return null;
                if (el.selectedOptions && el.selectedOptions.length) return el.selectedOptions[0];

                // PanelRenderer popover-dropdown controls use a hidden input plus
                // rich option buttons.  The hidden input carries the selected value;
                // the selected button carries the option metadata we need.
                var value = valueFromControl(el);
                var host = null;
                try { host = el.closest ? el.closest('[data-popover="dropdown"], .cinter-popover-dropdown') : null; } catch (_) { host = null; }
                if (host) {
                    var buttons = [];
                    try { buttons = Array.prototype.slice.call(host.querySelectorAll('[data-role="option"]')); } catch (_) { buttons = []; }
                    for (var bi = 0; bi < buttons.length; bi++) {
                        var b = buttons[bi];
                        var selected = String(b.getAttribute("aria-selected") || "") === "true";
                        var bValue = clean((b.dataset && (b.dataset.value || b.dataset.id || b.dataset.modelId || b.dataset.model_id)) || b.getAttribute("data-value") || "");
                        if ((value && bValue === value) || (!value && selected) || (value && selected)) return b;
                    }
                }
                return null;
            }
            for (var i = 0; i < names.length; i++) {
                var name = String(names[i] || "");
                if (!name) continue;
                var el = null;
                try {
                    if (doc && typeof doc.getElementById === "function") el = doc.getElementById(name);
                    if (!el && doc && typeof doc.querySelector === "function") {
                        el = doc.querySelector("select[name='" + cssEscapeName(name) + "'], input[name='" + cssEscapeName(name) + "'], [data-role='input'][name='" + cssEscapeName(name) + "']");
                    }
                    if (!el && name.indexOf("-") >= 0 && doc && typeof doc.querySelector === "function") {
                        var underscore = name.replace(/-/g, "_");
                        el = doc.querySelector("select[name='" + cssEscapeName(underscore) + "'], input[name='" + cssEscapeName(underscore) + "'], [data-role='input'][name='" + cssEscapeName(underscore) + "']");
                    }
                    if (!el && name.indexOf("_") >= 0 && doc && typeof doc.querySelector === "function") {
                        var hyphen = name.replace(/_/g, "-");
                        el = doc.querySelector("select[name='" + cssEscapeName(hyphen) + "'], input[name='" + cssEscapeName(hyphen) + "'], [data-role='input'][name='" + cssEscapeName(hyphen) + "']");
                    }
                } catch (_) {
                    el = null;
                }
                var resolved = optionFromControl(el);
                if (resolved) return resolved;
            }
            return null;
        }

        function optionDataValue(option) {
            var dataset = option && option.dataset ? option.dataset : {};
            for (var i = 1; i < arguments.length; i++) {
                var key = arguments[i];
                if (dataset && dataset[key] !== undefined && dataset[key] !== null && String(dataset[key]) !== "") return String(dataset[key]);
            }
            return "";
        }

        function optionKind(option) {
            return clean(optionDataValue(option, "selectionKind", "selection_kind"));
        }

        function getOptions() {
            try {
                var cinter = (workspace && workspace.gCinter) || this.gCinter || window.Cinter || null;
                var sources = cinter && cinter.cinteruiSources ? cinter.cinteruiSources : null;
                var templateName = clean(
                    (workspace && workspace.gCinter && workspace.gCinter.gCurrentTemplateName) ||
                    (this.gCinter && this.gCinter.gCurrentTemplateName) ||
                    (cinter && cinter.gCurrentTemplateName) ||
                    ""
                );
                var scoped = templateName ? (templateName + "::generative_models") : "";
                if (sources && scoped && Array.isArray(sources[scoped])) return sources[scoped];
                if (sources && Array.isArray(sources.generative_models)) return sources.generative_models;
            } catch (_) { }
            return [];
        }

        var options = getOptions.call(this);
        function findOption(kind, id) {
            id = clean(id);
            if (!id) return null;
            for (var i = 0; i < options.length; i++) {
                var o = options[i] || {};
                if (AICTRLPlugin.prototype.IsGroupHeaderOption(o)) continue;
                var k = clean(o.selection_kind || "");
                if (k !== kind) continue;
                if (clean(o.id) === id || clean(o.value) === id || clean(o.name) === id) return o;
            }
            return null;
        }

        function firstSdxlBaseOption() {
            var fallback = null;
            for (var i = 0; i < options.length; i++) {
                var o = options[i] || {};
                if (AICTRLPlugin.prototype.IsGroupHeaderOption(o)) continue;
                if (clean(o.selection_kind) !== "sd_model") continue;
                if (clean(o.id || o.value) === "sdxl-1-0-base") return o;
                if (!fallback && lower(o.model_family || o.modelFamily) === "sdxl") fallback = o;
            }
            return fallback;
        }

        function optionId(option) { return clean(option && (option.id || option.value)); }
        function optionModelFilePath(option) { return clean(option && (option.model_file_path || option.modelFilePath)); }
        function optionModelPath(option) { return clean(option && (option.model_path || option.modelPath)); }

        function setMany(ids, value) {
            for (var i = 0; i < ids.length; i++) set(ids[i], value);
        }

        var styleDesc = clean(metadata.style_description || visibleValue("style-description") || visibleValue("style-descriptor"));
        var loraId = clean(metadata.model_lora_model_id || metadata.style_lora_id || metadata.style_lora_preset || "");
        var loraPath = clean(metadata.model_lora_path || metadata.style_lora_path || metadata.workflow_path || metadata.lora_path || "");
        var workflowName = clean(metadata.workflow || "");
        var loraRuntime = clean(metadata.model_lora_runtime || metadata.style_lora_runtime || "");
        var loraFamily = clean(metadata.model_lora_family || metadata.style_lora_family || "");

        function cleanBaseCandidate(v) {
            var value = clean(v);
            if (!value) return "";
            if (loraId && value === loraId) return "";
            return value;
        }

        function firstNonEmpty() {
            for (var i = 0; i < arguments.length; i++) {
                var value = cleanBaseCandidate(arguments[i]);
                if (value) return value;
            }
            return "";
        }

        var selectedModelOption = selectedOptionByNames(["model_preset", "model-preset", "model-select", "model_select"]);
        var selectedStyleOption = selectedOptionByNames(["style_preset", "style-preset", "style-select", "style_select", "style_lora_preset", "style-lora-preset", "style-lora-id", "style_lora_id"]);
        var selectedKind = optionKind(selectedStyleOption);
        var selectedOptionRuntime = clean(optionDataValue(selectedStyleOption, "modelRuntime", "model_runtime"));
        var selectedOptionFamily = clean(optionDataValue(selectedStyleOption, "modelFamily", "model_family"));
        var selectedOptionWorkflow = clean(optionDataValue(selectedStyleOption, "workflow"));
        var selectedOptionFile = clean(optionDataValue(selectedStyleOption, "fileName", "file_name", "modelFilePath", "model_file_path"));
        var selectedOptionId = clean(optionDataValue(selectedStyleOption, "id") || (selectedStyleOption && selectedStyleOption.value) || "");
        var selectedOptionIsWorkflow = !!selectedStyleOption && (
            selectedKind === "style_lora" && (selectedOptionRuntime === "workflow" || selectedOptionFamily === "cubemap-panorama" || selectedOptionWorkflow === "cubemap-panorama") ||
            selectedOptionRuntime === "workflow" ||
            selectedOptionFamily === "cubemap-panorama" ||
            selectedOptionWorkflow === "cubemap-panorama" ||
            lower(selectedOptionFile).endsWith("workflow.json") ||
            selectedOptionId === "cinterforge-cubemap-panorama"
        );
        if (selectedStyleOption && (selectedKind === "style_lora" || selectedOptionIsWorkflow)) {
            loraId = clean(optionDataValue(selectedStyleOption, "id") || selectedStyleOption.value || loraId);
            loraPath = clean(optionDataValue(selectedStyleOption, "loraPath", "lora_path", "modelFilePath", "model_file_path") || loraPath);
            workflowName = clean(optionDataValue(selectedStyleOption, "workflow") || workflowName);
            loraRuntime = clean(optionDataValue(selectedStyleOption, "modelRuntime", "model_runtime") || loraRuntime);
            loraFamily = clean(optionDataValue(selectedStyleOption, "modelFamily", "model_family") || loraFamily);
        } else if (selectedStyleOption && (selectedKind === "style_base" || selectedOptionId === "Base" || selectedOptionId.toLowerCase() === "base")) {
            loraId = "";
            loraPath = "";
            workflowName = "";
            loraRuntime = "";
            loraFamily = "";
        }

        var loraOption = findOption("style_lora", loraId);
        if (loraOption) {
            loraId = clean(loraOption.id || loraOption.value || loraId);
            loraPath = clean(loraOption.lora_path || loraOption.loraPath || loraOption.model_file_path || loraOption.modelFilePath || loraPath);
            workflowName = clean(loraOption.workflow || workflowName);
            loraRuntime = clean(loraOption.model_runtime || loraOption.modelRuntime || loraRuntime);
            loraFamily = clean(loraOption.model_family || loraOption.modelFamily || loraFamily);
        }

        // Panorama is an explicit workflow selection, not a prompt/style-text guess.
        // Do not route to panorama just because free text contains "panorama".
        var isPanoramaWorkflow =
            workflowName === "cubemap-panorama" ||
            loraRuntime === "workflow" ||
            loraFamily === "cubemap-panorama" ||
            lower(loraPath).endsWith("workflow.json") ||
            loraId === "cinterforge-cubemap-panorama";

        if (isPanoramaWorkflow) {
            loraId = loraId && loraId !== "none" ? loraId : "cinterforge-cubemap-panorama";
            loraPath = loraPath || "SDXL Base/cinterforge-cubemap-panorama/workflow.json";
            workflowName = "cubemap-panorama";
            loraRuntime = "workflow";
            loraFamily = "cubemap-panorama";
            styleDesc = "";
        }

        var loraDeclaredBaseId = loraOption
            ? firstNonEmpty(loraOption.base_model_id, loraOption.baseModelId, loraOption.model_base_model_id, loraOption.modelBaseModelId)
            : "";
        var metadataSdId = findOption("sd_model", metadata.sd_model_id) ? metadata.sd_model_id : "";
        var metadataSdPreset = findOption("sd_model", metadata.sd_model_preset) ? metadata.sd_model_preset : "";
        var metadataModelId = findOption("sd_model", metadata.model_id) ? metadata.model_id : "";
        var metadataModelPreset = findOption("sd_model", metadata.model_preset) ? metadata.model_preset : "";

        var baseId = firstNonEmpty(
            loraDeclaredBaseId,
            metadata.model_base_model_id,
            metadata.style_lora_base_model_id,
            metadataSdId,
            metadataSdPreset,
            metadataModelId,
            metadataModelPreset
        );

        var modelOption = isPanoramaWorkflow
            ? (findOption("sd_model", baseId) || firstSdxlBaseOption())
            : findOption("sd_model", baseId);

        // For panorama, never allow stale SD1.5/ONNX state to leak into the request.
        if (isPanoramaWorkflow && (!modelOption || lower(modelOption.model_runtime || modelOption.modelRuntime) === "onnx" || lower(modelOption.model_family || modelOption.modelFamily) !== "sdxl")) {
            modelOption = firstSdxlBaseOption();
        }

        var modelId = clean((modelOption && (modelOption.id || modelOption.value)) || (isPanoramaWorkflow ? "sdxl-1-0-base" : (metadata.sd_model_id || metadata.model_id || "")));
        var modelName = this.CleanCompositorDisplayName((modelOption && (modelOption.display_name || modelOption.name || modelOption.label)) || (isPanoramaWorkflow ? "SDXL 1.0 Base" : (metadata.sd_model_name || metadata.model_name || modelId)));
        var modelRuntime = clean((modelOption && (modelOption.model_runtime || modelOption.modelRuntime)) || (isPanoramaWorkflow ? "diffusers-single-file" : (metadata.sd_model_runtime || metadata.model_runtime || "")));
        var modelFamily = clean((modelOption && (modelOption.model_family || modelOption.modelFamily)) || (isPanoramaWorkflow ? "sdxl" : (metadata.sd_model_family || metadata.model_family || "")));
        var modelPath = clean((modelOption && (modelOption.model_path || modelOption.modelPath)) || (isPanoramaWorkflow ? "SDXL Base/sdxl-1-0-base" : (metadata.sd_model_path || metadata.model_path || "")));
        var metadataBaseCheckpoint = clean(metadata.model_base_path || metadata.sd_model_base_path || "");
        if (!/\.(safetensors|ckpt)$/i.test(metadataBaseCheckpoint)) metadataBaseCheckpoint = "";
        var modelFilePath = clean((modelOption && (modelOption.model_file_path || modelOption.modelFilePath)) || (isPanoramaWorkflow ? "SDXL Base/sdxl-1-0-base/sd_xl_base_1.0.safetensors" : (metadata.sd_model_file_path || metadata.model_file_path || metadataBaseCheckpoint || "")));
        // The resolved base model option is authoritative. Do not merge stale
        // metadata paths from a previous selection into a newly selected base.
        // This was the source of mixed requests such as:
        //   model_runtime=diffusers-single-file + model_onnx_dir=SD 1.5 ONNX/...
        var modelOnnxDir = isPanoramaWorkflow ? "" : (
            modelOption
                ? clean(modelOption.onnx_dir || modelOption.onnxDir || "")
                : clean(metadata.sd_model_onnx_dir || metadata.model_onnx_dir || "")
        );
        var modelBakedDir = modelOption
            ? clean(modelOption.baked_diffusers_dir || modelOption.bakedDiffusersDir || "")
            : clean(metadata.sd_model_baked_diffusers_dir || metadata.model_baked_diffusers_dir || "");
        if (isPanoramaWorkflow) {
            /*
            Panorama workflows are workflow-driven SDXL jobs.  They must never
            inherit a visible ONNX/Turbo selection from the generic model menu,
            because the panorama runtime uses a diffusers-compatible SDXL base
            while the workflow JSON is carried as the plugin/workflow asset.
            */
            modelId = "sdxl-1-0-base";
            modelName = "SDXL 1.0 Base";
            modelRuntime = "diffusers-single-file";
            modelFamily = "sdxl";
            modelPath = "SDXL Base/sdxl-1-0-base";
            modelFilePath = "SDXL Base/sdxl-1-0-base/sd_xl_base_1.0.safetensors";
            modelOnnxDir = "";
            modelBakedDir = "";

            metadata.sd_model_id = modelId;
            metadata.sd_model_name = modelName;
            metadata.sd_model_runtime = modelRuntime;
            metadata.sd_model_family = modelFamily;
            metadata.sd_model_path = modelPath;
            metadata.sd_model_file_path = modelFilePath;
            metadata.sd_model_onnx_dir = "";
            metadata.model_id = modelId;
            metadata.model_name = modelName;
            metadata.model_runtime = modelRuntime;
            metadata.model_family = modelFamily;
            metadata.model_path = modelPath;
            metadata.model_file_path = modelFilePath;
            metadata.model_onnx_dir = "";
            metadata.model_base_model_id = modelId;
            metadata.model_base_path = modelFilePath || modelOnnxDir || modelPath;
            metadata.model_lora_model_id = loraId;
            metadata.model_lora_path = loraPath;
            metadata.model_lora_runtime = loraRuntime;
            metadata.model_lora_family = loraFamily;
            metadata.workflow = workflowName;
            metadata.workflow_path = loraPath;
        }

        var hasLora = clean(loraId) && clean(loraId) !== "none";

        if (!isPanoramaWorkflow) {
            /*
            Root-cause guard: a style_lora option is an adapter and must never
            become the base image pipeline. The request contract sent to the
            backend must carry the resolved base model in model_* fields and the
            adapter in model_lora_* fields. Do this here after reading the
            currently loaded template manifest so stale card/panel metadata
            cannot leak a LoRA id into model_id/model_base_model_id.
            */
            if (hasLora) {
                if (loraRuntime === "") loraRuntime = "lora";
                if (loraFamily === "") loraFamily = "lora";
                if (modelOption && optionId(modelOption) && optionId(modelOption) !== loraId) {
                    metadata.model_id = modelId;
                    metadata.model_name = modelName;
                    metadata.model_runtime = modelRuntime;
                    metadata.model_family = modelFamily;
                    metadata.model_path = modelPath;
                    metadata.model_file_path = modelFilePath;
                    metadata.model_onnx_dir = modelOnnxDir;
                    metadata.model_baked_diffusers_dir = modelBakedDir;
                    metadata.model_base_model_id = modelId;
                    metadata.model_base_path = modelFilePath || modelOnnxDir || modelPath;
                    metadata.sd_model_id = modelId;
                    metadata.sd_model_preset = modelId;
                    metadata.sd_model_name = modelName;
                    metadata.sd_model_runtime = modelRuntime;
                    metadata.sd_model_family = modelFamily;
                    metadata.sd_model_path = modelPath;
                    metadata.sd_model_file_path = modelFilePath;
                    metadata.sd_model_onnx_dir = modelOnnxDir;
                    metadata.sd_model_baked_diffusers_dir = modelBakedDir;
                }
                metadata.model_lora_model_id = loraId;
                metadata.model_lora_path = loraPath;
                metadata.model_lora_runtime = loraRuntime;
                metadata.model_lora_family = loraFamily;
                metadata.style_lora_id = loraId;
                metadata.style_lora_preset = loraId;
                metadata.style_lora_path = loraPath;
                metadata.style_lora_runtime = loraRuntime;
                metadata.style_lora_family = loraFamily;
            } else {
                metadata.model_lora_model_id = "";
                metadata.model_lora_path = "";
                metadata.model_lora_runtime = "";
                metadata.model_lora_family = "";
                metadata.style_lora_id = "none";
                metadata.style_lora_preset = "none";
                metadata.style_lora_path = "";
            }
        }

        if (workspace && workspace.gCinter && workspace.gCinter.gCurrentControlCardUCI) set("uci", workspace.gCinter.gCurrentControlCardUCI.getCardUCIString());
        set("card-title", (workspace && workspace.getMainTitleValue ? workspace.getMainTitleValue() : "") || metadata.card_title || metadata.title || "");
        set("template-name", workspace && workspace.gCinter ? workspace.gCinter.gCurrentTemplateName : "");
        set("steam-user-name", workspace && workspace.gCinter ? workspace.gCinter.gSteamUser : "");
        set("machine-name", workspace && workspace.gCinter ? workspace.gCinter.gMachineName : "");

        setMany(["model-id", "model_id"], modelId);
        setMany(["model-name", "model_name"], modelName);
        setMany(["model-runtime", "model_runtime"], modelRuntime);
        setMany(["model-family", "model_family"], modelFamily);
        setMany(["model-path", "model_path"], modelPath);
        setMany(["model-file-path", "model_file_path"], modelFilePath);
        setMany(["model-onnx-dir", "model-onnx_dir", "model_onnx_dir"], modelOnnxDir);
        setMany(["model-baked-diffusers-dir", "model-baked_diffusers_dir", "model_baked_diffusers_dir"], modelBakedDir);
        setMany(["model-base-model-id", "model-base_model_id", "model_base_model_id"], modelId);
        setMany(["model-base-path", "model-base_path", "model_base_path"], modelFilePath || modelOnnxDir || modelPath);
        setMany(["model-lora-model-id", "model-lora_model_id", "model_lora_model_id"], hasLora ? loraId : "");
        setMany(["model-lora-path", "model-lora_path", "model_lora_path"], hasLora ? loraPath : "");
        setMany(["model-lora-runtime", "model_lora_runtime"], hasLora ? loraRuntime : "");
        setMany(["model-lora-family", "model_lora_family"], hasLora ? loraFamily : "");

        setMany(["sd-model-id", "sd_model_id"], modelId);
        setMany(["sd-model-name", "sd_model_name"], modelName);
        setMany(["sd-model-runtime", "sd_model_runtime"], modelRuntime);
        setMany(["sd-model-family", "sd_model_family"], modelFamily);
        setMany(["sd-model-path", "sd_model_path"], modelPath);
        setMany(["sd-model-file-path", "sd_model_file_path"], modelFilePath);
        setMany(["sd-model-onnx-dir", "sd_model_onnx_dir"], modelOnnxDir);
        setMany(["sd-model-baked-diffusers-dir", "sd_model_baked_diffusers_dir"], modelBakedDir);

        setMany(["style-lora-id", "style_lora_id"], hasLora ? loraId : "none");
        setMany(["style-lora-name", "style_lora_name"], hasLora ? this.CleanCompositorDisplayName((loraOption && (loraOption.display_name || loraOption.name || loraOption.label)) || metadata.style_lora_name || loraId) : "No LoRA");
        setMany(["style-lora-path", "style_lora_path"], hasLora ? loraPath : "");
        setMany(["style-lora-prompt-key", "style_lora_prompt_key"], hasLora ? clean((loraOption && (loraOption.prompt_key || loraOption.promptKey || loraOption.descriptor_token || loraOption.descriptorToken)) || metadata.style_lora_prompt_key) : "");
        setMany(["style-lora-descriptor-token", "style_lora_descriptor_token"], hasLora ? clean((loraOption && (loraOption.descriptor_token || loraOption.descriptorToken)) || metadata.style_lora_descriptor_token) : "");
        var currentStylePreset = clean(metadata.style_preset || metadata.style_name || "Base") || "Base";
        if (hasLora) {
            currentStylePreset = clean((loraOption && (loraOption.value || loraOption.id)) || loraId || currentStylePreset) || currentStylePreset;
            metadata.style_name = this.CleanCompositorDisplayName((loraOption && (loraOption.display_name || loraOption.name || loraOption.label)) || metadata.style_lora_name || currentStylePreset) || currentStylePreset;
            metadata.style_preset = currentStylePreset;
            metadata.style_preset_id = currentStylePreset;
        } else {
            currentStylePreset = "Base";
            metadata.style_name = "Base";
            metadata.style_preset = "Base";
            metadata.style_preset_id = "Base";
        }
        set("style-name", metadata.style_name || currentStylePreset);
        set("style-preset", currentStylePreset);
        set("style_preset", currentStylePreset);
        set("style-description", isPanoramaWorkflow ? "" : styleDesc);
        this.PrepareCompositorDisplayText(metadata, workspace, doc);

        set("workflow", isPanoramaWorkflow ? workflowName : "");
        set("workflow-model-id", isPanoramaWorkflow ? loraId : "");
        set("workflow-path", isPanoramaWorkflow ? loraPath : "");

        set("prompt-text", (workspace && workspace.getMainPromptValue ? workspace.getMainPromptValue() : "") || metadata.prompt_text || metadata.prompt || "");
        set("avoid-text", (workspace && workspace.getRenderedControlValue ? workspace.getRenderedControlValue("avoid_prompt", ["avoid-text-input"]) : "") || metadata.avoid_text || metadata.avoid_prompt || "");
        set("seed-value", metadata.seed_value || (workspace && workspace.getRenderedControlValue ? workspace.getRenderedControlValue("seed_value", ["seed-input"]) : ""));
        set("steps-amount", metadata.steps_amount || (workspace && workspace.getRenderedControlValue ? workspace.getRenderedControlValue("steps_amount", ["steps-range"]) : ""));
        set("match-amount", metadata.match_amount || (workspace && workspace.getRenderedControlValue ? workspace.getRenderedControlValue("match_amount", ["match-range"]) : ""));

        function resolveSourceImageUri() {
            function normalizeScanIdentifier(value) {
                var text = clean(value);
                if (!text || text === "undefined" || text === "null") return "";
                if (/^(data:|blob:)/i.test(text)) return "";
                try { text = decodeURIComponent(text); } catch (_) { }
                text = text.replace(/\\/g, "/");

                // source_image_uri is a scan asset identifier.  If a full URL/path
                // points into Scans, keep only the Scans-relative path/id.
                var scansMatch = /(?:^|\/)Scans\/(.+)$/i.exec(text);
                if (scansMatch && scansMatch[1]) return scansMatch[1].replace(/^\/+/, "");

                if (/^(https?:|file:)/i.test(text)) {
                    try {
                        var u = new URL(text, window.location.href);
                        var path = decodeURIComponent(u.pathname || "").replace(/\\/g, "/");
                        var m = /(?:^|\/)Scans\/(.+)$/i.exec(path);
                        if (m && m[1]) return m[1].replace(/^\/+/, "");
                    } catch (_) { }
                    return "";
                }

                return text.replace(/^Scans\//i, "").replace(/^\/+/, "");
            }

            function globalSourceValue() {
                try {
                    var g = window.Cinter && window.Cinter.gLastImportedSourceImage ? window.Cinter.gLastImportedSourceImage : null;
                    if (!g) return "";
                    return normalizeScanIdentifier(
                        g.source_image_uri || g.source_image_id || g.scansPath || g.itemId ||
                        (g.raw && (g.raw.scan_uci || g.raw.scanUci || g.raw.scansPath || g.raw.scanPath || g.raw.source_image_uri || g.raw.sourceImageUri || g.raw.uci)) ||
                        (g.result && (g.result.scan_uci || g.result.scanUci || g.result.scansPath || g.result.scanPath || g.result.source_image_uri || g.result.sourceImageUri || g.result.uci)) ||
                        ""
                    );
                } catch (_) {
                    return "";
                }
            }

            // Preferred order: committed card metadata, then the crop/native uploader
            // global, then legacy hidden fields.  Do not synthesize this from the
            // generated card UCI; it must be a scan asset id/path.
            return normalizeScanIdentifier(metadata.source_image_uri || metadata.source_image_id || "") ||
                normalizeScanIdentifier(card && (card.source_image_uri || card.source_image_id)) ||
                globalSourceValue() ||
                normalizeScanIdentifier(visibleValue("source-image-uri") || visibleValue("source_image_uri") || visibleValue("source-image-id") || visibleValue("source_image_id")) ||
                "";
        }

        var resolvedSourceImageUri = resolveSourceImageUri();
        set("source-image-uri", resolvedSourceImageUri);
        set("source_image_uri", resolvedSourceImageUri);
        set("source-image-id", resolvedSourceImageUri);
        set("source_image_id", resolvedSourceImageUri);
        if (metadata) {
            metadata.source_image_uri = resolvedSourceImageUri;
            metadata.source_image_id = resolvedSourceImageUri;
        }
        if (card) {
            card.source_image_uri = resolvedSourceImageUri;
            card.source_image_id = resolvedSourceImageUri;
        }
        this.NormalizeCompositorDisplayMetadata(metadata);
        set("source-image-strength", (workspace && workspace.getRenderedControlValue ? workspace.getRenderedControlValue("image_strength_value", ["source-strength-input"]) : "") || metadata.source_image_strength || metadata.image_strength_value || "");
        return true;
    },

    // Plugin-owned final request contract hook. Forge calls this immediately
    // before serializing the /image request. This is intentionally AICTRL-local:
    // Forge does not know what a model, LoRA, or SDXL contract means.
    PrepareGeneratePayload: function (payload, workspace, doc) {
        payload = Object.assign({}, payload || {});
        doc = doc || document;
        var selfPlugin = this;

        try { this.SyncGenerateFields(workspace, doc); } catch (e) { console.warn("[AICTRL] PrepareGeneratePayload sync failed", e); }

        function clean(v) { return String(v === undefined || v === null ? "" : v).trim(); }
        function lower(v) { return clean(v).toLowerCase(); }
        function isPortableRelativePath(value) {
            var text = clean(value).replace(/\\/g, "/");
            if (!text) return false;
            if (/^(https?:|file:|data:|blob:)/i.test(text)) return false;
            if (text.charAt(0) === "/" || /^[A-Za-z]:\//.test(text)) return false;
            if (text.split("/").indexOf("..") >= 0) return false;
            return true;
        }
        function setIfValue(key, value) {
            value = clean(value);
            if (value) payload[key] = value;
        }
        function setPathIfValue(key, value) {
            value = clean(value).replace(/\\/g, "/");
            if (isPortableRelativePath(value)) payload[key] = value;
            else if (value) delete payload[key];
        }
        function clearIfEmptyPath(key, value) {
            value = clean(value).replace(/\\/g, "/");
            if (!value) delete payload[key];
        }

        var card = null;
        try {
            card = workspace && typeof workspace.ensureDraftControlCard === "function" ? workspace.ensureDraftControlCard() : null;
        } catch (_) { card = null; }
        var metadata = card && card.metadata ? card.metadata : {};
        this.NormalizeCompositorDisplayMetadata(metadata);

        var cinter = (workspace && workspace.gCinter) || this.gCinter || window.Cinter || null;
        var sources = cinter && cinter.cinteruiSources ? cinter.cinteruiSources : null;
        var templateName = clean((cinter && cinter.gCurrentTemplateName) || "");
        var scoped = templateName ? (templateName + "::generative_models") : "";
        var options = (sources && scoped && Array.isArray(sources[scoped])) ? sources[scoped] :
            ((sources && Array.isArray(sources.generative_models)) ? sources.generative_models : []);
        if (Array.isArray(this._aiCtrlAllGenerativeOptions)) {
            options = options.concat(this._aiCtrlAllGenerativeOptions);
        }

        function optionKind(option) { return clean(option && option.selection_kind); }
        function optionId(option) { return clean(option && (option.id || option.value || option.name)); }
        function isHeader(option) { return String(option && option.is_group_header || "") === "true"; }
        function findOption(kind, id) {
            id = clean(id);
            if (!id || !Array.isArray(options)) return null;
            for (var i = 0; i < options.length; i++) {
                var option = options[i] || {};
                if (isHeader(option)) continue;
                if (optionKind(option) !== kind) continue;
                if (clean(option.id) === id || clean(option.value) === id || clean(option.name) === id) return option;
            }
            return null;
        }
        function defaultOption(kind) {
            if (!Array.isArray(options)) return null;

            function usableSd(option) {
                if (!option || isHeader(option) || optionKind(option) !== "sd_model") return false;
                var runtime = lower(option.model_runtime || option.modelRuntime);
                var filePath = clean(option.model_file_path || option.modelFilePath);
                // On macOS the ONNX runtime is not supported.  Do not let stale
                // control-card metadata or a hidden default choose an ONNX row
                // when a normal SD/SDXL diffusers row is available.
                if (runtime === "onnx") return false;
                return /\.(safetensors|ckpt)$/i.test(filePath);
            }

            if (kind === "sd_model") {
                // Desired app default: best installed SD 1.5 single-file model,
                // then any installed/tested non-ONNX SD model, then SDXL base.
                var preferredIds = ["stable-diffusion-1-5", "sd15", "sdxl-1-0-base"];
                for (var p = 0; p < preferredIds.length; p++) {
                    var preferred = findOption("sd_model", preferredIds[p]);
                    if (usableSd(preferred)) return preferred;
                }
                for (var a = 0; a < options.length; a++) {
                    var candidate = options[a] || {};
                    if (!usableSd(candidate)) continue;
                    if (String(candidate.available || "") === "true" || String(candidate.tested || "") === "true") return candidate;
                }
                for (var b = 0; b < options.length; b++) {
                    var fallbackSd = options[b] || {};
                    if (usableSd(fallbackSd)) return fallbackSd;
                }
            }

            for (var i = 0; i < options.length; i++) {
                var option = options[i] || {};
                if (isHeader(option) || optionKind(option) !== kind) continue;
                if (String(option.default || "") === "true") return option;
            }
            for (var j = 0; j < options.length; j++) {
                var fallback = options[j] || {};
                if (!isHeader(fallback) && optionKind(fallback) === kind) return fallback;
            }
            return null;
        }
        function opt(option, snake, camel) {
            if (!option) return "";
            return clean(option[snake] !== undefined ? option[snake] : option[camel]);
        }
        function applyBaseOption(baseOption) {
            if (!baseOption || isHeader(baseOption)) return false;
            var baseId = optionId(baseOption);
            var baseName = selfPlugin.CleanCompositorDisplayName(baseOption.display_name || baseOption.name || baseOption.label || baseId);
            var baseRuntime = opt(baseOption, "model_runtime", "modelRuntime");
            var baseFamily = opt(baseOption, "model_family", "modelFamily");
            var basePath = opt(baseOption, "model_path", "modelPath");
            var baseFilePath = opt(baseOption, "model_file_path", "modelFilePath");
            var onnxDir = opt(baseOption, "onnx_dir", "onnxDir");
            var bakedDir = opt(baseOption, "baked_diffusers_dir", "bakedDiffusersDir");

            setIfValue("model_id", baseId);
            setIfValue("model_name", baseName);
            setIfValue("model_runtime", baseRuntime);
            setIfValue("model_family", baseFamily);
            setPathIfValue("model_path", basePath);
            setPathIfValue("model_file_path", baseFilePath);
            clearIfEmptyPath("model_file_path", baseFilePath);
            setPathIfValue("model_onnx_dir", onnxDir);
            clearIfEmptyPath("model_onnx_dir", onnxDir);
            setPathIfValue("model_baked_diffusers_dir", bakedDir);
            clearIfEmptyPath("model_baked_diffusers_dir", bakedDir);
            setIfValue("model_base_model_id", baseId);
            setPathIfValue("model_base_path", baseFilePath || onnxDir || basePath);

            setIfValue("sd_model_id", baseId);
            setIfValue("sd_model_name", baseName);
            setIfValue("sd_model_runtime", baseRuntime);
            setIfValue("sd_model_family", baseFamily);
            setPathIfValue("sd_model_path", basePath);
            setPathIfValue("sd_model_file_path", baseFilePath);
            clearIfEmptyPath("sd_model_file_path", baseFilePath);
            setPathIfValue("sd_model_onnx_dir", onnxDir);
            clearIfEmptyPath("sd_model_onnx_dir", onnxDir);
            setPathIfValue("sd_model_baked_diffusers_dir", bakedDir);
            clearIfEmptyPath("sd_model_baked_diffusers_dir", bakedDir);

            metadata.model_id = baseId;
            metadata.model_name = baseName;
            metadata.model_runtime = baseRuntime;
            metadata.model_family = baseFamily;
            metadata.model_path = isPortableRelativePath(basePath) ? basePath : "";
            metadata.model_file_path = isPortableRelativePath(baseFilePath) ? baseFilePath : "";
            metadata.model_onnx_dir = isPortableRelativePath(onnxDir) ? onnxDir : "";
            metadata.model_baked_diffusers_dir = isPortableRelativePath(bakedDir) ? bakedDir : "";
            metadata.model_base_model_id = baseId;
            metadata.model_base_path = metadata.model_file_path || metadata.model_onnx_dir || metadata.model_path;
            metadata.sd_model_id = baseId;
            metadata.sd_model_name = baseName;
            metadata.sd_model_runtime = baseRuntime;
            metadata.sd_model_family = baseFamily;
            metadata.sd_model_path = metadata.model_path;
            metadata.sd_model_file_path = metadata.model_file_path;
            metadata.sd_model_onnx_dir = metadata.model_onnx_dir;
            metadata.sd_model_baked_diffusers_dir = metadata.model_baked_diffusers_dir;
            return !!(baseFilePath || onnxDir || basePath);
        }

        function selectedVisibleGenerateOption() {
            function optionFromNode(node) {
                if (!node || !node.dataset) return null;
                var k = clean(node.dataset.selectionKind || node.dataset.selection_kind);
                if (k !== "sd_model" && k !== "style_lora" && k !== "imaging_model") return null;
                var oid = clean(node.dataset.id || node.dataset.modelId || node.dataset.model_id || node.dataset.value || node.getAttribute("data-value") || node.value);
                if (!oid) return null;
                return findOption(k, oid);
            }
            function controlScore(control, option) {
                var text = clean((control && (control.id || control.name || control.getAttribute && (control.getAttribute("aria-label") || control.getAttribute("data-control-id")))) || "").toLowerCase();
                var kind = optionKind(option);
                var score = 0;
                if (text.indexOf("model") >= 0) score += 20;
                if (text.indexOf("preset") >= 0) score += 10;
                if (text.indexOf("style") >= 0 || text.indexOf("lora") >= 0) score += 8;
                if (kind === "sd_model") score += 5;
                return score;
            }

            var best = null;
            var bestScore = -1;

            // Native selects.
            var selects = [];
            try { selects = Array.prototype.slice.call((doc || document).querySelectorAll("select")); } catch (_) { selects = []; }
            for (var si = 0; si < selects.length; si++) {
                var sel = selects[si];
                var optEl = sel && sel.selectedOptions && sel.selectedOptions.length ? sel.selectedOptions[0] : (sel && sel.options ? sel.options[sel.selectedIndex] : null);
                var found = optionFromNode(optEl);
                if (!found) continue;
                var s = controlScore(sel, found);
                if (s > bestScore) { best = found; bestScore = s; }
            }

            // PanelRenderer popover-dropdowns.  These are the Forge model menu UI.
            var hosts = [];
            try { hosts = Array.prototype.slice.call((doc || document).querySelectorAll('[data-popover="dropdown"], .cinter-popover-dropdown')); } catch (_) { hosts = []; }
            for (var hi = 0; hi < hosts.length; hi++) {
                var host = hosts[hi];
                var input = null;
                try { input = host.querySelector('[data-role="input"], input[type="hidden"]'); } catch (_) { input = null; }
                var value = clean(input && input.value);
                var buttons = [];
                try { buttons = Array.prototype.slice.call(host.querySelectorAll('[data-role="option"]')); } catch (_) { buttons = []; }
                for (var bi = 0; bi < buttons.length; bi++) {
                    var btn = buttons[bi];
                    var selected = String(btn.getAttribute("aria-selected") || "") === "true";
                    var bValue = clean((btn.dataset && (btn.dataset.value || btn.dataset.id || btn.dataset.modelId || btn.dataset.model_id)) || btn.getAttribute("data-value") || "");
                    if (!selected && (!value || bValue !== value)) continue;
                    var foundPopover = optionFromNode(btn);
                    if (!foundPopover) continue;
                    var score = controlScore(input || host, foundPopover) + (selected ? 3 : 0);
                    if (score > bestScore) { best = foundPopover; bestScore = score; }
                }
            }

            // Explicit model/style controls win if present.  Keep this logic
            // local to PrepareGeneratePayload; SyncGenerateFields has its own
            // helper with the same job, but that helper is function-local there
            // and cannot be referenced from here.  A missing helper here caused
            // PrepareGeneratePayload to throw and let stale LoRA-as-base fields
            // pass through unchanged.
            function explicitOptionByNames(names) {
                names = names || [];
                for (var ni = 0; ni < names.length; ni++) {
                    var name = clean(names[ni]);
                    if (!name) continue;
                    var controls = [];
                    try {
                        controls = Array.prototype.slice.call((doc || document).querySelectorAll(
                            "select[name='" + name.replace(/'/g, "\\'") + "'], input[name='" + name.replace(/'/g, "\\'") + "'], [data-role='input'][name='" + name.replace(/'/g, "\\'") + "']"
                        ));
                    } catch (_) { controls = []; }
                    try {
                        var byId = (doc || document).getElementById(name);
                        if (byId) controls.push(byId);
                    } catch (_) { }
                    for (var ci = 0; ci < controls.length; ci++) {
                        var control = controls[ci];
                        var inPopover = false;
                        try { inPopover = !!(control && control.closest && control.closest('[data-popover="dropdown"], .cinter-popover-dropdown')); } catch (_) { inPopover = false; }
                        var isHidden = !!(control && String(control.type || "").toLowerCase() === "hidden");
                        // Plain hidden fields are often stale card metadata. Only
                        // trust hidden inputs that belong to the live popover
                        // dropdown widget; otherwise the visible scan above wins.
                        if (isHidden && !inPopover) continue;
                        var value = clean(control && control.value);
                        var direct = null;
                        if (control && control.selectedOptions && control.selectedOptions.length) {
                            direct = optionFromNode(control.selectedOptions[0]);
                            if (direct) return direct;
                        }
                        if (value) {
                            direct = findOption("sd_model", value) || findOption("style_lora", value) || findOption("imaging_model", value);
                            if (direct) return direct;
                        }
                    }
                }
                return null;
            }
            var explicitFound = explicitOptionByNames(["model_preset", "model-preset", "model-select", "model_select"]);
            if (explicitFound) return explicitFound;

            return best;
        }

        function findLoraOptionFromStyleDescriptor() {
            var descriptor = clean(payload.style_description || metadata.style_description || payload.style_lora_descriptor_token || metadata.style_lora_descriptor_token);
            if (!descriptor || !Array.isArray(options)) return null;
            var descriptorLower = descriptor.toLowerCase();
            var fileMatch = /\|\s*([^\]|]+\.(?:safetensors|ckpt))/i.exec(descriptor);
            var fileName = fileMatch && fileMatch[1] ? clean(fileMatch[1]).toLowerCase() : "";
            for (var i = 0; i < options.length; i++) {
                var option = options[i] || {};
                if (isHeader(option) || optionKind(option) !== "style_lora") continue;
                var path = clean(option.lora_path || option.loraPath || option.model_file_path || option.modelFilePath || option.file_name || option.fileName).toLowerCase();
                var token = clean(option.descriptor_token || option.descriptorToken || option.prompt_key || option.promptKey || option.id || option.value).toLowerCase();
                if (fileName && path && path.indexOf(fileName) >= 0) return option;
                if (token && descriptorLower.indexOf(token) >= 0) return option;
            }
            return null;
        }

        var visibleGenerateOption = selectedVisibleGenerateOption();
        var visibleGenerateKind = optionKind(visibleGenerateOption);
        var requiresSourceImage = String((visibleGenerateOption && (visibleGenerateOption.requires_source_image || visibleGenerateOption.requiresSourceImage)) || payload.requires_source_image || "").toLowerCase() === "true";
        if (requiresSourceImage) {
            var sourceImageValue = clean(payload.source_image_uri || payload.source_image_id || metadata.source_image_uri || metadata.source_image_id || payload.image_url || payload.init_image || "");
            if (!sourceImageValue) {
                var sourceError = "AI image editing model requires a source image. Add/load a source image before generating.";
                try {
                    var cinterForSourceError = (workspace && workspace.gCinter) || this.gCinter || window.Cinter || null;
                    if (cinterForSourceError && typeof cinterForSourceError.UpdateStatusBar === "function") cinterForSourceError.UpdateStatusBar(sourceError, { origin: "aictrl.generate", state: "error" });
                    else if (cinterForSourceError && typeof cinterForSourceError.UpdateStatus === "function") cinterForSourceError.UpdateStatus(sourceError);
                } catch (_) { }
                throw new Error(sourceError);
            }
            payload.imaging_operation = clean((visibleGenerateOption && (visibleGenerateOption.imaging_operation || visibleGenerateOption.imagingOperation)) || payload.imaging_operation);
        }
        var descriptorLoraOption = findLoraOptionFromStyleDescriptor();
        var requestedModelId = clean(payload.sd_model_id || metadata.sd_model_id || payload.model_id || metadata.model_id || metadata.model_preset || metadata.sd_model_preset);
        var loraId = clean(payload.model_lora_model_id || payload.style_lora_id || metadata.model_lora_model_id || metadata.style_lora_id || metadata.style_lora_preset);
        if (!loraId && (lower(payload.model_runtime) === "lora" || lower(payload.model_family) === "lora")) {
            loraId = clean(payload.model_id || metadata.model_id);
        }
        if (!loraId && descriptorLoraOption) {
            loraId = optionId(descriptorLoraOption);
        }
        if (visibleGenerateOption && visibleGenerateKind === "sd_model") {
            requestedModelId = optionId(visibleGenerateOption);
            // The model popover and style popover are independent controls.  A
            // selected base model must not erase the selected style LoRA; otherwise
            // Generate submits style_description text but empty model_lora_* fields.
        } else if (visibleGenerateOption && visibleGenerateKind === "imaging_model") {
            requestedModelId = optionId(visibleGenerateOption);
            loraId = "";
            setIfValue("model_id", requestedModelId);
            setIfValue("model_name", this.CleanCompositorDisplayName(visibleGenerateOption.display_name || visibleGenerateOption.name || visibleGenerateOption.label || requestedModelId));
            setIfValue("model_runtime", clean(visibleGenerateOption.model_runtime || visibleGenerateOption.modelRuntime || "imaging"));
            setIfValue("model_family", clean(visibleGenerateOption.model_family || visibleGenerateOption.modelFamily || "imaging"));
            setPathIfValue("model_path", clean(visibleGenerateOption.model_path || visibleGenerateOption.modelPath));
            setPathIfValue("model_file_path", clean(visibleGenerateOption.model_file_path || visibleGenerateOption.modelFilePath));
        } else if (visibleGenerateOption && visibleGenerateKind === "style_lora") {
            loraId = optionId(visibleGenerateOption);
        }
        if (loraId === "none") loraId = "";

        var loraOption = findOption("style_lora", loraId);
        if (loraId) {
            if (!loraOption) {
                throw new Error("AICTRL manifest contract error: selected style_lora '" + loraId + "' was not found in the loaded template generative_models source.");
            }
            loraId = optionId(loraOption);
            var loraPath = opt(loraOption, "lora_path", "loraPath") || opt(loraOption, "model_file_path", "modelFilePath");
            var loraRuntime = lower(opt(loraOption, "model_runtime", "modelRuntime"));
            var loraFamily = lower(opt(loraOption, "model_family", "modelFamily"));
            var workflowName = clean(opt(loraOption, "workflow"));
            var isWorkflow = workflowName === "cubemap-panorama" || loraRuntime === "workflow" || loraFamily === "cubemap-panorama" || lower(loraPath).endsWith("workflow.json");

            if (!loraPath) {
                throw new Error("AICTRL manifest contract error: style_lora '" + loraId + "' is missing lora_path/model_file_path. Fix generative_models.json generation.");
            }

            var baseId = clean(loraOption.base_model_id || loraOption.baseModelId || loraOption.model_base_model_id || loraOption.modelBaseModelId);
            if (!baseId || baseId === loraId) {
                throw new Error("AICTRL manifest contract error: style_lora '" + loraId + "' is missing a valid base_model_id/model_base_model_id. Fix generative_models.json generation.");
            }
            var baseOption = findOption("sd_model", baseId);
            if (!baseOption) {
                throw new Error("AICTRL manifest contract error: style_lora '" + loraId + "' references missing base sd_model '" + baseId + "'. Fix generative_models.json generation.");
            }
            applyBaseOption(baseOption);

            if (isWorkflow) {
                setIfValue("workflow", workflowName || "cubemap-panorama");
                setIfValue("workflow_runtime", workflowName || "cubemap-panorama");
                setIfValue("workflow_model_id", loraId);
                setPathIfValue("workflow_path", loraPath);
                payload.model_lora_model_id = "";
                payload.model_lora_path = "";
                payload.model_lora_runtime = "";
                payload.model_lora_family = "";
                payload.style_description = "";
            } else {
                if (!/\.(safetensors|ckpt)$/i.test(loraPath)) {
                    throw new Error("AICTRL manifest contract error: style_lora '" + loraId + "' path must be .safetensors or .ckpt. Fix generative_models.json generation.");
                }
                setIfValue("model_lora_model_id", loraId);
                setPathIfValue("model_lora_path", loraPath);
                setIfValue("model_lora_runtime", loraRuntime || "lora");
                setIfValue("model_lora_family", loraFamily || "lora");
                var loraPromptKey = clean(loraOption.prompt_key || loraOption.promptKey || loraOption.descriptor_token || loraOption.descriptorToken || loraId);
                var loraFileName = clean(loraOption.file_name || loraOption.fileName || loraPath.split(/[\/]/).pop());
                var loraSign = clean(loraOption.prompt_injection || loraOption.promptInjection) === "-" ? "-" : "+";
                setIfValue("style_lora_id", loraId);
                setIfValue("style_lora_preset", loraId);
                setIfValue("style_lora_name", this.CleanCompositorDisplayName(loraOption.display_name || loraOption.name || loraOption.label || loraId));
                setPathIfValue("style_lora_path", loraPath);
                setIfValue("style_lora_prompt_key", loraPromptKey);
                setIfValue("model_lora_file_name", loraFileName);
                payload.style_name = this.CleanCompositorDisplayName(loraOption.display_name || loraOption.name || loraOption.label || loraId);
                payload.style_preset = loraId;
                payload.style_preset_id = loraId;
                payload.style_description = "[ " + loraPromptKey + loraSign + "1.0|" + loraFileName + " ]";
                try {
                    payload.model_loras_json = JSON.stringify([{ id: loraId, path: loraPath, file_name: loraFileName, prompt_key: loraPromptKey, sign: loraSign, weight: 1.0 }]);
                } catch (_) { }
                if (metadata) {
                    metadata.style_name = payload.style_name;
                    metadata.style_preset = payload.style_preset;
                    metadata.style_preset_id = payload.style_preset_id;
                    metadata.style_description = payload.style_description;
                    metadata.model_loras_json = payload.model_loras_json || "";
                }
                try { console.info("[AICTRL] generate LoRA payload", { lora: loraId, path: loraPath, base: payload.model_id, descriptor: payload.style_description }); } catch (_) { }
            }
        } else {
            if (visibleGenerateKind !== "imaging_model") {
                var baseOption = findOption("sd_model", requestedModelId);
                baseOption = baseOption || defaultOption("sd_model");
                applyBaseOption(baseOption);
            }
            payload.model_lora_model_id = "";
            payload.model_lora_path = "";
            payload.model_lora_runtime = "";
            payload.model_lora_family = "";
            payload.workflow = "";
            payload.workflow_runtime = "";
            payload.workflow_model_id = "";
            payload.workflow_path = "";
            if (metadata) {
                metadata.model_lora_model_id = "";
                metadata.model_lora_path = "";
                metadata.model_lora_runtime = "";
                metadata.model_lora_family = "";
                metadata.workflow = "";
                metadata.workflow_runtime = "";
                metadata.workflow_model_id = "";
                metadata.workflow_path = "";
            }
        }

        // Last-mile repair: older panel schemas sometimes have the file path only
        // under model_base_path. Promote it only when it is a portable model file.
        var filePath = clean(payload.model_file_path || metadata.model_file_path || metadata.sd_model_file_path);
        if (!filePath) filePath = clean(payload.model_base_path || metadata.model_base_path);
        if (/\.(safetensors|ckpt)$/i.test(filePath)) setPathIfValue("model_file_path", filePath);

        if (lower(payload.model_runtime) === "onnx") {
            delete payload.model_file_path;
            delete payload.sd_model_file_path;
            if (!clean(payload.model_onnx_dir)) {
                throw new Error("AICTRL manifest contract error: ONNX sd_model '" + clean(payload.model_id) + "' is missing model_onnx_dir/onnx_dir. Fix generative_models.json generation.");
            }
        } else if (lower(payload.model_runtime) === "diffusers-single-file" && !clean(payload.model_file_path)) {
            console.warn("[AICTRL] image request still missing model_file_path after PrepareGeneratePayload", {
                model_id: payload.model_id,
                model_path: payload.model_path,
                template: templateName,
                options: Array.isArray(options) ? options.length : 0
            });
        }

        if (card && metadata) {
            card.metadata = metadata;
            try { card.json_string = JSON.stringify(metadata); } catch (_) { }
        }
        return payload;
    },


    BuildProgressAssetURL: function (workspace, relativePath) {
        var rel = String(relativePath || "").replace(/\\/g, "/").replace(/^\/+/, "");
        if (!rel) return "";
        if (/^(https?:|file:|data:|blob:)/i.test(rel)) return rel;
        var base = workspace && workspace.viewerServiceBase ? workspace.viewerServiceBase : (this.gCinter && this.gCinter.GetViewerServiceBase ? this.gCinter.GetViewerServiceBase() : "");
        if (!base && window.Cinter && typeof window.Cinter.GetViewerServiceBase === "function") base = window.Cinter.GetViewerServiceBase();
        if (!base) return rel;
        return base + "/user?/Progress/Images/" + rel.split("/").map(encodeURIComponent).join("/");
    },

    NormalizeGeneratedAssetRecord: function (record, workspace) {
        record = record || {};
        var path = String(record.path || record.relativePath || record.relative_path || record.name || "").replace(/\\/g, "/").replace(/^\/+/, "");
        var abs = String(record.absolutePath || record.absolute_path || "").trim();
        var roleHint = String(record.role || record.assetRole || record.asset_role || "").toLowerCase();
        if (path && path.indexOf("shadowbox/") !== 0) {
            var lowerPath = path.toLowerCase();
            var absHint = abs.replace(/\\/g, "/").toLowerCase();
            if (lowerPath.indexOf("panorama/") === 0 || lowerPath.indexOf("composite/") === 0 || lowerPath.indexOf("layers/") === 0 || lowerPath.indexOf("shadowbox_") === 0 || roleHint.indexOf("shadowbox") >= 0 || roleHint.indexOf("panorama") >= 0 || absHint.indexOf("/shadowbox/") >= 0) {
                path = "shadowbox/" + path;
            }
        }
        var url = String(record.url || record.src || "").trim();
        if (!url && path) url = this.BuildProgressAssetURL(workspace, path);
        if (!url && abs) url = this.BuildProgressAssetURL(workspace, abs);
        if (!path && url) path = String(record.name || url.split("/").pop() || "asset.bin");
        if (!path) return null;
        var name = String(record.name || path.split("/").pop() || "asset.bin");
        var lower = name.toLowerCase();
        var mime = String(record.mime || record.contentType || record.content_type || "").trim();
        if (!mime) {
            if (/\.png$/i.test(lower)) mime = "image/png";
            else if (/\.(jpg|jpeg)$/i.test(lower)) mime = "image/jpeg";
            else if (/\.json$/i.test(lower)) mime = "application/json";
            else if (/\.mcworld$/i.test(lower)) mime = "application/vnd.minecraft.mcworld";
            else if (/\.tiff?$/i.test(lower)) mime = "image/tiff";
            else if (/\.npy$/i.test(lower)) mime = "application/octet-stream";
            else mime = "application/octet-stream";
        }
        return {
            id: String(record.id || path),
            key: String(record.key || record.id || path),
            path: path,
            name: name,
            mime: mime,
            kind: String(record.kind || (mime.indexOf("image/") === 0 ? "image" : "file")),
            role: String(record.role || record.assetRole || record.asset_role || "generated-asset"),
            type: String(record.type || (mime.indexOf("image/") === 0 ? "image" : "file")),
            url: url,
            src: url,
            metadata: record.metadata && typeof record.metadata === "object" ? record.metadata : {
                absolutePath: abs,
                sizeBytes: record.sizeBytes || record.size_bytes || 0
            }
        };
    },


    IsPanoOrShadowboxWorkflow: function (metadata) {
        metadata = metadata || {};
        function clean(v) { return String(v === undefined || v === null ? "" : v).trim(); }
        function lower(v) { return clean(v).toLowerCase(); }

        /*
        This is a semantic test for the selected AI operation, not a loose text
        search.  Earlier cleanup treated stale model_lora_family/runtime fields as
        enough to trigger pano/shadowbox sidecar discovery.  That made normal SDXL
        cards probe missing manifest JSON forever/noisily after save.  Only the
        explicit workflow selector/id/path should opt in.
        */
        var workflow = lower(metadata.workflow || metadata.workflow_name || metadata.workflowName || "");
        var workflowRuntime = lower(metadata.workflow_runtime || "");
        var loraId = lower(metadata.model_lora_model_id || metadata.style_lora_id || metadata.workflow_model_id || "");
        var workflowPath = lower(metadata.workflow_path || "");
        return workflow === "cubemap-panorama" ||
            workflowRuntime === "cubemap-panorama" ||
            loraId === "cinterforge-cubemap-panorama" ||
            workflowPath.indexOf("cinterforge-cubemap-panorama") >= 0 ||
            workflowPath.endsWith("/workflow.json") || workflowPath === "workflow.json";
    },

    ShouldProbeGeneratedSidecars: function (workspace, metadata) {
        metadata = metadata || {};
        if (!this.IsPanoOrShadowboxWorkflow(metadata)) return false;

        /*
        Sidecar probing is only safe for a pano/shadowbox operation we have just
        marked as current in this plugin instance.  A saved card can carry stale
        workflow-ish metadata; Collection should not perform speculative network
        discovery from that.  Explicit asset lists already embedded on the card
        are handled by the card payload, not by probing Progress/Images.
        */
        var templateName = String((workspace && workspace.gCinter && workspace.gCinter.gCurrentTemplateName) || (this.gCinter && this.gCinter.gCurrentTemplateName) || "");
        if (this.generatedAssetListWorkflow !== "cubemap-panorama") return false;
        if (this.generatedAssetListTemplate && templateName && this.generatedAssetListTemplate !== templateName) return false;
        return true;
    },

    ClearGeneratedAssetState: function () {
        this.generatedAssetList = [];
        this.generatedAssetListWorkflow = "";
        this.generatedAssetListTemplate = "";
        this.generatedAssetListLoadedAt = 0;
    },

    MarkGeneratedAssetStateForMetadata: function (workspace, metadata) {
        metadata = metadata || {};
        this.generatedAssetListWorkflow = this.IsPanoOrShadowboxWorkflow(metadata) ? "cubemap-panorama" : "";
        this.generatedAssetListTemplate = String((workspace && workspace.gCinter && workspace.gCinter.gCurrentTemplateName) || (this.gCinter && this.gCinter.gCurrentTemplateName) || "");
        this.generatedAssetListLoadedAt = Date.now ? Date.now() : (new Date()).getTime();
    },

    LoadGeneratedAssetList: function (workspace, callback) {
        /*
        Intentionally no-op.  Earlier versions speculatively fetched guessed
        panorama/shadowbox JSON files from Progress/Images.  That caused 404s
        and Collection hangs for normal AICTRL cards.  Generated sidecar assets
        must now come from an explicit operation result/manifest, not discovery.
        */
        this.ClearGeneratedAssetState();
        if (callback) callback([]);
        return Promise.resolve([]);
    },
    GetCardAssetsForSave: function (workspace, metadata, card) {
        metadata = metadata || (card && card.metadata) || {};
        var assets = [];
        try {
            var blob = workspace && workspace._finalImageBlob instanceof Blob ? workspace._finalImageBlob : null;
            if (!blob && card && card.art_original instanceof Blob) blob = card.art_original;
            if (blob && blob.size) {
                assets.push({
                    id: "artwork/art_original.jpg",
                    path: "artwork/art_original.jpg",
                    name: "art_original.jpg",
                    role: "artwork",
                    kind: "artwork",
                    mime: blob.type || "image/jpeg",
                    blob: blob
                });
            }
        } catch (_) { }

        // No guessed sidecar assets.  Keep only explicit artwork/final image assets.
        // Workflow plugins that produce multiple files must return an explicit asset
        // manifest through their operation contract instead of probing Progress/Images.
        this.ClearGeneratedAssetState();
        return assets;
    },


    OnCardSaveComplete: function (workspace, saveData, savedPath, cardAssets) {
        try {
            var metadata = saveData || (workspace && workspace.gCinter && workspace.gCinter.gCurrentControlCard && workspace.gCinter.gCurrentControlCard.metadata) || {};
            if (!this.IsPanoOrShadowboxWorkflow(metadata)) {
                this.ClearGeneratedAssetState();
            }
        } catch (_) {
            this.ClearGeneratedAssetState();
        }
    },

    // Style preset overhaul is intentionally deferred.  For now the style menu is
    // deterministic: one visible option, Base, equivalent to no extra style/LoRA.
    // Model/style menu helpers.  Keep AIControl-specific inventory shaping in the plugin;
    // Forge only loads the app manifest and asks this parser to turn it into CinterUI options.
    CleanModelPresetValue: function (value) {
        return String(value === undefined || value === null ? "" : value).trim();
    },

    LowerModelPresetValue: function (value) {
        return this.CleanModelPresetValue(value).toLowerCase();
    },

    IsTrueModelPresetValue: function (value) {
        return value === true || String(value || "").toLowerCase() === "true" || String(value || "") === "1";
    },

    ModelValueOf: function (model, key) {
        return model && model[key] !== undefined && model[key] !== null ? String(model[key]) : "";
    },

    DetectModelPlatformProfile: function () {
        var text = "";
        try { text += " " + String((this.gCinter && this.gCinter.gCurrentPlatform) || (window.Cinter && window.Cinter.gCurrentPlatform) || ""); } catch (_) { }
        try { text += " " + String(navigator && (navigator.platform || navigator.userAgent || "") || ""); } catch (_) { }
        text = text.toLowerCase();

        var isMac = text.indexOf("mac") >= 0 || text.indexOf("darwin") >= 0;
        var isWin = text.indexOf("win") >= 0 || text.indexOf("windows") >= 0;
        var isAmd = text.indexOf("amd") >= 0 || text.indexOf("radeon") >= 0 || text.indexOf("directml") >= 0;
        var isRyzen = text.indexOf("ryzen") >= 0 || text.indexOf("ryzenai") >= 0 || text.indexOf("npu") >= 0;
        var isNvidia = text.indexOf("nvidia") >= 0 || text.indexOf("cuda") >= 0 || text.indexOf("rtx") >= 0 || text.indexOf("gtx") >= 0;

        return {
            isMac: isMac,
            isWin: isWin,
            isAmd: isWin && isAmd,
            isRyzen: isWin && isRyzen,
            // Browser-only Forge normally has OS but not GPU vendor.  Windows
            // defaults to the normal NVIDIA/diffusers path unless native app_mode
            // later reports AMD/DirectML/Ryzen explicitly.
            isNvidia: isWin && (isNvidia || (!isAmd && !isRyzen)),
            raw: text
        };
    },

    FlattenGenerativeModelManifest: function (payload) {
        var out = [];
        var buckets = payload && Array.isArray(payload.buckets) ? payload.buckets : [];
        for (var b = 0; b < buckets.length; b++) {
            var bucket = buckets[b] || {};
            var models = Array.isArray(bucket.models) ? bucket.models : [];
            for (var i = 0; i < models.length; i++) {
                var model = Object.assign({}, models[i] || {});
                model.__bucket = bucket;
                out.push(model);
            }
        }
        return out;
    },

    ManifestModelMatchesTerms: function (model, terms) {
        terms = terms || [];
        var haystack = [
            model && model.id,
            model && model.name,
            model && model.label,
            model && model.model_runtime,
            model && model.model_family,
            model && model.model_path,
            model && model.model_file_path,
            model && model.onnx_dir,
            model && model.repo_id,
            model && model.file_name,
            model && model.dlc_name,
            model && model.description,
            model && model.workflow
        ].join(" ").toLowerCase();

        for (var i = 0; i < terms.length; i++) {
            var term = String(terms[i] || "").toLowerCase();
            if (term && haystack.indexOf(term) < 0) return false;
        }
        return true;
    },

    FindManifestModel: function (models, selectionKind, candidates) {
        var self = this;
        var kind = String(selectionKind || "").toLowerCase();
        candidates = candidates || [];

        function usable(model) { return model && String(model.selection_kind || "").toLowerCase() === kind; }

        for (var c = 0; c < candidates.length; c++) {
            var candidate = candidates[c] || {};
            var ids = Array.isArray(candidate.ids) ? candidate.ids : [];
            for (var ii = 0; ii < ids.length; ii++) {
                var wanted = self.LowerModelPresetValue(ids[ii]);
                for (var mi = 0; mi < models.length; mi++) {
                    var model = models[mi] || {};
                    if (!usable(model)) continue;
                    var id = self.LowerModelPresetValue(model.id || model.value || "");
                    if (id && id === wanted) return model;
                }
            }
            var include = Array.isArray(candidate.include) ? candidate.include : [];
            var exclude = Array.isArray(candidate.exclude) ? candidate.exclude : [];
            for (var m = 0; m < models.length; m++) {
                var row = models[m] || {};
                if (!usable(row)) continue;
                if (!self.ManifestModelMatchesTerms(row, include)) continue;
                var rejected = false;
                for (var e = 0; e < exclude.length; e++) {
                    if (self.ManifestModelMatchesTerms(row, [exclude[e]])) { rejected = true; break; }
                }
                if (!rejected) return row;
            }
        }
        return null;
    },

    MakeCinterUIOptionFromManifestModel: function (model, bucket, kind, displayName, logicalId, extra) {
        model = model || {};
        bucket = bucket || model.__bucket || {};
        extra = extra || {};
        var manifestId = this.CleanModelPresetValue(model.id || model.value || "");
        var id = this.CleanModelPresetValue(logicalId || manifestId || displayName);
        var name = this.CleanModelPresetValue(displayName || model.name || model.label || id);
        var available = model.available !== undefined ? model.available : true;
        var updatable = this.IsTrueModelPresetValue(model.updatable);
        var local = available !== false && String(available).toLowerCase() !== "false";
        var icon = updatable ? "🔧" : (local ? "✅" : "⬇️");
        var label = icon + " " + name;
        var size = this.ModelValueOf(model, "size");
        if (size) label += " • " + size;
        if (!local) label += " (Download)";

        return {
            value: id,
            label: label,
            id: id,
            name: name,
            manifest_model_id: manifestId,
            manifestModelId: manifestId,
            desc: this.ModelValueOf(model, "description") || (local ? "Installed/local" : "Download required"),
            title: this.ModelValueOf(model, "repo_id") || this.ModelValueOf(model, "model_path") || name,
            bucket: String(bucket.name || bucket.key || model.dlc_name || ""),
            bucket_key: String(bucket.key || ""),
            bucket_kind: String(bucket.kind || bucket.key || ""),
            selection_kind: String(kind || model.selection_kind || ""),
            is_group_header: "false",
            logical_model_id: logicalId || id,
            canonical_base_model_id: extra.canonicalBaseId || this.ModelValueOf(model, "base_model_id") || id,
            available: String(local ? "true" : "false"),
            tested: this.ModelValueOf(model, "tested"),
            updatable: this.ModelValueOf(model, "updatable"),
            state: local ? "downloaded" : "not-downloaded",
            size: size,
            dlc_name: this.ModelValueOf(model, "dlc_name"),
            dlcName: this.ModelValueOf(model, "dlc_name"),
            dlc_path: this.ModelValueOf(model, "dlc_path"),
            dlcPath: this.ModelValueOf(model, "dlc_path"),
            card_uri: this.ModelValueOf(model, "card_uri"),
            cardUri: this.ModelValueOf(model, "card_uri"),
            model_uri: this.ModelValueOf(model, "model_uri"),
            modelUri: this.ModelValueOf(model, "model_uri"),
            repo_id: this.ModelValueOf(model, "repo_id"),
            file_name: this.ModelValueOf(model, "file_name"),
            fileName: this.ModelValueOf(model, "file_name"),
            model_path: this.ModelValueOf(model, "model_path"),
            modelPath: this.ModelValueOf(model, "model_path"),
            model_file_path: this.ModelValueOf(model, "model_file_path"),
            modelFilePath: this.ModelValueOf(model, "model_file_path"),
            model_runtime: extra.modelRuntime || this.ModelValueOf(model, "model_runtime"),
            modelRuntime: extra.modelRuntime || this.ModelValueOf(model, "model_runtime"),
            model_family: extra.modelFamily || this.ModelValueOf(model, "model_family"),
            modelFamily: extra.modelFamily || this.ModelValueOf(model, "model_family"),
            onnx_dir: this.ModelValueOf(model, "onnx_dir"),
            onnxDir: this.ModelValueOf(model, "onnx_dir"),
            baked_diffusers_dir: this.ModelValueOf(model, "baked_diffusers_dir"),
            bakedDiffusersDir: this.ModelValueOf(model, "baked_diffusers_dir"),
            base_model_id: this.ModelValueOf(model, "base_model_id"),
            baseModelId: this.ModelValueOf(model, "base_model_id"),
            model_base_model_id: this.ModelValueOf(model, "model_base_model_id"),
            modelBaseModelId: this.ModelValueOf(model, "model_base_model_id"),
            base_path: this.ModelValueOf(model, "base_path"),
            basePath: this.ModelValueOf(model, "base_path"),
            model_base_path: this.ModelValueOf(model, "model_base_path"),
            modelBasePath: this.ModelValueOf(model, "model_base_path"),
            lora_path: this.ModelValueOf(model, "lora_path"),
            loraPath: this.ModelValueOf(model, "lora_path"),
            prompt_key: this.ModelValueOf(model, "prompt_key"),
            promptKey: this.ModelValueOf(model, "prompt_key"),
            prompt_injection: this.ModelValueOf(model, "prompt_injection"),
            promptInjection: this.ModelValueOf(model, "prompt_injection"),
            descriptor_token: this.ModelValueOf(model, "descriptor_token"),
            descriptorToken: this.ModelValueOf(model, "descriptor_token"),
            requires_source_image: extra.requiresSourceImage ? "true" : this.ModelValueOf(model, "requires_source_image"),
            requiresSourceImage: extra.requiresSourceImage ? "true" : this.ModelValueOf(model, "requires_source_image"),
            imaging_operation: extra.imagingOperation || this.ModelValueOf(model, "imaging_operation"),
            imagingOperation: extra.imagingOperation || this.ModelValueOf(model, "imaging_operation")
        };
    },

    MakeGroupHeaderOption: function (label, key) {
        return {
            value: "__group__" + String(key || label || "group"),
            label: String(label || "Models"),
            disabled: "true",
            static: "true",
            is_group_header: "true",
            bucket: String(label || ""),
            bucket_kind: "section",
            selection_kind: "group"
        };
    },

    BuildAllGenerativeOptionsForContracts: function (payload) {
        var out = [];
        var models = this.FlattenGenerativeModelManifest(payload);
        for (var i = 0; i < models.length; i++) {
            var model = models[i] || {};
            var kind = String(model.selection_kind || "").trim();
            if (!kind) continue;
            out.push(this.MakeCinterUIOptionFromManifestModel(model, model.__bucket, kind, model.name || model.label || model.id, model.id || model.value || "", { canonicalBaseId: model.base_model_id || model.model_base_model_id || model.id || "" }));
        }
        return out;
    },

    BuildAIControlModelMenuOptions: function (payload) {
        var models = this.FlattenGenerativeModelManifest(payload);
        var profile = this.DetectModelPlatformProfile();
        var options = [];
        var self = this;

        function find(candidates) { return self.FindManifestModel(models, "sd_model", candidates); }
        function findImaging(id, label, terms) {
            return self.FindManifestModel(models, "imaging_model", [{ ids: [id] }, { include: terms || [] }]) ||
                self.FindManifestModel(models, "sd_model", [{ ids: [id] }, { include: terms || [] }]) ||
                { id: id, name: label, selection_kind: "imaging_model", available: false };
        }
        function placeholder(id, name, family, runtime) {
            return { id: id, name: name, selection_kind: "sd_model", model_family: family || "", model_runtime: runtime || "", available: false };
        }

        var sd15 = profile.isWin && profile.isAmd
            ? (profile.isRyzen
                ? (find([{ include: ["sd", "1.5", "onnx", "ryzen"] }, { include: ["stable", "diffusion", "1.5", "onnx"] }]) || placeholder("stable-diffusion-1-5-onnx-ryzen", "Stable Diffusion V1.5 ONNX Ryzen", "sd15", "onnx"))
                : (find([{ include: ["stable", "diffusion", "1.5", "onnx"] }, { include: ["sd", "1.5", "onnx"] }]) || placeholder("stable-diffusion-1-5-onnx", "Stable Diffusion V1.5 ONNX", "sd15", "onnx")))
            : (find([{ ids: ["stable-diffusion-1-5", "sd15"] }, { include: ["stable", "diffusion", "1.5"], exclude: ["onnx", "turbo", "xl"] }]) || placeholder("stable-diffusion-1-5", "Stable Diffusion V1.5", "sd15", "diffusers-single-file"));

        var sdxl = profile.isWin && profile.isAmd
            ? (find([{ ids: ["sdxl-1-0-base-onnx", "sdxl-base-onnx"] }, { include: ["sdxl", "base", "onnx"] }]) || placeholder("sdxl-1-0-base-onnx", "Stable Diffusion XL 1.0 ONNX", "sdxl", "onnx"))
            : (find([{ ids: ["sdxl-1-0-base", "sdxl-base"] }, { include: ["sdxl", "base"], exclude: ["onnx", "turbo", "lightning", "lightening"] }]) || placeholder("sdxl-1-0-base", "Stable Diffusion XL 1.0", "sdxl", "diffusers-single-file"));

        var turbo = profile.isWin && profile.isAmd
            ? (find([{ ids: ["sdxl-1-0-turbo-onnx", "sdxl-turbo-onnx"] }, { include: ["sdxl", "turbo", "onnx"] }]) || placeholder("sdxl-1-0-turbo-onnx", "Stable Diffusion XL 1.0 ONNX Turbo", "sdxl", "onnx"))
            : (find([{ ids: ["sdxl-1-0-turbo", "sdxl-turbo"] }, { include: ["sdxl", "turbo"], exclude: ["onnx"] }]) || placeholder("sdxl-1-0-turbo", "Stable Diffusion XL 1.0 Turbo", "sdxl", "diffusers-single-file"));

        var lightning = find([{ ids: ["sdxl-1-0-lightning", "sdxl-lightning", "sdxl-1-0-lightening", "sdxl-lightening"] }, { include: ["sdxl", "lightning"] }, { include: ["sdxl", "lightening"] }]) ||
            placeholder("sdxl-1-0-lightning", "SDXL 1.0 Lightning", "sdxl", "diffusers-single-file");

        var depth = findImaging("depth-anything-medium", "Depth Anything", ["depth", "anything", "medium"]);
        var upscale = findImaging("realesr-upscale", "Increase Resolution", ["realesr"]);
        var rembg = findImaging("rembg-remove-background", "Remove Background", ["rembg"]);

        options.push(this.MakeGroupHeaderOption("AI Image Generation", "ai-image-generation"));
        options.push(this.MakeCinterUIOptionFromManifestModel(sd15, sd15.__bucket, "sd_model", profile.isWin && profile.isAmd ? (profile.isRyzen && this.ManifestModelMatchesTerms(sd15, ["ryzen"]) ? "Stable Diffusion V1.5 ONNX Ryzen" : "Stable Diffusion V1.5 ONNX") : "Stable Diffusion V1.5", "ai-sd15", { canonicalBaseId: "stable-diffusion-1-5" }));
        options.push(this.MakeCinterUIOptionFromManifestModel(sdxl, sdxl.__bucket, "sd_model", profile.isWin && profile.isAmd ? "Stable Diffusion XL 1.0 ONNX" : "Stable Diffusion XL 1.0", "ai-sdxl-base", { canonicalBaseId: "sdxl-1-0-base" }));
        options.push(this.MakeCinterUIOptionFromManifestModel(turbo, turbo.__bucket, "sd_model", profile.isWin && profile.isAmd ? "Stable Diffusion XL 1.0 ONNX Turbo" : "Stable Diffusion XL 1.0 Turbo", "ai-sdxl-turbo", { canonicalBaseId: "sdxl-1-0-base" }));
        options.push(this.MakeCinterUIOptionFromManifestModel(lightning, lightning.__bucket, "sd_model", "SDXL 1.0 Lightning", "ai-sdxl-lightning", { canonicalBaseId: "sdxl-1-0-base" }));
        options.push(this.MakeGroupHeaderOption("AI Image Editing", "ai-image-editing"));
        options.push(this.MakeCinterUIOptionFromManifestModel(depth, depth.__bucket, "imaging_model", "Depth Anything", "image-depth-anything", { requiresSourceImage: true, imagingOperation: "depth-anything-medium", modelRuntime: "imaging", modelFamily: "imaging" }));
        options.push(this.MakeCinterUIOptionFromManifestModel(upscale, upscale.__bucket, "imaging_model", "Increase Resolution", "image-upscale-realesr", { requiresSourceImage: true, imagingOperation: "realesr-upscale", modelRuntime: "imaging", modelFamily: "imaging" }));
        options.push(this.MakeCinterUIOptionFromManifestModel(rembg, rembg.__bucket, "imaging_model", "Remove Background", "image-remove-background", { requiresSourceImage: true, imagingOperation: "rembg", modelRuntime: "imaging", modelFamily: "imaging" }));

        // Forge is a runtime capability menu, not a DLC storefront.  The
        // cinter.models.list response contains only installed/supported rows, but
        // the fixed AICTRL menu builder historically recreated missing choices as
        // available:false placeholders so users could download them.  That makes
        // an uninstalled SD pack immediately reappear in Forge.  Drop every
        // unavailable placeholder and remove section headers that no longer have
        // any installed choices beneath them.
        var installedOptions = [];
        for (var oi = 0; oi < options.length; oi++) {
            var option = options[oi] || {};
            if (String(option.is_group_header || "") === "true") {
                installedOptions.push(option);
                continue;
            }
            if (option.available === false || String(option.available).toLowerCase() === "false") continue;
            installedOptions.push(option);
        }
        installedOptions = installedOptions.filter(function (option, index, rows) {
            if (String((option || {}).is_group_header || "") !== "true") return true;
            for (var next = index + 1; next < rows.length; next++) {
                if (String((rows[next] || {}).is_group_header || "") === "true") return false;
                return true;
            }
            return false;
        });

        this._aiCtrlFullGenerativeManifest = payload || null;
        this._aiCtrlAllGenerativeOptions = this.BuildAllGenerativeOptionsForContracts(payload).filter(function (opt) {
            return !((opt || {}).available === false || String((opt || {}).available).toLowerCase() === "false");
        });
        this._aiCtrlModelMenuOptions = installedOptions.slice();
        this._aiCtrlStyleLoraOptions = this._aiCtrlAllGenerativeOptions.filter(function (opt) {
            return self.IsAIControlStyleLoraAllowed(opt);
        });
        return installedOptions;
    },


    IsAIControlStyleLoraAllowed: function (opt) {
        if (!opt) return false;
        function clean(v) { return String(v === undefined || v === null ? "" : v).trim().toLowerCase(); }
        if (clean(opt.selection_kind) !== "style_lora") return false;
        var id = clean(opt.id || opt.value || opt.name);
        if (!id || id === "none" || id === "base") return false;
        var runtime = clean(opt.modelRuntime || opt.model_runtime);
        var family = clean(opt.modelFamily || opt.model_family);
        var workflow = clean(opt.workflow || opt.workflow_runtime);
        var path = clean(opt.loraPath || opt.lora_path || opt.modelFilePath || opt.model_file_path || opt.fileName || opt.file_name);
        var text = [id, clean(opt.name || opt.label || opt.title), runtime, family, workflow, path, clean(opt.bucket || opt.bucket_kind || opt.dlc_name)].join(" ");
        if (runtime === "workflow" || workflow || path.endsWith("workflow.json")) return false;
        if (text.indexOf("panorama") >= 0 || text.indexOf("pano") >= 0 || text.indexOf("cubemap") >= 0) return false;
        if (text.indexOf("depth") >= 0 || text.indexOf("controlnet") >= 0 || text.indexOf("control net") >= 0) return false;
        return true;
    },


    MakeBaseStyleOption: function () {
        return {
            value: "Base",
            label: "Base",
            id: "Base",
            name: "Base",
            title: "Base",
            desc: "No LoRA/style adapter",
            selection_kind: "style_base",
            is_group_header: "false",
            default: "true"
        };
    },

    // Forge/CinterSteam own both visible menus. The template plugin is only a
    // consumer of the selected values and metadata; it must never synthesize,
    // broaden, filter, prepend, or replace either menu.
    // Sync panel selections into card metadata and hidden generate fields.
    ApplyPanelChange: function (changeInfo, metadata, workspace) {
        if (workspace) this._forgeWorkspace = workspace;
        workspace = workspace || this._forgeWorkspace || null;
        if (!changeInfo || !metadata) return metadata;

        var fieldId = String(changeInfo.id || "").trim();
        var canonicalId = String(fieldId || "").trim().toLowerCase().replace(/-/g, "_");
        var element = changeInfo.element || null;
        var option = changeInfo.option || (element && element.selectedOptions ? element.selectedOptions[0] : null);
        if (!option && changeInfo.optionElement) option = changeInfo.optionElement;
        var dataset = option && option.dataset ? option.dataset : {};

        var selfPlugin = this;
        function cleanDisplay(v) { return selfPlugin.CleanCompositorDisplayName(v); }
        function optionDisplayLabel(fallback) {
            return cleanDisplay(
                (dataset && (dataset.name || dataset.label || dataset.title)) ||
                (changeInfo.option && (changeInfo.option.name || changeInfo.option.label || changeInfo.option.title)) ||
                (option && (option.textContent || option.label)) ||
                fallback ||
                ""
            );
        }

        if (canonicalId === "model_preset" || canonicalId === "model_select" || canonicalId === "style_preset" || canonicalId === "style_select" || canonicalId === "style_lora_preset" || canonicalId === "style_lora_id") {
            function dataValue() {
                /*
                PanelRenderer popover controls pass the selected option twice:
                as a plain option object (changeInfo.option) and as the rendered
                button (changeInfo.optionElement).  Earlier code only read
                option.dataset, which is empty for the plain object, so style LoRA
                picks lost lora_path/base_model_id before SyncGenerateFields ran.
                */
                var plain = (changeInfo && changeInfo.option && typeof changeInfo.option === "object") ? changeInfo.option : null;
                var optionElement = changeInfo && changeInfo.optionElement ? changeInfo.optionElement : null;
                var optionElementDataset = optionElement && optionElement.dataset ? optionElement.dataset : null;
                for (var i = 0; i < arguments.length; i++) {
                    var key = arguments[i];
                    if (!key) continue;
                    if (dataset && dataset[key] !== undefined && dataset[key] !== null && String(dataset[key]) !== "") return String(dataset[key]);
                    if (plain && plain[key] !== undefined && plain[key] !== null && String(plain[key]) !== "") return String(plain[key]);
                    if (optionElementDataset && optionElementDataset[key] !== undefined && optionElementDataset[key] !== null && String(optionElementDataset[key]) !== "") return String(optionElementDataset[key]);
                }
                return "";
            }

            function cleanLocal(v) { return String(v === undefined || v === null ? "" : v).trim(); }
            function sourceOptions() {
                try {
                    var cinter = this.gCinter || window.Cinter || null;
                    var sources = cinter && cinter.cinteruiSources ? cinter.cinteruiSources : null;
                    var templateName = cleanLocal(cinter && cinter.gCurrentTemplateName);
                    var scoped = templateName ? (templateName + "::generative_models") : "";
                    if (sources && scoped && Array.isArray(sources[scoped])) return sources[scoped];
                    if (sources && Array.isArray(sources.generative_models)) return sources.generative_models;
                } catch (_) { }
                return [];
            }
            function findManifestOption(kind, id) {
                id = cleanLocal(id);
                if (!id) return null;
                var options = sourceOptions.call(this);
                for (var i = 0; i < options.length; i++) {
                    var item = options[i] || {};
                    if (String(item.is_group_header || "") === "true") continue;
                    var itemKind = cleanLocal(item.selection_kind || "");
                    if (itemKind !== kind) continue;
                    if (cleanLocal(item.id) === id || cleanLocal(item.value) === id || cleanLocal(item.name) === id) return item;
                }
                return null;
            }
            function optionValue(option, snake, camel) {
                if (!option) return "";
                return cleanLocal(option[snake] !== undefined ? option[snake] : option[camel]);
            }

            var availability = String(dataValue("available") || "true").toLowerCase();
            if (availability === "false") {
                var dlcTarget = dataValue("cardUri", "card_uri", "modelUri", "model_uri", "dlcPath", "dlc_path");
                try {
                    var cinterForStatus = this.gCinter || window.Cinter || null;
                    var msg = "Model download required: " + (dataValue("name") || optionDisplayLabel(changeInfo.value) || changeInfo.value || "selected model");
                    if (cinterForStatus && typeof cinterForStatus.UpdateStatusBar === "function") cinterForStatus.UpdateStatusBar(msg, { origin: "aictrl.model", state: "warning" });
                    else if (cinterForStatus && typeof cinterForStatus.UpdateStatus === "function") cinterForStatus.UpdateStatus(msg);
                    if (dlcTarget && /^https?:/i.test(dlcTarget)) window.open(dlcTarget, "_blank", "noopener");
                } catch (_) { }
            }

            var selectionKind = dataValue("selectionKind", "selection_kind");
            var selectedOptionFromMenu = null;
            if (!selectionKind && (canonicalId === "model_preset" || canonicalId === "model_select")) {
                selectedOptionFromMenu = this.GetModelOptionByValue(changeInfo.value || dataValue("id") || dataValue("value"));
                selectionKind = cleanLocal(selectedOptionFromMenu && (selectedOptionFromMenu.selection_kind || selectedOptionFromMenu.selectionKind));
            }
            if (canonicalId === "style_preset" || canonicalId === "style_select" || canonicalId === "style_lora_preset" || canonicalId === "style_lora_id") {
                // The app-owned Style menu returns preset rows. They are still a
                // style selection, not a base-model selection. Treating
                // selection_kind=style_preset as a model row caused the generic
                // model branch below to reset the style straight back to Base.
                selectionKind = "style_lora";
            }
            var styleValue = String(changeInfo.value || dataValue("value") || dataValue("id") || "").trim();
            if ((canonicalId === "style_preset" || canonicalId === "style_select" || canonicalId === "style_lora_preset" || canonicalId === "style_lora_id") && (styleValue === "Base" || styleValue === "")) {
                metadata.style_lora_preset = "none";
                metadata.style_lora_id = "none";
                metadata.style_lora_name = "No LoRA";
                metadata.style_lora_path = "";
                metadata.style_lora_prompt_key = "";
                metadata.style_lora_descriptor_token = "";
                metadata.style_lora_base_model_id = "";
                metadata.style_lora_base_path = "";
                metadata.style_lora_runtime = "";
                metadata.style_lora_family = "";
                metadata.lora_path = "";
                metadata.model_lora_model_id = "";
                metadata.model_lora_path = "";
                metadata.model_lora_runtime = "";
                metadata.model_lora_family = "";
                metadata.model_loras_json = "";
                metadata.workflow = "";
                metadata.workflow_model_id = "";
                metadata.workflow_path = "";
                metadata.style_name = "Base";
                metadata.style_preset = "Base";
                metadata.style_preset_id = "Base";
                metadata.style_description = "";
                try { console.info("[AICTRL] style menu changed", { style: "Base", lora: "none" }); } catch (_) { }
                return metadata;
            }
            if (selectionKind === "style_lora") {
                var loraId = dataValue("loraModelId", "lora_model_id", "manifestModelId", "manifest_model_id", "id") || changeInfo.value || "none";
                var manifestLora = loraId && loraId !== "none" ? findManifestOption.call(this, "style_lora", loraId) : null;
                var loraName = this.CleanCompositorDisplayName(dataValue("name") || cleanLocal(manifestLora && (manifestLora.display_name || manifestLora.name || manifestLora.label)) || loraId);
                var loraFile = dataValue("fileName", "file_name", "modelFilePath", "model_file_path") || optionValue(manifestLora, "file_name", "fileName") || optionValue(manifestLora, "model_file_path", "modelFilePath");
                if (loraFile.indexOf("|") >= 0) loraFile = loraFile.split("|").pop();
                var loraPromptKey = dataValue("promptKey", "prompt_key") || dataValue("descriptorToken", "descriptor_token") || optionValue(manifestLora, "prompt_key", "promptKey") || optionValue(manifestLora, "descriptor_token", "descriptorToken") || loraName;
                var loraSign = (dataValue("promptInjection", "prompt_injection") || optionValue(manifestLora, "prompt_injection", "promptInjection")) === "-" ? "-1.0" : "+1.0";
                var loraPath = dataValue("loraPath", "lora_path", "modelFilePath", "model_file_path") || optionValue(manifestLora, "lora_path", "loraPath") || optionValue(manifestLora, "model_file_path", "modelFilePath");
                var baseModelId = dataValue("baseModelId", "base_model_id", "modelBaseModelId", "model_base_model_id") || optionValue(manifestLora, "base_model_id", "baseModelId") || optionValue(manifestLora, "model_base_model_id", "modelBaseModelId");
                if (baseModelId === loraId) baseModelId = "";
                var basePath = dataValue("basePath", "base_path", "modelBasePath", "model_base_path");
                var workflowName = dataValue("workflow");
                var loraRuntime = dataValue("modelRuntime", "model_runtime");
                var loraFamily = dataValue("modelFamily", "model_family");
                var isWorkflowStyle =
                    workflowName === "cubemap-panorama" ||
                    loraRuntime === "workflow" ||
                    loraFamily === "cubemap-panorama" ||
                    String(loraFile || "").toLowerCase() === "workflow.json" ||
                    String(loraPath || "").toLowerCase().endsWith("workflow.json");

                metadata.style_lora_preset = loraId;
                metadata.style_lora_id = loraId;
                metadata.style_lora_name = loraName;
                metadata.style_lora_path = loraPath;
                metadata.style_lora_prompt_key = loraPromptKey;

                // The visible Style Preset row is a LoRA selector.  Keep the
                // display preset in sync with the selected adapter instead of
                // leaving the old Base value in metadata for the next render pass
                // to snap the UI and card text back to Base.
                if (loraId && loraId !== "none") {
                    metadata.style_name = optionDisplayLabel(styleValue) || loraName || styleValue;
                    metadata.style_preset = styleValue;
                    metadata.style_preset_id = styleValue;
                } else {
                    metadata.style_name = "Base";
                    metadata.style_preset = "Base";
                    metadata.style_preset_id = "Base";
                }
                metadata.style_lora_descriptor_token = dataValue("descriptorToken", "descriptor_token");
                metadata.style_lora_base_model_id = baseModelId;
                metadata.style_lora_base_path = basePath;
                metadata.style_lora_runtime = isWorkflowStyle ? "workflow" : loraRuntime;
                metadata.style_lora_family = isWorkflowStyle ? (workflowName || "cubemap-panorama") : loraFamily;
                metadata.workflow = isWorkflowStyle ? (workflowName || "cubemap-panorama") : "";
                metadata.workflow_model_id = isWorkflowStyle ? loraId : "";
                metadata.workflow_path = isWorkflowStyle ? loraPath : "";
                metadata.workflow_output_width = isWorkflowStyle ? dataValue("outputWidth", "output_width") : "";
                metadata.workflow_output_height = isWorkflowStyle ? dataValue("outputHeight", "output_height") : "";
                metadata.workflow_face_size = isWorkflowStyle ? dataValue("faceSize", "face_size") : "";
                metadata.lora_path = isWorkflowStyle ? "" : loraPath;
                metadata.model_lora_model_id = loraId;
                metadata.model_lora_path = loraPath;
                metadata.model_lora_runtime = isWorkflowStyle ? "workflow" : loraRuntime;
                metadata.model_lora_family = isWorkflowStyle ? (workflowName || "cubemap-panorama") : loraFamily;
                if (!isWorkflowStyle && loraId && loraId !== "none" && loraPath) {
                    var descriptorFile = (loraFile || loraPath.split(/[\/]/).pop() || "").trim();
                    metadata.model_lora_file_name = descriptorFile;
                    metadata.model_lora_prompt_key = loraPromptKey;
                    metadata.style_description = "[ " + loraPromptKey + loraSign + "|" + descriptorFile + " ]";
                    try {
                        metadata.model_loras_json = JSON.stringify([{ id: loraId, path: loraPath, file_name: descriptorFile, prompt_key: loraPromptKey, sign: loraSign.charAt(0), weight: Math.abs(parseFloat(loraSign) || 1.0) }]);
                    } catch (_) { metadata.model_loras_json = ""; }
                }
                try { console.info("[AICTRL] style menu changed", { style: metadata.style_name, lora: loraId, path: loraPath, base: baseModelId }); } catch (_) { }

                /*
                LoRA rows are adapters, never base pipelines. The selected base
                model was committed by Forge before this style was offered. Keep
                that base contract intact and validate the LoRA declaration
                against it; do not search another manifest or clear base fields.
                */
                var selectedBaseId = cleanLocal(metadata.sd_model_id || metadata.model_id || "");
                var selectedBaseFilePath = cleanLocal(metadata.sd_model_file_path || metadata.model_file_path || metadata.model_base_path || metadata.sd_model_base_path || "");
                if (!/\.(safetensors|ckpt)$/i.test(selectedBaseFilePath)) selectedBaseFilePath = "";
                if (loraId === "none") {
                    metadata.model_lora_model_id = "";
                    metadata.model_lora_path = "";
                    metadata.model_lora_runtime = "";
                    metadata.model_lora_family = "";
                    metadata.lora_path = "";
                    metadata.style_lora_base_model_id = "";
                    metadata.style_lora_base_path = "";
                } else if (isWorkflowStyle) {
                    metadata.model_base_model_id = selectedBaseId;
                    metadata.model_base_path = selectedBaseFilePath;
                } else {
                    if (!selectedBaseId || !selectedBaseFilePath) {
                        throw new Error("AICTRL LoRA contract error: selected base model is missing id or model_file_path.");
                    }
                    if (baseModelId && baseModelId !== selectedBaseId) {
                        throw new Error("AICTRL LoRA contract error: style base_model_id " + baseModelId + " does not match selected base model " + selectedBaseId + ".");
                    }
                    metadata.model_base_model_id = selectedBaseId;
                    metadata.model_base_path = selectedBaseFilePath;
                    metadata.model_id = selectedBaseId;
                    metadata.model_file_path = selectedBaseFilePath;
                    metadata.sd_model_id = selectedBaseId;
                    metadata.sd_model_preset = metadata.sd_model_preset || selectedBaseId;
                    metadata.sd_model_file_path = selectedBaseFilePath;
                }

                // Workflow rows are not LoRA adapters. Do not create a fake
                // [ panorama|workflow.json ] descriptor; that causes the runtime
                // to try loading workflow.json as LoRA weights.
                var presetDescriptor = dataValue("descriptor", "desc");
                metadata.style_description = (loraId === "none" || isWorkflowStyle)
                    ? ""
                    : (presetDescriptor || (loraFile ? ("[ " + loraPromptKey + loraSign + "|" + loraFile + " ]") : ""));
                this.NormalizeCompositorDisplayMetadata(metadata);
                return metadata;
            }

            var selectedModelId = dataValue("id") || metadata.model_id || changeInfo.value;
            var selectedModelName = this.CleanCompositorDisplayName(dataValue("name") || optionDisplayLabel(selectedModelId) || selectedModelId);
            if (canonicalId === "model_preset" || canonicalId === "model_select") {
                metadata.style_name = "Base";
                metadata.style_preset = "Base";
                metadata.style_preset_id = "Base";
                metadata.style_description = "";
            }
            metadata.model = selectedModelName;
            metadata.model_preset = selectedModelName;
            metadata.model_preset_id = selectedModelId;
            metadata.sd_model_preset = selectedModelId;
            metadata.sd_model_id = selectedModelId;
            metadata.sd_model_name = selectedModelName;
            metadata.model_id = selectedModelId;
            metadata.model_name = selectedModelName;
            metadata.workflow = "";
            metadata.workflow_runtime = "";
            metadata.workflow_model_id = "";
            metadata.workflow_path = "";
            metadata.model_lora_model_id = "";
            metadata.model_lora_path = "";
            metadata.model_lora_runtime = "";
            metadata.model_lora_family = "";
            metadata.model_file_name = dataValue("fileName", "file_name") || metadata.model_file_name || "";
            metadata.model_single_file = dataValue("singleFile", "single_file") || metadata.model_single_file || "";
            metadata.model_repo_id = dataValue("repoId", "repo_id") || metadata.model_repo_id || "";
            metadata.model_card_uri = dataValue("cardUri", "card_uri") || metadata.model_card_uri || "";
            metadata.model_model_uri = dataValue("modelUri", "model_uri") || metadata.model_model_uri || "";
            metadata.model_prompt_key = dataValue("promptKey", "prompt_key") || metadata.model_prompt_key || "";
            metadata.model_prompt_injection = dataValue("promptInjection", "prompt_injection") || metadata.model_prompt_injection || "";
            metadata.model_bucket = dataValue("bucket") || metadata.model_bucket || "";
            metadata.model_size = dataValue("size") || metadata.model_size || "";
            metadata.model_tested = dataValue("tested") || metadata.model_tested || "";
            metadata.model_available = dataValue("available") || metadata.model_available || "";
            metadata.model_updatable = dataValue("updatable") || metadata.model_updatable || "";
            metadata.model_image_size = dataValue("imageSize", "image_size") || metadata.model_image_size || "";
            metadata.model_token_count = dataValue("tokenCount", "token_count") || metadata.model_token_count || "";
            metadata.model_dlc_name = dataValue("dlcName", "dlc_name") || metadata.model_dlc_name || "";
            metadata.model_dlc_path = dataValue("dlcPath", "dlc_path") || metadata.model_dlc_path || "";
            metadata.model_path = dataValue("modelPath", "model_path") || metadata.model_path || "";
            metadata.model_output_path = dataValue("modelOutputPath", "model_output_path") || metadata.model_output_path || "";
            metadata.model_runtime = dataValue("modelRuntime", "model_runtime") || metadata.model_runtime || "";
            metadata.model_family = dataValue("modelFamily", "model_family") || metadata.model_family || "";
            metadata.model_source = dataValue("modelSource", "model_source") || metadata.model_source || "";
            metadata.model_has_onnx = dataValue("hasOnnx", "has_onnx") || metadata.model_has_onnx || "";
            metadata.model_has_baked_diffusers = dataValue("hasBakedDiffusers", "has_baked_diffusers") || metadata.model_has_baked_diffusers || "";
            metadata.model_onnx_dir = dataValue("onnxDir", "onnx_dir") || metadata.model_onnx_dir || "";
            metadata.model_baked_diffusers_dir = dataValue("bakedDiffusersDir", "baked_diffusers_dir") || metadata.model_baked_diffusers_dir || "";
            metadata.model_base_model_id = dataValue("baseModelId", "base_model_id") || metadata.model_base_model_id || "";
            metadata.model_base_path = dataValue("basePath", "base_path") || metadata.model_base_path || "";
            metadata.model_lora_model_id = dataValue("loraModelId", "lora_model_id") || metadata.model_lora_model_id || "";
            metadata.model_lora_path = dataValue("loraPath", "lora_path") || metadata.model_lora_path || "";
            var selectedModelForOperation = selectedOptionFromMenu || this.GetModelOptionByValue(selectedModelId) || { id: selectedModelId, value: selectedModelId, name: selectedModelName, selection_kind: selectionKind, imaging_operation: dataValue("imagingOperation", "imaging_operation"), requires_source_image: dataValue("requiresSourceImage", "requires_source_image") };
            metadata.imaging_operation = selectionKind === "imaging_model" ? this.NormalizeImagingOperationForModel(selectedModelForOperation) : "";
            metadata.requires_source_image = selectionKind === "imaging_model" ? "true" : "";
            try { console.info("[AICTRL] ApplyPanelChange model", { value: selectedModelId, kind: selectionKind, operation: metadata.imaging_operation, source: this.GetCurrentSourceImageValue(workspace, document) }); } catch (_) { }
            if (canonicalId === "model_preset" || canonicalId === "model_select") {
                // Do not mutate the rendered Style control here. Forge owns the
                // menu and will render the CinterSteam-compatible style source.
                // Metadata is reset below; the plugin only consumes the choice.
            }

            if (selectionKind === "llm") {
                metadata.llm_model_id = metadata.model_id;
                metadata.llm_model_name = metadata.model_name;
                metadata.llm_model_runtime = metadata.model_runtime;
                metadata.llm_model_path = dataValue("modelFilePath", "model_file_path", "modelPath", "model_path") || metadata.model_path || "";
                this.SyncLLMHiddenFieldsFromOption(option);
            } else {
                // Selecting a base SD/SDXL model clears any stale LoRA/style
                // descriptor from a previous selection. LoRA rows rebuild this
                // descriptor in the style_lora branch above.
                metadata.style_lora_preset = "none";
                metadata.style_lora_id = "none";
                metadata.style_lora_name = "No LoRA";
                metadata.style_lora_path = "";
                metadata.style_lora_prompt_key = "";
                metadata.style_lora_descriptor_token = "";
                metadata.style_lora_base_model_id = "";
                metadata.style_lora_base_path = "";
                metadata.lora_path = "";
                metadata.model_lora_model_id = "";
                metadata.model_lora_path = "";
                metadata.style_description = "";
            }

            if (selectionKind === "imaging_model") {
                this._lastSelectedImagingModel = selectedModelForOperation;
                try { this.RunSelectedImagingModelOperation(workspace, document, { force: true, modelOverride: selectedModelForOperation }); } catch (e) { console.warn("[AICTRL] imaging operation ApplyPanelChange start failed", e); }
            }

            if (selectionKind !== "llm" && metadata.model_prompt_key && metadata.model_file_name) {
                var sign = metadata.model_prompt_injection === "-" ? "-1.0" : "+1.0";
                var modelFileName = String(metadata.model_file_name || "");
                if (modelFileName.indexOf("|") >= 0) modelFileName = modelFileName.split("|").pop();
                metadata.style_description = "[ " + metadata.model_prompt_key + sign + "|" + modelFileName + " ]";
            }
        }

        this.NormalizeCompositorDisplayMetadata(metadata);
        return metadata;
    },

    GetCurrentModelDisplayText: function (doc) {
        doc = doc || document;
        var parts = [];
        try {
            var el = this.GetControlByNames(doc, ["model_preset", "model-preset", "model-select", "model_select"]);
            if (el) {
                if (el.value) parts.push(String(el.value));
                var host = el.closest ? el.closest('[data-popover="dropdown"], [data-control-type="popover-select"]') : null;
                var selected = host && host.querySelector ? host.querySelector('[data-role="option"][aria-selected="true"]') : null;
                var trigger = host && host.querySelector ? host.querySelector('[data-role="trigger"]') : null;
                if (selected && selected.textContent) parts.push(String(selected.textContent));
                if (trigger && trigger.textContent) parts.push(String(trigger.textContent));
            }
        } catch (_) { }
        return parts.join(" ").replace(/\s+/g, " ").trim();
    },

    // Dispatch inline Forge actions such as prompt generation, title generation, and seed randomization.
    HandleGenerateRequest: function (workspace, payload, formElement) {
        workspace = workspace || (this.gCinter && this.gCinter.gCurrentWorkspace) || null;
        var model = this.GetCurrentModelOptionFromUI(workspace, document);
        if (!this.IsImagingModelOption(model)) {
            var rawModelText = this.GetCurrentModelDisplayText(document);
            if (!rawModelText && payload) rawModelText = String(payload.model_name || payload.model_id || payload.imaging_operation || "");
            var fallbackOp = this.NormalizeImagingOperationForModel({ id: rawModelText, name: rawModelText, imaging_operation: payload && payload.imaging_operation, selection_kind: "imaging_model" });
            if (!fallbackOp) return false;
            model = this.GetModelOptionByValue(rawModelText) || { id: rawModelText || fallbackOp, value: rawModelText || fallbackOp, name: rawModelText || fallbackOp, selection_kind: "imaging_model", imaging_operation: fallbackOp, model_runtime: "imaging", model_family: "imaging", requires_source_image: "true" };
        }
        var operation = this.NormalizeImagingOperationForModel(model);
        console.info("[AICTRL] Generate rerouted to imaging operation", { operation: operation, model: model && (model.id || model.value || model.name) });
        if (!operation) return false;
        this.RunSelectedImagingModelOperation(workspace, document, { force: true, modelOverride: model });
        return true;
    },

    HandleHostAction: function (actionId, context) {
        console.log("[AICTRL] HandleHostAction", actionId, context);
        var workspace = context && context.workspace ? context.workspace : null;
        if (!workspace) return false;

        actionId = String(actionId || "").trim().toLowerCase();
        if (actionId === "generate-prompt" || actionId === "prompt-generate") return this.GenerateRandomPrompt(workspace);
        if (actionId === "generate-title" || actionId === "title-generate") return this.GenerateTitle(workspace);
        if (actionId === "clear-prompt" || actionId === "prompt-clear") return workspace.ClearPrompt();
        if (actionId === "seed-randomize") {
            var seedToggle = document.getElementById("seed-randomize");
            if (seedToggle) {
                seedToggle.checked = !seedToggle.checked;
                return workspace.ToggleRandom(seedToggle);
            }
            return false;
        }

        return false;
    },


    // ---------------------------------------------------------------------
    // AI text request contract
    // ---------------------------------------------------------------------
    // Text actions must submit the same hidden LLM fields as image generation.
    // The backend is intentionally strict and does not infer/fallback models.
    // Read a hidden/input field by id or name.
    GetHiddenFieldValue: function (idOrName) {
        var el = document.getElementById(idOrName);
        if (!el) el = document.querySelector("[name='" + idOrName + "']");
        return el ? String(el.value || "").trim() : "";
    },


    // Write a hidden/input field by id or name without requiring the caller to know the exact selector.
    SetFieldValueIfPresent: function (idOrName, value) {
        value = value == null ? "" : String(value);
        var el = document.getElementById(idOrName);
        if (!el) {
            try { el = document.querySelector("[name='" + idOrName + "']"); } catch (_) { el = null; }
        }
        if (el) {
            el.value = value;
            return true;
        }
        return false;
    },

    // Copy the selected LLM option into the strict hidden-field contract required by CinterSpeak.
    SyncLLMHiddenFieldsFromOption: function (option) {
        if (!option || !option.dataset) return false;

        var dataset = option.dataset;
        var kind = String(dataset.selectionKind || dataset.selection_kind || "").trim();
        if (kind !== "llm") return false;

        function d() {
            for (var i = 0; i < arguments.length; i++) {
                var key = arguments[i];
                if (dataset[key] !== undefined && dataset[key] !== null && String(dataset[key]) !== "") {
                    return String(dataset[key]);
                }
            }
            return "";
        }

        var id = d("id") || String(option.value || "");
        var name = d("name") || this.CleanModelOptionLabel(option.textContent || "") || id;
        var runtime = d("modelRuntime", "model_runtime");
        var path = d("modelFilePath", "model_file_path", "modelPath", "model_path");

        var contract = this.NormalizeLLMContractAliases({
            llm_model_id: id,
            llm_model_name: name,
            llm_model_runtime: runtime,
            llm_model_path: path
        });

        this.ApplyLLMContractToHiddenFields(contract);
        this.StoreSelectedLLMContract(contract);
        this.UpdateLLMVisualSelection(contract);

        console.log("[AICTRL] synced selected LLM", contract);
        return true;
    },

    // Remove UI-only menu decorations before values are used as printed card text.
    CleanCompositorDisplayName: function (label) {
        var text = String(label || "")
            .replace(/[\s\u00A0]+/g, " ")
            .trim();

        // Menu rows can be decorated by PanelRenderer with install/status icons,
        // checkmarks, chevrons, and file-size badges.  Those are UI state, not
        // card text.  Strip them in the AICTRL plugin before metadata reaches
        // the generic compositor/text renderer.
        text = text.replace(/[\uFE0E\uFE0F]/g, "");
        text = text.replace(/[✓✔✅⬇↧🔧🛠⚠⚙▾▸▹▶▼▲]/g, " ");
        text = text.replace(/\s*\(\s*Download\s*\)\s*$/i, "");
        text = text.replace(/\s*(?:[•·|,-]\s*)?\(?\d+(?:\.\d+)?\s*(?:B|KB|MB|GB|TB|KiB|MiB|GiB)\)?\s*$/i, "");
        text = text.replace(/\s{2,}/g, " ").trim();
        return text;
    },

    // Normalize only display-name metadata.  Stable ids, paths, descriptors,
    // and LoRA contracts are intentionally left untouched for the backend.
    NormalizeCompositorDisplayMetadata: function (metadata) {
        if (!metadata || typeof metadata !== "object") return metadata;
        var keys = [
            "model",
            "model_name",
            "model_preset",
            "sd_model_name",
            "style_name",
            "style_lora_name"
        ];
        for (var i = 0; i < keys.length; i++) {
            var key = keys[i];
            if (metadata[key] != null && String(metadata[key]).trim() !== "") {
                metadata[key] = this.CleanCompositorDisplayName(metadata[key]);
            }
        }

        if ((!metadata.style_name || String(metadata.style_name).trim() === "") && metadata.style_lora_name) {
            metadata.style_name = this.CleanCompositorDisplayName(metadata.style_lora_name);
        }
        if ((!metadata.model_name || String(metadata.model_name).trim() === "") && metadata.sd_model_name) {
            metadata.model_name = this.CleanCompositorDisplayName(metadata.sd_model_name);
        }
        if ((!metadata.sd_model_name || String(metadata.sd_model_name).trim() === "") && metadata.model_name) {
            metadata.sd_model_name = this.CleanCompositorDisplayName(metadata.model_name);
        }
        return metadata;
    },

    PrepareCompositorDisplayText: function (metadata, workspace, doc) {
        metadata = metadata && typeof metadata === "object" ? metadata : {};
        doc = doc || (typeof document !== "undefined" ? document : null);

        function clean(v) { return String(v === undefined || v === null ? "" : v).trim(); }
        function first() {
            for (var i = 0; i < arguments.length; i++) {
                var v = clean(arguments[i]);
                if (v) return v;
            }
            return "";
        }
        function setField(id, value) {
            if (!doc || !id) return;
            var el = null;
            try {
                el = doc.getElementById(id);
                if (!el && doc.querySelector) el = doc.querySelector("[name='" + String(id).replace(/'/g, "\\'") + "']");
            } catch (_) { el = null; }
            if (!el) return;
            try { if ("value" in el) el.value = value == null ? "" : String(value); else el.textContent = value == null ? "" : String(value); } catch (_) { }
        }

        var modelOption = null;
        var modelIds = [
            metadata.sd_model_preset,
            metadata.model_preset,
            metadata.sd_model_id,
            metadata.model_id,
            metadata.model_base_model_id
        ];
        for (var mi = 0; mi < modelIds.length && !modelOption; mi++) modelOption = this.GetModelOptionByValue(modelIds[mi]);

        var modelText = this.CleanCompositorDisplayName(first(
            modelOption && (modelOption.display_name || modelOption.name || modelOption.title),
            metadata.sd_model_name,
            metadata.model_name
        ));

        var loraId = first(metadata.style_lora_id, metadata.style_lora_preset, metadata.model_lora_model_id, metadata.style_preset, metadata.style_preset_id);
        var loraOption = this.GetStyleLoraOptionByValue(loraId);
        var styleText = "";
        if (!loraId || loraId === "Base" || loraId === "none") {
            styleText = "Base";
        } else {
            styleText = this.CleanCompositorDisplayName(first(
                loraOption && (loraOption.display_name || loraOption.name || loraOption.title),
                metadata.style_lora_name,
                metadata.style_name,
                loraId
            ));
        }

        if (modelText) {
            metadata.model_name = modelText;
            metadata.sd_model_name = modelText;
            setField("model-name", modelText);
            setField("model_name", modelText);
            setField("sd-model-name", modelText);
            setField("sd_model_name", modelText);
        }
        if (styleText) {
            metadata.style_name = styleText;
            if (styleText !== "Base") metadata.style_lora_name = styleText;
            setField("style-name", styleText);
            setField("style_name", styleText);
            setField("style-lora-name", styleText === "Base" ? "No LoRA" : styleText);
            setField("style_lora_name", styleText === "Base" ? "No LoRA" : styleText);
        }

        this.NormalizeCompositorDisplayMetadata(metadata);
        try {
            console.info("[AICTRL] compositor display text prepared", { model: metadata.model_name || metadata.sd_model_name || "", style: metadata.style_name || "" });
        } catch (_) { }
        return metadata;
    },

    // Remove visual checkmarks/spacing from option labels before storing display names.
    CleanModelOptionLabel: function (label) {
        return this.CleanCompositorDisplayName(label);
    },

    // Return the model option kind: sd_model, llm, or style_lora.
    OptionKind: function (opt) {
        if (!opt || !opt.dataset) return "";
        return String(
            opt.dataset.selectionKind ||
            opt.dataset.selection_kind ||
            ""
        ).trim();
    },

    // Return the stable model id from option dataset/value.
    OptionModelId: function (opt) {
        if (!opt) return "";
        var ds = opt.dataset || {};
        return String(ds.id || ds.modelId || ds.model_id || opt.value || "").trim();
    },

    // Update visible checkmark state for LLM options without changing the actual option value.
    SetOptionVisualSelected: function (opt, selected) {
        if (!opt) return;
        var ds = opt.dataset || {};
        var base = String(ds.name || ds.label || "").trim();
        if (!base) base = this.CleanModelOptionLabel(opt.textContent || opt.label || opt.value || "");
        if (!base) base = String(opt.value || "");

        var prefix = "\u00A0\u00A0\u00A0";
        var text = prefix + (selected ? "✓ " : "") + base;
        opt.textContent = text;
        opt.label = text;
        opt.dataset.visualSelected = selected ? "true" : "false";
    },

    // Keep all LLM menu instances visually in sync with the selected/stored contract.
    UpdateLLMVisualSelection: function (contractOrOption) {
        var id = "";
        if (contractOrOption && contractOrOption.dataset) {
            id = this.OptionModelId(contractOrOption);
        } else if (contractOrOption) {
            id = String(contractOrOption.llm_model_id || contractOrOption.model_id || "").trim();
        }
        if (!id) return false;

        var changed = false;
        var selects = [];
        try { selects = Array.prototype.slice.call(document.querySelectorAll("select")); } catch (_) { selects = []; }

        for (var i = 0; i < selects.length; i++) {
            var select = selects[i];
            var options = select && select.options ? select.options : [];
            for (var j = 0; j < options.length; j++) {
                var opt = options[j];
                if (this.OptionKind(opt) !== "llm") continue;
                var selected = this.OptionModelId(opt) === id;
                this.SetOptionVisualSelected(opt, selected);
                if (selected) changed = true;
            }
        }
        return changed;
    },


    // LocalStorage key for the selected LLM contract.
    LLMSelectionStorageKey: function () {
        return "CinterForge.AICTRL.selectedLLM.v1";
    },

    // Keep request paths portable.  The backend resolves these through DLC path helpers.
    IsPortableRelativePath: function (value) {
        var text = String(value === undefined || value === null ? "" : value).trim().replace(/\\/g, "/");
        if (!text) return false;
        if (/^(https?:|file:|data:|blob:)/i.test(text)) return false;
        if (text.charAt(0) === "/" || /^[A-Za-z]:\//.test(text)) return false;
        if (text.split("/").indexOf("..") >= 0) return false;
        return true;
    },

    // Validate the minimum fields needed before text actions can call the backend.
    IsValidLLMContract: function (contract) {
        if (!contract) return false;
        var id = String(contract.llm_model_id || contract.model_id || "").trim();
        var runtime = String(contract.llm_model_runtime || contract.model_runtime || "").trim().toLowerCase();
        var path = String(contract.llm_model_path || contract.model_path || "").trim();
        if (!runtime || !id) return false;
        if (runtime === "gguf" && !this.IsPortableRelativePath(path)) return false;
        return true;
    },

    // Persist a valid LLM contract so prompt/title actions keep working after UI refresh.
    StoreSelectedLLMContract: function (contract) {
        if (!this.IsValidLLMContract(contract)) return false;
        try {
            localStorage.setItem(this.LLMSelectionStorageKey(), JSON.stringify(contract));
            return true;
        } catch (_) {
            return false;
        }
    },

    // Read a previously stored LLM contract, ignoring malformed or incomplete entries.
    LoadStoredLLMContract: function () {
        try {
            var raw = localStorage.getItem(this.LLMSelectionStorageKey());
            if (!raw) return null;
            var contract = JSON.parse(raw);
            return this.IsValidLLMContract(contract) ? contract : null;
        } catch (_) {
            return null;
        }
    },

    // Normalize llm_* and legacy model_* aliases into one strict text contract.
    NormalizeLLMContractAliases: function (contract) {
        contract = contract || {};
        var id = String(contract.llm_model_id || contract.model_id || "").trim();
        var name = String(contract.llm_model_name || contract.model_name || id).trim();
        var runtime = String(contract.llm_model_runtime || contract.model_runtime || "").trim().toLowerCase();
        var path = String(contract.llm_model_path || contract.model_path || contract.model_file_path || contract.modelFilePath || "").trim().replace(/\\/g, "/");
        if (!this.IsPortableRelativePath(path)) path = "";

        return {
            llm_model_id: id,
            llm_model_name: name,
            llm_model_runtime: runtime,
            llm_model_path: path,
            model_id: id,
            model_name: name,
            model_runtime: runtime,
            model_path: path
        };
    },

    // Push the normalized text contract into all supported hidden-field ids/names.
    ApplyLLMContractToHiddenFields: function (contract) {
        contract = this.NormalizeLLMContractAliases(contract);

        this.SetFieldValueIfPresent("llm-model-id", contract.llm_model_id);
        this.SetFieldValueIfPresent("llm_model_id", contract.llm_model_id);
        this.SetFieldValueIfPresent("llm-model-name", contract.llm_model_name);
        this.SetFieldValueIfPresent("llm_model_name", contract.llm_model_name);
        this.SetFieldValueIfPresent("llm-model-runtime", contract.llm_model_runtime);
        this.SetFieldValueIfPresent("llm_model_runtime", contract.llm_model_runtime);
        this.SetFieldValueIfPresent("llm-model-path", contract.llm_model_path);
        this.SetFieldValueIfPresent("llm_model_path", contract.llm_model_path);
        this.UpdateLLMVisualSelection(contract);
        return contract;
    },

    // Find the currently selected LLM option across the generic model selects.
    FindSelectedLLMOption: function () {
        var preferred = [];
        try {
            preferred = Array.prototype.slice.call(document.querySelectorAll(
                "select#model_preset, select[name='model_preset'], select[id*='model'], select[name*='model']"
            ));
        } catch (_) {
            preferred = [];
        }

        for (var p = 0; p < preferred.length; p++) {
            var preferredOpt = preferred[p] && preferred[p].selectedOptions ? preferred[p].selectedOptions[0] : null;
            if (this.OptionKind(preferredOpt) === "llm") return preferredOpt;
        }

        var selects = [];
        try { selects = Array.prototype.slice.call(document.querySelectorAll("select")); } catch (_) { selects = []; }
        for (var i = 0; i < selects.length; i++) {
            var select = selects[i];
            var opt = select && select.selectedOptions ? select.selectedOptions[0] : null;
            if (this.OptionKind(opt) === "llm") return opt;
        }

        return null;
    },

    // Build a strict LLM contract from the selected menu option metadata.
    ContractFromSelectedLLMOption: function () {
        var opt = this.FindSelectedLLMOption();
        if (!opt || !opt.dataset) {
            return null;
        }

        var dataset = opt.dataset;
        function d() {
            for (var i = 0; i < arguments.length; i++) {
                var key = arguments[i];
                if (dataset[key] !== undefined && dataset[key] !== null && String(dataset[key]) !== "") {
                    return String(dataset[key]);
                }
            }
            return "";
        }

        var id = d("id") || String(opt.value || "");
        var name = d("name") || this.CleanModelOptionLabel(opt.textContent || "") || id;
        var runtime = d("modelRuntime", "model_runtime").toLowerCase();
        var path = d("modelFilePath", "model_file_path", "modelPath", "model_path");

        var contract = this.NormalizeLLMContractAliases({
            llm_model_id: id,
            llm_model_name: name,
            llm_model_runtime: runtime,
            llm_model_path: path
        });

        return this.IsValidLLMContract(contract) ? contract : null;
    },

    // Convenience wrapper for syncing the current selected LLM into hidden fields.
    SyncSelectedLLMHiddenFields: function () {
        var opt = this.FindSelectedLLMOption();
        return this.SyncLLMHiddenFieldsFromOption(opt);
    },

    // Ensure Forge-generated hidden fields and the LLM text contract are current before requests.
    EnsureHiddenFieldsSynced: function (workspace) {
        try {
            this.SyncGenerateFields(workspace, document);
            if (!this.SyncSelectedLLMHiddenFields()) {
                var stored = this.LoadStoredLLMContract();
                if (this.IsValidLLMContract(stored)) {
                    this.ApplyLLMContractToHiddenFields(stored);
                    this.UpdateLLMVisualSelection(stored);
                }
            }
        } catch (e) {
            console.warn("[AICTRL] failed to sync hidden generate fields", e);
        }
    },


    // Load CinterAIContracts.js when text actions need the shared contract helper.
    EnsureCinterAIContractsLoaded: function () {
        if (window.CinterAIContracts) return Promise.resolve(window.CinterAIContracts);

        var urls = [
            "/Code/Cinter/Communications/CinterAIContracts.js",
            "./Code/Cinter/Communications/CinterAIContracts.js",
            "/CinterWebApp/static/Code/Cinter/Communications/CinterAIContracts.js"
        ];

        return new Promise(function (resolve, reject) {
            var index = 0;
            var lastError = null;

            function next() {
                if (window.CinterAIContracts) {
                    resolve(window.CinterAIContracts);
                    return;
                }

                if (index >= urls.length) {
                    reject(new Error("CinterAIContracts.js could not be loaded. " + String(lastError || "")));
                    return;
                }

                var url = urls[index++];
                var existing = document.querySelector('script[data-cinter-ai-contracts="' + url + '"]');
                if (existing) {
                    existing.addEventListener("load", function () {
                        if (window.CinterAIContracts) resolve(window.CinterAIContracts);
                        else next();
                    }, { once: true });
                    existing.addEventListener("error", function (e) {
                        lastError = e;
                        next();
                    }, { once: true });
                    return;
                }

                var script = document.createElement("script");
                script.src = url;
                script.async = false;
                script.dataset.cinterAiContracts = url;
                script.onload = function () {
                    if (window.CinterAIContracts) resolve(window.CinterAIContracts);
                    else next();
                };
                script.onerror = function (e) {
                    lastError = e;
                    next();
                };
                document.head.appendChild(script);
            }

            next();
        });
    },

    // Fetch parsed generative model options from Cinter UI source caches.
    GetGenerativeModelSourceOptions: function (workspace) {
        try {
            var cinter = (workspace && workspace.gCinter) || this.gCinter || window.Cinter || null;
            var sources = cinter && cinter.cinteruiSources ? cinter.cinteruiSources : null;
            var templateName = String(
                (workspace && workspace.gCinter && workspace.gCinter.gCurrentTemplateName) ||
                (this.gCinter && this.gCinter.gCurrentTemplateName) ||
                (cinter && cinter.gCurrentTemplateName) ||
                ""
            ).trim();
            var scoped = templateName ? (templateName + "::generative_models") : "";
            if (sources && scoped && Array.isArray(sources[scoped])) return sources[scoped];
            if (sources && Array.isArray(sources.generative_models)) return sources.generative_models;
        } catch (_) { }
        return [];
    },

    // Build a default LLM contract from loaded generative model options.
    ContractFromGenerativeModelOptions: function (workspace) {
        var options = this.GetGenerativeModelSourceOptions(workspace).slice();
        if (Array.isArray(this._aiCtrlAllGenerativeOptions)) options = options.concat(this._aiCtrlAllGenerativeOptions);
        var llm = null;

        for (var i = 0; i < options.length; i++) {
            var option = options[i] || {};
            if (String(option.is_group_header || "") === "true") continue;
            if (String(option.selection_kind || "") !== "llm") continue;
            if (String(option.default || "") === "true") {
                llm = option;
                break;
            }
            if (!llm) llm = option;
        }

        if (!llm) {
            throw new Error("AI text contract error: no LLM option found in generative_models. Fix generative_models.json.");
        }

        return {
            llm_model_id: String(llm.id || llm.value || ""),
            llm_model_name: String(llm.name || llm.label || llm.id || ""),
            llm_model_runtime: String(llm.model_runtime || llm.modelRuntime || llm.runtime || "").toLowerCase(),
            llm_model_path: String(llm.model_file_path || llm.modelFilePath || llm.model_path || llm.modelPath || "")
        };
    },

    // Build a default LLM contract directly from a loaded generative_models manifest payload.
    // This intentionally ignores stale hidden fields/localStorage so Generate Prompt starts from
    // the manifest default: defaults.llm_model_id (SmolLM2 unless the generated manifest changes).
    ContractFromManifestPayload: function (manifest) {
        manifest = manifest || {};
        var defaults = manifest.defaults || {};
        var defaultId = String(defaults.llm_model_id || "").trim();
        if (!defaultId) {
            throw new Error("AI text contract error: generative_models.json defaults.llm_model_id is missing. Fix the manifest generator.");
        }

        if (!Array.isArray(manifest.buckets)) {
            throw new Error("AI text contract error: generative_models.json missing required top-level 'buckets' array. Fix the manifest generator.");
        }

        var llm = null;
        for (var b = 0; b < manifest.buckets.length; b++) {
            var bucket = manifest.buckets[b] || {};
            if (!Array.isArray(bucket.models)) {
                throw new Error("AI text contract error: bucket '" + String(bucket.name || bucket.key || b) + "' missing required models array. Fix the manifest generator.");
            }
            for (var i = 0; i < bucket.models.length; i++) {
                var model = bucket.models[i] || {};
                var kind = String(model.selection_kind || "").trim();
                if (!kind) {
                    throw new Error("AI text contract error: generative_models row '" + String(model.id || model.name || i) + "' missing selection_kind. Fix the manifest generator.");
                }
                if (kind !== "llm") continue;
                if (String(model.id || "").trim() === defaultId) llm = model;
            }
        }

        if (!llm) {
            throw new Error("AI text contract error: defaults.llm_model_id '" + defaultId + "' was not found as an llm row. Fix the manifest generator.");
        }

        return {
            llm_model_id: String(llm.id || ""),
            llm_model_name: String(llm.name || llm.label || llm.id || ""),
            llm_model_runtime: String(llm.model_runtime || llm.modelRuntime || llm.runtime || "").toLowerCase(),
            llm_model_path: String(llm.model_file_path || llm.modelFilePath || llm.model_path || llm.modelPath || "")
        };
    },

    // Append the portable text contract. Intentionally omit filesystem paths;
    // CinterSpeak resolves the model id through the manifest at runtime.
    AppendPortableLLMContractParams: function (params, contract) {
        contract = this.NormalizeLLMContractAliases(contract);
        params.append("llm_model_id", contract.llm_model_id);
        params.append("llm_model_name", contract.llm_model_name);
        params.append("llm_model_runtime", contract.llm_model_runtime);
        if (contract.llm_model_path) params.append("llm_model_path", contract.llm_model_path);
        params.append("model_id", contract.model_id);
        params.append("model_name", contract.model_name);
        params.append("model_runtime", contract.model_runtime);
        if (contract.model_path) params.append("model_path", contract.model_path);
        return params;
    },

    // Build synchronous URLSearchParams for text endpoints from the loaded manifest default.
    // Synchronous callers can only use defaults already present in cinteruiSources; async callers
    // load the manifest explicitly below. Do not use stale hidden/localStorage LLM selections here.
    BuildLLMContractParams: function (workspace) {
        var params = new URLSearchParams();
        var contract = this.ContractFromGenerativeModelOptions(workspace);

        if (!this.IsValidLLMContract(contract)) {
            throw new Error("AI text contract error: default LLM in generative_models.json is invalid.");
        }

        contract = this.NormalizeLLMContractAliases(contract);
        this.ApplyLLMContractToHiddenFields(contract);
        this.StoreSelectedLLMContract(contract);
        this.AppendPortableLLMContractParams(params, contract);

        return params;
    },


    // Build URLSearchParams for text endpoints, loading the manifest default first.
    // Generate Prompt/Title should use defaults.llm_model_id (SmolLM2) unless the
    // generated manifest changes. Stale hidden fields/localStorage must not override it.
    BuildLLMContractParamsAsync: function (workspace) {
        var self = this;
        return Promise.resolve().then(function () {
            if (workspace && typeof workspace.EnsureCurrentTemplateLoaded === "function") {
                var maybe = workspace.EnsureCurrentTemplateLoaded();
                if (maybe && typeof maybe.then === "function") return maybe;
            }
            return true;
        }).then(function () {
            var params = new URLSearchParams();
            var contract = null;
            try {
                contract = self.NormalizeLLMContractAliases(self.ContractFromGenerativeModelOptions(workspace));
                if (!self.IsValidLLMContract(contract)) throw new Error("Installed LLM contract is incomplete");
            } catch (e) {
                return fetch('/cinter.models.list', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    cache: 'no-store',
                    body: JSON.stringify({ workspace: 'Forge', purpose: 'text-default' })
                }).then(function (response) {
                    return response.json().catch(function () { return null; }).then(function (result) {
                        if (!response.ok || !result || result.ok === false || !result.manifest) throw e;
                        return self.NormalizeLLMContractAliases(self.ContractFromManifestPayload(result.manifest));
                    });
                }).then(function (loadedContract) {
                    if (!self.IsValidLLMContract(loadedContract)) {
                        throw new Error("AI text contract error: default LLM in app generative_models.json is invalid or missing llm_model_path.");
                    }
                    self.ApplyLLMContractToHiddenFields(loadedContract);
                    self.StoreSelectedLLMContract(loadedContract);
                    self.UpdateLLMVisualSelection(loadedContract);
                    console.log("[AICTRL] default text LLM contract", loadedContract);
                    self.AppendPortableLLMContractParams(params, loadedContract);
                    return params;
                });
            }

            if (!self.IsValidLLMContract(contract)) {
                throw new Error("AI text contract error: default LLM in loaded template generative_models.json is invalid or missing llm_model_path.");
            }

            self.ApplyLLMContractToHiddenFields(contract);
            self.StoreSelectedLLMContract(contract);
            self.UpdateLLMVisualSelection(contract);
            console.log("[AICTRL] default text LLM contract", contract);
            self.AppendPortableLLMContractParams(params, contract);
            return params;
        });
    },

    // Legacy async URL builder that appends encoded prompt plus LLM contract params.
    BuildTextActionURLAsync: function (workspace, endpoint, prompt) {
        return this.BuildLLMContractParamsAsync(workspace).then(function (params) {
            var encodedPrompt = encodeURIComponent(String(prompt || ""));
            var suffix = params.toString();
            return workspace.viewerServiceBase + endpoint + "?" + encodedPrompt + (suffix ? "&" + suffix : "");
        });
    },

    // Legacy sync URL builder that appends encoded prompt plus LLM contract params.
    BuildTextActionURL: function (workspace, endpoint, prompt) {
        var params = this.BuildLLMContractParams(workspace);
        var encodedPrompt = encodeURIComponent(String(prompt || ""));
        var suffix = params.toString();
        return workspace.viewerServiceBase + endpoint + "?" + encodedPrompt + (suffix ? "&" + suffix : "");
    },



    // Preferred URL builder: sends prompt as a named query parameter with the LLM contract.
    BuildNormalizedTextActionURLAsync: function (workspace, endpoint, prompt) {
        return this.BuildLLMContractParamsAsync(workspace).then(function (params) {
            params.set("prompt", String(prompt || ""));
            params.set("llm_output_kind", endpoint === "/title" ? "title" : "prompt");
            params.set("llm_max_tokens", endpoint === "/title" ? "24" : "64");
            return workspace.viewerServiceBase + endpoint + "?" + params.toString();
        });
    },

    // Fetch a text endpoint with no caching so prompt/title results reflect the current request.
    FetchTextAction: function (url) {
        return fetch(url, {
            method: "GET",
            cache: "no-store",
            credentials: "same-origin"
        }).then(function (response) {
            if (!response.ok) {
                return response.text().then(function (body) {
                    var detail = body;
                    try { detail = JSON.parse(body).error || body; } catch (_) { }
                    throw new Error("HTTP " + response.status + ": " + String(detail || response.statusText).slice(0, 400));
                });
            }
            return response.text();
        });
    },

    // Ask the selected LLM to generate a Stable Diffusion prompt and sync it back into Forge controls.
    GenerateRandomPrompt: function (workspace, sourceElement) {
        if (!workspace) return false;

        var themes = [
            "Neon Wasteland",
            "Mecha Frontier",
            "Crystalpunk",
            "Forgotten Gods",
            "Cyber Ruins",
            "Quantum Rift",
            "Blood Circuit",
            "Dreamforge",
            "Voidwalker",
            "Solar Reign",
            "Echo City",
            "Iron Horizon",
            "Aetherfall",
            "Shadow Nexus"
        ];

        var self = this;
        var gDoc = document;
        var theme = themes[Math.round(Math.random() * (themes.length - 1))];
        var prompt = "Write one Stable Diffusion image prompt for the theme: " + theme + ". Use vivid comma-separated visual phrases. Less than 50 tokens. Output only the prompt text.";

        console.log("AICTRL GenerateRandomPrompt: " + prompt);
        try { workspace.gCinter.UpdateStatusBar("Generating prompt..."); } catch (_) { }

        this.BuildNormalizedTextActionURLAsync(workspace, "/chat", prompt).then(function (url) {
            return self.FetchTextAction(url);
        }).then(function (response_in) {
            var response = String(response_in || "").trim();
            if ((response.startsWith('"') && response.endsWith('"')) || (response.startsWith("'") && response.endsWith("'"))) {
                response = response.slice(1, -1).trim();
            }

            if (!response || response.length > 350 || response.split(/\s+/).length > 60 || /[\r\n•]|\b(?:please write|use only|output only|image prompt for|i understand)\b/i.test(response)) {
                throw new Error("The model returned instructions instead of a usable image prompt. Choose an instruction-tuned text model.");
            }
            console.log("AICTRL GenerateRandomPrompt Result: " + response);
            if (!workspace.setRenderedControlValue("prompt", response)) {
                var legacyPrompt = gDoc.getElementById("prompt-textarea-input");
                if (legacyPrompt) legacyPrompt.value = response;
            }

            workspace.setLegacyVisibleFieldValue("prompt-textarea-input", response);
            workspace.gCinter.UpdateStatusBar(response);
            workspace.controlCardDirty = true;
            self.SyncGenerateFields(workspace, gDoc);
            workspace.UpdateGenViewers(function () {
                workspace.controlCardDirty = false;
                workspace.PopulateUI();
            });
        }).catch(function (error) {
            console.error("AICTRL GenerateRandomPrompt failed", error);
            try { workspace.gCinter.UpdateStatusBar("Generate prompt failed: " + String(error.message || error)); } catch (_) { }
        });

        return false;
    },

    // Ask the selected LLM to generate a short title from the current prompt and sync it into Forge controls.
    GenerateTitle: function (workspace, element) {
        if (!workspace) return false;

        var self = this;
        workspace.gCinter.UpdateStatusBar("I'm thinking of a name...", { origin: "generate.GenerateTitle", state: "thinking" });

        var promptField = workspace.getRenderedControlElement("prompt") || document.getElementById("prompt-textarea-input");
        var prompt = promptField ? promptField.value : "";
        var gDoc = document;

        if (!String(prompt).trim()) {
            workspace.gCinter.UpdateStatusBar("Enter or generate an image prompt before generating a title.");
            return false;
        }
        console.log("AICTRL GenerateTitle from " + prompt);

        this.BuildNormalizedTextActionURLAsync(workspace, "/title", prompt).then(function (url) {
            return self.FetchTextAction(url);
        }).then(function (response_in) {
            var response = String(response_in || "").trim();
            if ((response.startsWith('"') && response.endsWith('"')) || (response.startsWith("'") && response.endsWith("'"))) {
                response = response.slice(1, -1).trim();
            }

            if (!response || response.length > 70 || response.split(/\s+/).length > 5 || /[\r\n•]|\b(?:i understand|please|here is)\b/i.test(response)) {
                throw new Error("The model did not return a short artwork title.");
            }
            console.log("AICTRL Generated title: " + response);
            if (!workspace.setRenderedControlValue("title", response)) {
                var legacyTitle = gDoc.getElementById("title-descriptor");
                if (legacyTitle) legacyTitle.value = response;
            }

            workspace.gCinter.UpdateStatusBar(response);
            workspace.controlCardDirty = true;
            self.SyncGenerateFields(workspace, gDoc);
            workspace.UpdateGenViewers(function () {
                workspace.controlCardDirty = false;
                workspace.PopulateUI();
            });
        }).catch(function (error) {
            console.error("AICTRL GenerateTitle failed", error);
            try { workspace.gCinter.UpdateStatusBar("Generate title failed: " + String(error.message || error)); } catch (_) { }
        });

        return false;
    },

    // Resolve the primary image URL from direct strings or richer artwork asset objects.
    GetPrimaryArtworkURL: function (artworkURL) {
        if (!artworkURL) return "";
        if (typeof artworkURL === "string") return String(artworkURL || "").trim();
        if (typeof artworkURL !== "object") return "";

        var direct = String(artworkURL.image_url || artworkURL.imageURL || artworkURL.progressURL || artworkURL.progress_url || "").trim();
        if (direct) return direct;

        var assets = Array.isArray(artworkURL.assets) ? artworkURL.assets : [];
        for (var i = 0; i < assets.length; i++) {
            var asset = assets[i] || {};
            var url = String(asset.url || asset.src || (asset.variants && (asset.variants.full || asset.variants.preview || asset.variants.thumb)) || "").trim();
            if (url) return url;
        }

        return "";
    },

    // Convert the selected artwork URL into the asset list expected by the compositor.
    GetRenderAssetList: function (artworkURL, metadata, card) {
        var renderMetadata = metadata || (card && card.metadata) || null;
        if (renderMetadata) this.PrepareCompositorDisplayText(renderMetadata, this._forgeWorkspace || null, document);
        var url = this.GetPrimaryArtworkURL(artworkURL);
        if (!url) return [];
        return [
            {
                key: "Artwork (artwork)",
                id: "Artwork (artwork)",
                name: "Artwork (artwork)",
                path: "Artwork (artwork)",
                type: "image",
                kind: "image",
                mime: "image/jpeg",
                role: "artwork",
                url: url,
                src: url,
                variants: {
                    full: url,
                    preview: url,
                    thumb: url
                }
            }
        ];
    },

    // Plugin lifecycle hook used by the CinterForge plugin host.
    Initialize: function (callback) {
        if (callback) {
            callback()
        }
    },
    // Load template/artwork assets into the compositor for AI Control card rendering.
    Load: function (scene, templateURL, artworkURL, callback_i) {
        var callback = callback_i
        this.scene = scene
        this.templateURL = templateURL
        this.artworkURL = artworkURL
        var resolvedArtworkURL = this.GetPrimaryArtworkURL(artworkURL) || artworkURL
        if (scene != undefined && scene.materials != undefined && scene.materials.length > 0) {
            this.compositor.DownloadTemplate(this.gCinter, templateURL, resolvedArtworkURL, (artwork_image) => {
                if (callback) callback(artwork_image || null)
            })
        } else if (callback) {
            callback(null)
        }
    },
    // Render either the full card face or artwork-only view through the compositor.
    Render: function (viewerMode, artwork_image, renderBindings, callback) {
        if (typeof renderBindings === "function" && callback === undefined) {
            callback = renderBindings;
            renderBindings = null;
        }

        var self = this;

        function clean(value) {
            return String(value === undefined || value === null ? "" : value).trim();
        }

        function buildCardRenderBindings() {
            var card = null;
            try { card = self.gCinter && self.gCinter.gCurrentControlCard ? self.gCinter.gCurrentControlCard : null; } catch (_) { card = null; }
            var metadata = Object.assign({},
                card && card.metadata && typeof card.metadata === "object" ? card.metadata : {},
                renderBindings && renderBindings.metadata && typeof renderBindings.metadata === "object" ? renderBindings.metadata : {}
            );

            self.PrepareCompositorDisplayText(metadata, self._forgeWorkspace || null, document);

            var modelText = clean(metadata.model_name || metadata.sd_model_name || metadata.model_id);
            var styleText = clean(metadata.style_name || metadata.style_lora_name || metadata.style_preset || "Base") || "Base";

            try { console.info("[AICTRL] render display metadata", { model: modelText, style: styleText, model_id: metadata.model_id || metadata.sd_model_id || "", style_lora_id: metadata.style_lora_id || "none" }); } catch (_) { }

            return Object.assign({}, renderBindings || {}, {
                metadata: metadata,
                useBrowserTextRenderer: true,
                // AICTRL supplies the text renderer with real type layers for the
                // template-authored Model cf-row.  The compositor inserts these
                // generic runtime text layers before CinterTextRenderer runs; the
                // renderer itself does not scrape popover DOM or know model/LoRA rules.
                runtimeTextRows: [{
                    groupNamePrefix: "Model",
                    hint: "cf-row",
                    fontSize: 30,
                    lineHeight: 32,
                    cells: [
                        { name: "Model Preset", text: modelText, textKey: "model_name", fallbackKeys: ["sd_model_name", "model_id", "sd_model_id"], align: "left" },
                        { name: "Style Preset", text: styleText, textKey: "style_name", fallbackKeys: ["style_lora_name", "style_preset", "style_lora_id"], align: "right" }
                    ]
                }],
                // AI generated images are usually subject-first.  Preserve aspect ratio,
                // but anchor cover-crops to the top so excess height is lost from the
                // bottom of the artwork slot instead of cutting off heads/faces.
                artworkVerticalAlign: "top"
            });
        }

        if (viewerMode == "card") {
            if (self.scene && self.scene.meshes && self.scene.meshes.length > 0) {
                const mesh = self.scene.meshes[0];
                mesh.scaling.x = -1;
                mesh.scaling.y = 1;
                mesh.scaling.z = 1;
            }

            self.compositor.DrawCardToTexture(self.scene, 0, self.templateURL, artwork_image, buildCardRenderBindings());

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
            (jpeg_data) => { if (callback) callback(jpeg_data); },
            () => { if (callback) callback(null); }
        );
    }
}


Cinter.RegisterCinterForgePlugin("AICTRL-Full", new AICTRLPlugin(Cinter));
Cinter.RegisterCinterForgePlugin("AICTRL-Full-Gold", new AICTRLPlugin(Cinter));
Cinter.RegisterCinterForgePlugin("AICTRL-Full-Orange", new AICTRLPlugin(Cinter));
Cinter.RegisterCinterForgePlugin("AICTRL-Full-Peach", new AICTRLPlugin(Cinter));
Cinter.RegisterCinterForgePlugin("AICTRL-Full-Purple", new AICTRLPlugin(Cinter));
Cinter.RegisterCinterForgePlugin("AICTRL-Full-Red", new AICTRLPlugin(Cinter));
Cinter.RegisterCinterForgePlugin("AICTRL-Full-Silver", new AICTRLPlugin(Cinter));
Cinter.RegisterCinterForgePlugin("AICTRL-Full-Yellow", new AICTRLPlugin(Cinter));

/* Register AI Control session contract with Cinter. */
; (function (global) {
    function register() {
        var cinter = global.Cinter;
        if (!cinter || typeof cinter.RegisterForgeSessionType !== "function") return false;
        cinter.RegisterForgeSessionType({
            id: "aictrl-full",
            defaultTemplate: "AICTRL-Full-Silver",
            templatePrefixes: ["AICTRL-Full", "AICTRL"],
            textTokens: ["aictrl", "ai control", "control"],
            prepareCard: function (card) {
                card.metadata = card.metadata || {};
                card.cf_card_type = card.cf_card_type || "control-card";
                card.metadata.cf_card_type = card.metadata.cf_card_type || "control-card";
                return card;
            }
        });
        return true;
    }
    if (!register()) setTimeout(register, 0);
})(typeof window !== "undefined" ? window : this);
