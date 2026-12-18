
(function () {
    var global = (function () { return this; }).call();
    global.UCRegPlugin = global.UCRegPlugin || function () { };
})();

UCRegPlugin = function (cinter) {
    this.gCinter = cinter;
    this.compositor = new CinterCompositor(cinter);
    this.compositor.initialize("UCRegPlugin");
};

UCRegPlugin.prototype = {
    constructor: UCRegPlugin,
    Initialize: function (callback) { if (callback) callback(); },
    Load: function (scene, templateURL, artworkURL, callback_i) {
        var callback = callback_i;
        this.scene = scene;
        this.templateURL = templateURL;
        this.compositor.DownloadTemplate(this.gCinter, templateURL, artworkURL, function (artwork_image) {
            if (callback) callback(artwork_image);
        });
    },

    GetCardPropertyAliases: function () {
        // Registry plugins own registry/card-game vocabulary.  Keep Scryfall,
        // Pokemon, Yu-Gi-Oh, and future source terms out of Cinter's generic
        // rendering path.
        return {
            details: ["details", "description", "oracle_text", "type_line", "card_type", "recognition_card_type", "prompt_text", "prompt"],
            type: ["type", "type_line", "card_type", "recognition_card_type", "card_category", "card_section"],
            name: ["name", "card_name", "card_names", "card_title", "title", "recognition_name"],
            title: ["title", "card_title", "name", "card_name", "recognition_name"],
            card_title: ["card_title", "title", "name", "card_name", "recognition_name"],
            leftvalue: ["leftValue", "left_value", "publisher", "publishers", "publisher_code", "identifire_publisher_code"],
            centervalue: ["centerValue", "center_value", "set", "set_code", "set_name", "set_names", "year", "years"],
            rightvalue: ["rightValue", "right_value", "number", "card_number", "set_number", "set_numbers", "collector_number"],
            leftlabel: ["leftLabel", "left_label"],
            centerlabel: ["centerLabel", "center_label"],
            rightlabel: ["rightLabel", "right_label"],
            rightlabele: ["rightLabel", "right_label"],
            publishercode: ["publisherCode", "publisher_code", "publisher", "publishers", "identifire_publisher_code"],
            setcodetext: ["setCodeText", "set_code", "set", "set_name", "set_names"],
            uci: ["uci", "UCI", "registry_uci", "source_uci"],
            registry_uci: ["registry_uci", "uci", "UCI"],
            source_uci: ["source_uci", "identifire_source_uci"]
        };
    },

    ResolveCardProperty: function (name, metadata, context) {
        var cinter = (context && context.cinter) || this.gCinter || window.Cinter || null;
        if (cinter && typeof cinter.ResolveMetadataAliasProperty === "function") {
            return cinter.ResolveMetadataAliasProperty(metadata || {}, name, this.GetCardPropertyAliases(context || {}));
        }
        return "";
    },
    GetIdentifireCardCameraTarget: function (viewer, scene) {
        try {
            viewer = viewer || this.__cinter3DViewer || this.currentViewer || this.viewer || null;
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
                    if (/craftmaster|character|map|player|skin|ground|minecraft|carousel/i.test(name)) continue;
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


    GetSlabTemplateScale: function () {
        // SOURCE/UCREG/WORKSHOP slab templates are authored as a tall, narrow
        // texture around 600 x 1050.  Card.gltf is the normal 2.5 x 3.5 card
        // aspect.  The plugin owns this contract and scales the card scene in
        // on the visible width axis.  The scale is applied only once to the
        // topmost card roots so parent/child meshes cannot double-shrink.
        var templateAspect = 1220 / 2070;
        var baseAspect = 2.5 / 3.5;
        return templateAspect / baseAspect;
    },

    GetSlabTemplateScaleTargets: function (viewer, scene) {
        var meshes = [];
        try {
            if (viewer && typeof viewer.GetPrimaryCardPreviewMeshes === "function") {
                meshes = viewer.GetPrimaryCardPreviewMeshes() || [];
            }
        } catch (_) { meshes = []; }

        if (!meshes.length && scene && scene.meshes) {
            for (var i = 0; i < scene.meshes.length; i++) {
                var mesh = scene.meshes[i];
                if (!mesh || (mesh.isDisposed && mesh.isDisposed())) continue;
                var name = String(mesh.name || "");
                if (/craftmaster|character|map|player|skin|ground|minecraft|carousel/i.test(name)) continue;
                try { if (typeof mesh.getTotalVertices === "function" && mesh.getTotalVertices() > 0) meshes.push(mesh); } catch (_) { }
            }
        }

        var meshSet = [];
        for (var ms = 0; ms < meshes.length; ms++) if (meshes[ms]) meshSet.push(meshes[ms]);

        function isSceneRootLike(node) {
            var name = String((node && node.name) || "").toLowerCase();
            return !node || name === "__root__" || name === "root" || name === "scene";
        }
        function isKnownCardNode(node) {
            if (!node) return false;
            var name = String(node.name || "").toLowerCase();
            return /card|preview|template|front|face|plane|slab/.test(name);
        }
        function hasMeshDescendant(node) {
            if (!node || !node.getChildren) return false;
            var children = [];
            try { children = node.getChildren(null, false) || []; } catch (_) { children = []; }
            for (var ci = 0; ci < children.length; ci++) {
                var child = children[ci];
                if (!child) continue;
                try { if (typeof child.getTotalVertices === "function" && child.getTotalVertices() > 0) return true; } catch (_) { }
                if (hasMeshDescendant(child)) return true;
            }
            return false;
        }
        function chooseRoot(mesh) {
            var node = mesh;
            var best = mesh;
            var guard = 0;
            while (node && node.parent && guard++ < 16) {
                var parent = node.parent;
                if (isSceneRootLike(parent)) break;
                if (parent.scaling && (isKnownCardNode(parent) || hasMeshDescendant(parent))) {
                    best = parent;
                    node = parent;
                    continue;
                }
                break;
            }
            return best;
        }
        function isAncestor(a, b) {
            var n = b;
            var guard = 0;
            while (n && n.parent && guard++ < 32) {
                n = n.parent;
                if (n === a) return true;
            }
            return false;
        }

        var candidates = [];
        var seen = {};
        for (var m = 0; m < meshes.length; m++) {
            var root = chooseRoot(meshes[m]);
            if (!root || !root.scaling) continue;
            var key = String(root.uniqueId || root.id || root.name || m);
            if (seen[key]) continue;
            seen[key] = true;
            candidates.push(root);
        }

        var targets = [];
        for (var c = 0; c < candidates.length; c++) {
            var candidate = candidates[c];
            var hasAncestor = false;
            for (var a = 0; a < candidates.length; a++) {
                if (a === c) continue;
                if (isAncestor(candidates[a], candidate)) { hasAncestor = true; break; }
            }
            if (!hasAncestor) targets.push(candidate);
        }
        return targets;
    },

    ApplySlabTemplateSceneScale: function (renderBindings) {
        try {
            var viewer = this.__cinter3DViewer || this.currentViewer || this.viewer || null;
            var scene = this.scene || (viewer && viewer.scene) || null;
            if (!scene || !window.BABYLON) return null;
            var xScale = this.GetSlabTemplateScale();

            var targets = this.GetSlabTemplateScaleTargets ? this.GetSlabTemplateScaleTargets(viewer, scene) : [];
            var targetNames = [];
            for (var m = 0; m < targets.length; m++) {
                var node = targets[m];
                if (!node || !node.scaling) continue;
                if (!node.__cinterforgeOriginalSlabScaling) {
                    node.__cinterforgeOriginalSlabScaling = {
                        x: Number(node.scaling.x || 1),
                        y: Number(node.scaling.y || 1),
                        z: Number(node.scaling.z || 1)
                    };
                }
                var original = node.__cinterforgeOriginalSlabScaling;
                node.scaling.x = original.x * xScale;
                node.scaling.y = original.y;
                node.scaling.z = original.z;
                targetNames.push(String(node.name || node.id || node.uniqueId || "card-root"));
            }
            scene.__cinterforgeTemplateAspectInfo = {
                pluginOwned: true,
                templateWidth: 1220,
                templateHeight: 2070,
                templateAspect: 1220 / 2070,
                baseAspect: 1,
                xScale: 2.5 / 3.5,
                fitScale: 1,
                scaledAxis: "x-in-root-once",
                targetCount: targets.length,
                targetNames: targetNames
            };
            try { console.log("[" + (this.compositor && this.compositor.name ? this.compositor.name : "SlabTemplate") + "] slab scene scale applied", scene.__cinterforgeTemplateAspectInfo); } catch (_) { }
            return scene.__cinterforgeTemplateAspectInfo;
        } catch (e) {
            console.warn("[SlabTemplate] scene scale failed", e);
            return null;
        }
    },
    ApplyIdentifireCardView: function (renderBindings) {
        if (!renderBindings || renderBindings.identifire !== true) return;
        try {
            var viewer = this.__cinter3DViewer || this.currentViewer || this.viewer || null;
            var scene = this.scene || (viewer && viewer.scene) || null;
            var camera = (viewer && viewer.camera) || (scene && scene.activeCamera) || null;
            if (!camera || !window.BABYLON) return;

            /*
            Identifire compare view must not mutate the card scene.  The card
            stays exactly as loaded by the template/plugin; we only move the
            viewer camera to the opposite side, matching the CraftMaster card
            facing pattern.  This avoids inherited X/Z tilt, split layer meshes,
            and mirrored texture hacks.
            */
            if (viewer && typeof viewer.ResetCameraToDefault === "function") {
                try { viewer.ResetCameraToDefault("UCRegPlugin identifire camera " + String((renderBindings && renderBindings.viewerSide) || "compare")); } catch (_) { }
            }

            var baseAlpha = camera.alpha;
            try {
                if (viewer && viewer._defaultCameraState && viewer._defaultCameraState.alpha !== undefined) {
                    baseAlpha = viewer._defaultCameraState.alpha;
                }
            } catch (_) { }

            var cardTarget = this.GetIdentifireCardCameraTarget ? this.GetIdentifireCardCameraTarget(viewer, scene) : null;
            if (cardTarget) {
                camera.target = cardTarget.clone ? cardTarget.clone() : new BABYLON.Vector3(cardTarget.x || 0, cardTarget.y || 0, cardTarget.z || 0);
            } else if (viewer && viewer._defaultCameraState && viewer._defaultCameraState.target) {
                try {
                    var target = viewer._defaultCameraState.target;
                    camera.target = target.clone ? target.clone() : new BABYLON.Vector3(target.x || 0, target.y || 0, target.z || 0);
                } catch (_) { }
            } else {
                try { camera.setTarget(BABYLON.Vector3.Zero()); } catch (_) { }
            }

            if (camera.alpha !== undefined) camera.alpha = Number(baseAlpha || 0) + Math.PI;

            // SOURCE/UCREG templates include a slab/header above the card. The
            // compositor scales the coherent card surface taller to keep the
            // texture from being squashed; now back the camera off by the same
            // factor so the enlarged surface remains fully in view.
            try {
                var aspectInfo = scene && scene.__cinterforgeTemplateAspectInfo ? scene.__cinterforgeTemplateAspectInfo : null;
                var fitScale = aspectInfo && isFinite(Number(aspectInfo.fitScale)) ? Number(aspectInfo.fitScale) : 1;
                if (fitScale > 1.001 && camera.radius !== undefined) {
                    var baseRadius = Number(camera.radius || 0);
                    try {
                        if (viewer && viewer._defaultCameraState && viewer._defaultCameraState.radius !== undefined) {
                            baseRadius = Number(viewer._defaultCameraState.radius || baseRadius);
                        }
                    } catch (_) { }
                    if (isFinite(baseRadius) && baseRadius > 0) {
                        camera.radius = Math.max(Number(camera.radius || baseRadius), baseRadius * fitScale * 1.12);
                    }
                    try { console.log('[' + (this.compositor && this.compositor.name ? this.compositor.name : 'Identifire') + '] camera backed off for template slab', { fitScale: fitScale, radius: camera.radius, templateAspect: aspectInfo && aspectInfo.templateAspect }); } catch (_) { }
                }
            } catch (_) { }

            try { if (viewer) viewer._cameraExternallyConfigured = true; } catch (_) { }
            try { if (scene && typeof scene.render === "function") scene.render(); } catch (_) { }
        } catch (e) {
            console.warn('[UCRegPlugin] Identifire camera hook failed', e);
        }
    },

    ApplyIdentifireTextureView: function (renderBindings) {
        // No Identifire texture compensation here.  Identifire changes camera
        // position only; artwork UVs stay owned by the compositor/template.
        return;
    },
    Render: function (viewerMode, artwork_image, renderBindings, callback) {
        if (typeof renderBindings === 'function') { callback = renderBindings; renderBindings = null; }
        var self = this;
        if (viewerMode == "card") {
            // Match the coherent Card.gltf display surface to the template document aspect
            // before moving the Identifire camera, so the first/empty render is not clipped.
            if (self.ApplySlabTemplateSceneScale) self.ApplySlabTemplateSceneScale(renderBindings || null);
            self.ApplyIdentifireCardView(renderBindings);
            self.compositor.DrawCardToTexture(self.scene, 0, self.templateURL, artwork_image, renderBindings || null);
            self.ApplyIdentifireTextureView(renderBindings);
        } else if (viewerMode == "artwork") {
            self.compositor.DrawImageToTexture(self.scene, 0, artwork_image);
        }
        self.compositor.GetComposite("image/jpeg").then(function (jpeg_data) {
            if (callback) callback(jpeg_data);
        }, function (error) {
            console.error("GetComposite error:", error);
            if (callback) callback(null);
        });
    }
};

(function () {
    var pluginName = "UCREG-SCRY";
    var global = (function () { return this; }).call();
    var contract = {
        plugin_id: pluginName,
        id: pluginName,
        mode: "magic",
        card_game_name: "Magic: The Gathering",
        data_source_name: "Scryfall",
        display_name: "Magic: The Gathering / Scryfall",
        scan_action: "scan-magic-card",
        scan_menu_label: "Scan a Magic Card",
        vault_label: "Magic: The Gathering / Scryfall",
        publisher_code: "WIZCST",
        uci_type_code: "SCRY",
        api_docs_url: "https://scryfall.com/docs/api",
        template_name: "UCREG-MAGIC",
        source_template_name: "SOURCE-Timestamp",
        collection_scope: "identifire-scry",
        registry_archive: "WIZCST.zip",
        priority: 10
    };
    global.CinterForgeIdentifirePluginContracts = global.CinterForgeIdentifirePluginContracts || {};
    global.CinterForgeIdentifirePluginContracts[pluginName] = contract;
    if (window.Cinter && typeof Cinter.RegisterCinterForgePlugin === "function") {
        Cinter.RegisterCinterForgePlugin("UCREG-MAGIC", new UCRegPlugin(Cinter));
    }
    if (window.Cinter && typeof Cinter.RegisterIdentifirePlugin === "function") {
        Cinter.RegisterIdentifirePlugin(pluginName, contract);
    }
})();
