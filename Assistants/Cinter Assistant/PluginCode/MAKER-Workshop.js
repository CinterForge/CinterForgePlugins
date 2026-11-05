

(function () {
    // Declare global-to-page object to contain global-to-viewer elements.
    var global = (function () { return this; }).call();
    global.WorkshopQRCodePlugin = {};
})();

WorkshopQRCodePlugin = WorkshopQRCodePlugin || function () { }; // keep existing namespace if defined

WorkshopQRCodePlugin = function (cinter) {
    this.gCinter = cinter
    this.compositor = new CinterCompositor(cinter)
    this.compositor.initialize("WorkshopQRCodePlugin")
};
WorkshopQRCodePlugin.prototype = {

    constructor: WorkshopQRCodePlugin,

    Initialize: function (callback) {
        if (callback) {
            callback()
        }
    },
    Load: function (scene, templateURL, artworkURL, callback_i) {
        var callback = callback_i
        this.scene = scene
        this.templateURL = templateURL
        if (scene != undefined && scene.materials != undefined && scene.materials.length > 0) {
            this.compositor.DownloadTemplate(this.gCinter, templateURL, artworkURL, (artwork_image) => {
                callback(artwork_image)
            })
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
    Render: function (viewerMode, artwork_image, callback) {
        var self = this
        if (viewerMode == "card") {
            // Do not non-uniformly scale the card mesh here.  The card/viewer
            // owns camera framing; this plugin only supplies the QR layer image
            // and lets the compositor render into the template texture.
            var renderBindings = self.gCinter ? self.gCinter._activeTemplateRenderBindings : null;
            console.log("[Workshop QR] plugin Render card", { hasBindings: !!renderBindings, hasAssetMap: !!(renderBindings && renderBindings.assetMap), hasQRCode: !!(renderBindings && renderBindings.assetMap && renderBindings.assetMap.QRCode) });
            if (self.ApplySlabTemplateSceneScale) self.ApplySlabTemplateSceneScale(renderBindings || null);
            self.compositor.DrawCardToTexture(self.scene, 0, self.templateURL, artwork_image, renderBindings);
        } else if (viewerMode == "artwork") {
            self.compositor.DrawImageToTexture(self.scene, 0, artwork_image)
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
    }
}


Cinter.RegisterCinterForgePlugin("MAKER-Workshop", new WorkshopQRCodePlugin(Cinter));
// Backward compatibility for cards saved before the workshop template was renamed.
Cinter.RegisterCinterForgePlugin("WORKSHOP-QR Code", new WorkshopQRCodePlugin(Cinter));
