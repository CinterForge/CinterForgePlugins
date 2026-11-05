(function () {
  "use strict";

  function safeString(value) {
    return String(value == null ? "" : value).trim();
  }

  function stripTemplateUiHint(name) {
    return safeString(name).replace(/\s*\([^)]*\)\s*$/g, "").trim();
  }

  function normalizedMetadataKey(value) {
    return safeString(value).toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
  }

  function metadataValue(metadata, keys) {
    metadata = metadata || {};
    keys = Array.isArray(keys) ? keys : [keys];
    for (var i = 0; i < keys.length; i++) {
      var key = safeString(keys[i]);
      if (!key) continue;
      var clean = stripTemplateUiHint(key);
      var normalized = normalizedMetadataKey(key);
      var cleanNormalized = normalizedMetadataKey(clean);
      var probes = [key, clean, normalized, cleanNormalized];
      for (var p = 0; p < probes.length; p++) {
        var probe = probes[p];
        if (probe && metadata[probe] !== undefined && metadata[probe] !== null && safeString(metadata[probe]) !== "") return String(metadata[probe]);
      }
      var lower = key.toLowerCase();
      var cleanLower = clean.toLowerCase();
      for (var mk in metadata) {
        if (!Object.prototype.hasOwnProperty.call(metadata, mk)) continue;
        var value = metadata[mk];
        if (value === undefined || value === null || safeString(value) === "") continue;
        var mkLower = String(mk).toLowerCase();
        if (mkLower === lower || (cleanLower && mkLower === cleanLower)) return String(value);
        if (normalized && normalizedMetadataKey(mk) === normalized) return String(value);
        if (cleanNormalized && normalizedMetadataKey(mk) === cleanNormalized) return String(value);
      }
    }
    return "";
  }

  function InstallModTemplatePlugin(cinter) {
    this.gCinter = cinter;
    this.compositor = new CinterCompositor(cinter);
    try { this.compositor.initialize("INSTALL-Mod"); } catch (_) { }
  }

  InstallModTemplatePlugin.prototype = {
    constructor: InstallModTemplatePlugin,

    Initialize: function (callback) {
      if (callback) callback();
    },

    Load: function (scene, templateURL, artworkURL, callback) {
      this.scene = scene;
      this.templateURL = templateURL;
      this.artworkURL = artworkURL;
      try {
        this.compositor.DownloadTemplate(this.gCinter, templateURL, artworkURL, function (artworkImage) {
          if (callback) callback(artworkImage || null);
        });
      } catch (e) {
        console.error("[INSTALL-Mod] template load failed", { templateURL: templateURL, artworkURL: artworkURL, error: e });
        if (callback) callback(null);
      }
    },

    Render: function (viewerMode, artworkImage, renderBindings, callback) {
      if (typeof renderBindings === "function" && callback === undefined) {
        callback = renderBindings;
        renderBindings = null;
      }
      try {
        if (viewerMode === "artwork" && artworkImage) {
          this.compositor.DrawImageToTexture(this.scene, 0, artworkImage);
        } else {
          this.compositor.DrawCardToTexture(this.scene, 0, this.templateURL, artworkImage || null, renderBindings || null);
        }
        this.compositor.GetComposite("image/jpeg").then(function (jpegData) {
          if (callback) callback(jpegData || null);
        }, function (err) {
          console.error("[INSTALL-Mod] composite failed", err);
          if (callback) callback(null);
        });
      } catch (e) {
        console.error("[INSTALL-Mod] render failed", e);
        if (callback) callback(null);
      }
    },

    GetCardPropertyAliases: function () {
      return {
        "Name": ["name", "title", "card_title"],
        "Name (text)": ["name", "title", "card_title"],
        "Title": ["title", "card_title", "name"],
        "Title (text)": ["title", "card_title", "name"],
        "Category": ["category", "type"],
        "Category (display)": ["category", "type"],
        "Type": ["type", "category"],
        "Type(text)": ["type", "category"],
        "Enriched Description": ["enriched_description", "description"],
        "Enriched Description (textarea)": ["enriched_description", "description"],
        "Description": ["description", "enriched_description"],
        "Description (textarea)": ["description", "enriched_description"],
        "Publish Date": ["Publish Date (display)", "Publish Date (date)", "publish_date", "publishDate", "publish_date_display"],
        "Publish Date (date)": ["Publish Date (display)", "publish_date", "publishDate", "publish_date_display"],
        "Publish Date(display)": ["Publish Date (display)", "publish_date", "publishDate", "publish_date_display"],
        "Publish Date (display)": ["Publish Date (date)", "publish_date", "publishDate", "publish_date_display"],
        "Version": ["version"],
        "Version (display)": ["version"],
        "Download Size": ["Download Size (text)", "Download Size (display)", "Size", "Size (text)", "Size (display)", "download_size", "download_size_text", "download_size_display", "size"],
        "Download Size (text)": ["Download Size", "Download Size (display)", "Size", "Size (text)", "Size (display)", "download_size", "download_size_text", "download_size_display", "size"],
        "Download Size (display)": ["Download Size", "Download Size (text)", "Size", "Size (text)", "Size (display)", "download_size", "download_size_text", "download_size_display", "size"],
        "Size": ["Download Size", "Download Size (text)", "Download Size (display)", "Size (text)", "Size (display)", "download_size", "download_size_text", "download_size_display", "size"],
        "Size (text)": ["Download Size", "Download Size (text)", "Download Size (display)", "Size", "Size (display)", "download_size", "download_size_text", "download_size_display", "size"],

        "Number": ["Number (display)", "number_display", "display_number", "card_number", "number"],
        "Number (display)": ["number_display", "display_number", "card_number", "number", "Number"],
        "Number (text)": ["Number (display)", "number_display", "display_number", "card_number", "number"],
        "Machine Name": ["machine_name", "machineName"],
        "Steam Name": ["steam_name", "steamName", "steam_display_name"],
        "Powered By": ["powered_by"]
      };
    },

    ResolveCardProperty: function (propName, metadata) {
      metadata = metadata || {};
      var raw = safeString(propName);
      var clean = stripTemplateUiHint(raw);
      var aliases = this.GetCardPropertyAliases();
      var keys = [];
      if (raw) keys.push(raw);
      if (clean && clean !== raw) keys.push(clean);
      var aliasList = aliases[raw] || aliases[clean] || aliases[clean.toLowerCase()] || [];
      keys = keys.concat(aliasList);
      return metadataValue(metadata, keys);
    }
  };

  function registerInstallModTemplates() {
    var cinter = window.Cinter || window.gCinter || null;
    if (!cinter || typeof cinter.RegisterCinterForgePlugin !== "function" || typeof CinterCompositor !== "function") return false;
    var plugin = new InstallModTemplatePlugin(cinter);
    ["INSTALL-Mod", "INSTALL-Mod-SD", "INSTALL-Mod-Imaging", "INSTALL-Mod-LLM", "INSTALL-Mod-Tech"].forEach(function (name) {
      try { cinter.RegisterCinterForgePlugin(name, plugin); } catch (e) { console.warn("[INSTALL-Mod] registration failed", name, e); }
    });
    console.log("[INSTALL-Mod] registered MOD/DLC template family plugins");
    return true;
  }

  if (!registerInstallModTemplates()) {
    window.setTimeout(registerInstallModTemplates, 0);
  }
}());
