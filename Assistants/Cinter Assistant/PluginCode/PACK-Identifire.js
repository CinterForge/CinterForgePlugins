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

  function packCardCountDisplay(metadata) {
    metadata = metadata || {};
    var count = metadata.pack_content_count || metadata.content_count;
    var contents = Array.isArray(metadata.pack_contents) ? metadata.pack_contents : (Array.isArray(metadata.contents) ? metadata.contents : (Array.isArray(metadata.included_cards) ? metadata.included_cards : []));
    if ((count === undefined || count === null || count === "") && contents.length) count = contents.length;
    var n = parseInt(count, 10);
    if (!isFinite(n) || n < 0) n = 0;
    return "Contains " + n + " " + (n === 1 ? "Card" : "Cards");
  }

  function packContentOptions(metadata, context) {
    metadata = metadata || {};
    context = context || {};
    var pack = context.pack || {};
    var contents = [];
    if (Array.isArray(pack.contents)) contents = pack.contents.slice();
    else if (Array.isArray(pack.included_cards)) contents = pack.included_cards.slice();
    else if (Array.isArray(metadata.pack_contents)) contents = metadata.pack_contents.slice();
    else if (Array.isArray(metadata.contents)) contents = metadata.contents.slice();
    else if (Array.isArray(metadata.included_cards)) contents = metadata.included_cards.slice();

    var toURL = typeof context.automationFileURLForRepoPath === "function"
      ? context.automationFileURLForRepoPath
      : function (path) { return String(path || ""); };

    var options = [];
    for (var i = 0; i < contents.length; i++) {
      var content = contents[i] || {};
      var cardPath = safeString(content.card_ref || content.card_path || content.card || content.path);
      var label = safeString(content.title || content.name || (cardPath ? cardPath.split(/[\/]/).pop().replace(/\.(jpg|jpeg)$/i, "") : "Card " + (i + 1)));
      var image = cardPath ? toURL(cardPath) : "";
      options.push({
        value: cardPath || label,
        label: label,
        title: label,
        image: image,
        image_src: image,
        thumbnail: image,
        card_url: image,
        meta: [content.kind, content.role, content.platform].filter(Boolean).join(" · "),
        kind: content.kind || "pack_content",
        role: content.role || "pack_content",
        platform: content.platform || "all",
        layout: "entity"
      });
    }
    return options;
  }

  function configureCardCountControl(template, metadata, context) {
    template = template || {};
    template.cinterui = template.cinterui || {};
    template.cinterui.sources = template.cinterui.sources || {};
    template.cinterui.panel = template.cinterui.panel || {};
    template.cinterui.panel.sections = Array.isArray(template.cinterui.panel.sections) ? template.cinterui.panel.sections : [];

    var display = packCardCountDisplay(metadata);
    metadata["Card Count"] = display;
    metadata["Card Count (display)"] = display;
    metadata["Card Count (text)"] = display;
    metadata.card_count = display;
    metadata.card_count_display = display;

    var options = packContentOptions(metadata, context);
    template.cinterui.sources.pack_contents = options;

    if (!template.cinterui.panel.sections.length) {
      template.cinterui.panel.sections.push({ title: "Pack", open: true, controls: [] });
    }

    var target = null;
    for (var s = 0; s < template.cinterui.panel.sections.length; s++) {
      var controls = Array.isArray(template.cinterui.panel.sections[s].controls) ? template.cinterui.panel.sections[s].controls : [];
      template.cinterui.panel.sections[s].controls = controls;
      for (var c = 0; c < controls.length; c++) {
        var ctrl = controls[c] || {};
        var text = [ctrl.id, ctrl.name, ctrl.key, ctrl.label, ctrl.title, ctrl.bind].join(" ").toLowerCase();
        if (text.indexOf("card count") >= 0 || text.indexOf("card_count") >= 0) {
          target = ctrl;
          break;
        }
      }
      if (target) break;
    }

    if (!target) {
      target = { id: "Card Count (display)", label: "Card Count" };
      template.cinterui.panel.sections[0].controls.push(target);
    }

    target.id = target.id || "Card Count (display)";
    target.label = target.label || "Card Count";
    target.type = "image-combo";
    target.source = "pack_contents";
    target.variant = "combo";
    target.previewImage = true;
    target.commitValue = false;
    target.displayValue = display;
    target.placeholder = display;
    target.closeOnSelect = true;
    target.density = target.density || "compact";
    return template;
  }

  function PackTemplatePlugin(cinter) {
    this.gCinter = cinter;
    this.compositor = new CinterCompositor(cinter);
    try { this.compositor.initialize("PACK"); } catch (_) { }
  }

  PackTemplatePlugin.prototype = {
    constructor: PackTemplatePlugin,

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
        console.error("[PACK] template load failed", { templateURL: templateURL, artworkURL: artworkURL, error: e });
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
          console.error("[PACK] composite failed", err);
          if (callback) callback(null);
        });
      } catch (e) {
        console.error("[PACK] render failed", e);
        if (callback) callback(null);
      }
    },

    GetCardPropertyAliases: function () {
      return {
        "Title": ["title", "card_title", "name", "pack_title"],
        "Title (text)": ["title", "card_title", "name", "pack_title"],
        "Name": ["name", "title", "card_title", "pack_title"],
        "Name (text)": ["name", "title", "card_title", "pack_title"],
        "Type": ["type", "category", "pack_type", "group"],
        "Type(text)": ["type", "category", "pack_type", "group"],
        "Type (text)": ["type", "category", "pack_type", "group"],
        "Category": ["category", "type", "pack_type", "group"],
        "Category (display)": ["category", "type", "pack_type", "group"],
        "Description": ["description", "enriched_description", "summary"],
        "Description (textarea)": ["description", "enriched_description", "summary"],
        "Description (text)": ["description", "enriched_description", "summary"],
        "Publish Date": ["Publish Date (date)", "Publish Date (display)", "Publish Date(display)", "Date", "Date (date)", "Date (display)", "Current Day", "Current Day (date)", "publish_date", "publishDate", "publish_date_display", "publish_date_layer", "publish_date_date", "display_date", "card_date", "current_day", "date"],
        "Publish Date (date)": ["Publish Date", "Publish Date (display)", "Publish Date(display)", "Date", "Date (date)", "Date (display)", "Current Day", "Current Day (date)", "publish_date", "publishDate", "publish_date_display", "publish_date_layer", "publish_date_date", "display_date", "card_date", "current_day", "date"],
        "Publish Date(display)": ["Publish Date", "Publish Date (date)", "Publish Date (display)", "Date", "Date (date)", "Date (display)", "Current Day", "Current Day (date)", "publish_date", "publishDate", "publish_date_display", "publish_date_layer", "publish_date_date", "display_date", "card_date", "current_day", "date"],
        "Publish Date (display)": ["Publish Date", "Publish Date (date)", "Publish Date(display)", "Date", "Date (date)", "Date (display)", "Current Day", "Current Day (date)", "publish_date", "publishDate", "publish_date_display", "publish_date_layer", "publish_date_date", "display_date", "card_date", "current_day", "date"],
        "Date": ["Date", "Date (date)", "Date (display)", "Publish Date", "Publish Date (date)", "Publish Date (display)", "publish_date", "publishDate", "publish_date_layer", "current_day", "date"],
        "Date (date)": ["Date", "Date (display)", "Publish Date", "Publish Date (date)", "Publish Date (display)", "publish_date", "publishDate", "publish_date_layer", "current_day", "date"],
        "Date (display)": ["Date", "Date (date)", "Publish Date", "Publish Date (date)", "Publish Date (display)", "publish_date", "publishDate", "publish_date_layer", "current_day", "date"],
        "Current Day": ["Current Day", "Current Day (date)", "current_day", "date", "publish_date", "Publish Date", "Publish Date (date)", "Publish Date (display)"],
        "Current Day (date)": ["Current Day", "current_day", "date", "publish_date", "Publish Date", "Publish Date (date)", "Publish Date (display)"],
        "Version": ["version"],
        "Version (display)": ["version"],
        "Download Size": ["Download Size (text)", "Download Size (display)", "Size", "Size (text)", "Size (display)", "download_size", "download_size_text", "download_size_display", "size"],
        "Download Size (text)": ["Download Size", "Download Size (display)", "Size", "Size (text)", "Size (display)", "download_size", "download_size_text", "download_size_display", "size"],
        "Download Size (display)": ["Download Size", "Download Size (text)", "Size", "Size (text)", "Size (display)", "download_size", "download_size_text", "download_size_display", "size"],
        "Size": ["Download Size", "Download Size (text)", "Download Size (display)", "Size (text)", "Size (display)", "download_size", "download_size_text", "download_size_display", "size"],
        "Size (text)": ["Download Size", "Download Size (text)", "Download Size (display)", "Size", "Size (display)", "download_size", "download_size_text", "download_size_display", "size"],

        "Number": ["Number (display)", "Number (text)", "number_display", "number_layer", "display_number", "card_number", "cardNumber", "current_number", "number"],
        "Number (display)": ["Number", "Number (text)", "number_display", "number_layer", "display_number", "card_number", "cardNumber", "current_number", "number"],
        "Number (text)": ["Number", "Number (display)", "number_display", "number_layer", "display_number", "card_number", "cardNumber", "current_number", "number"],
        "Machine Name": ["machine_name", "machineName"],
        "Machine Name (text)": ["machine_name", "machineName"],
        "Steam Name": ["steam_name", "steamName", "steam_display_name"],
        "Steam Name (display)": ["steam_name", "steamName", "steam_display_name"],
        "Card Count": ["Card Count (display)", "Card Count (text)", "card_count", "card_count_display", "content_count", "pack_content_count"],
        "Card Count (display)": ["Card Count", "Card Count (text)", "card_count", "card_count_display", "content_count", "pack_content_count"],
        "Card Count (text)": ["Card Count", "Card Count (display)", "card_count", "card_count_display", "content_count", "pack_content_count"],
        "Powered By": ["powered_by"],
        "Powered By (display)": ["powered_by"]
      };
    },

    ResolveCardProperty: function (propName, metadata) {
      metadata = metadata || {};
      var raw = safeString(propName);
      var clean = stripTemplateUiHint(raw);
      if (clean.toLowerCase() === "card count" || normalizedMetadataKey(clean) === "card_count") {
        return packCardCountDisplay(metadata);
      }
      var aliases = this.GetCardPropertyAliases();
      var keys = [];
      if (raw) keys.push(raw);
      if (clean && clean !== raw) keys.push(clean);
      var aliasList = aliases[raw] || aliases[clean] || aliases[clean.toLowerCase()] || [];
      keys = keys.concat(aliasList);
      return metadataValue(metadata, keys);
    },

    ConfigureCollectionPanel: function (template, card, context) {
      var metadata = card && card.metadata ? card.metadata : {};
      return configureCardCountControl(template, metadata, context || {});
    }
  };

  // Registration is independent of Forge. These card renderers are available
  // wherever the host uses the shared template-plugin registry.
  var registrationAttempts = 0;
  function registerPackTemplates() {
    var cinter = window.Cinter || window.gCinter || null;
    if (!cinter || typeof cinter.RegisterCinterForgePlugin !== "function" || typeof CinterCompositor !== "function") {
      if (++registrationAttempts < 100) {
        window.setTimeout(registerPackTemplates, 100);
      } else {
        console.error("[Cinter Assistant] PACK plugin registration failed: host services unavailable");
      }
      return;
    }
    var plugin = new PackTemplatePlugin(cinter);
    cinter.RegisterCinterForgePlugin("PACK-Identifire-Cinter", plugin);
    console.info("[Cinter Assistant] PACK plugin registered");
  }

  registerPackTemplates();
}());
