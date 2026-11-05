/*
PACK-Lagomorph.js
Pack-level contract for the single LagomorphPack product.
*/
(function () {
    var global = (function () { return this; }).call();
    var contract = {
        plugin_id: "PACK-Lagomorph",
        id: "PACK-Lagomorph",
        pack_id: "LagomorphPack",
        assistant_id: "lagomorph",
        display_name: "Lagomorph",
        capabilities: ["conversation","rag","identifire","registry","experience_cards","classic_mac_embed","interactive_fiction"],
        templates: ["CONV-LAGOMORPH","Lagomorph","Lagomorph-Food","Lagomorph-Item","Lagomorph-Land","Lagomorph-Vehicle","Lagomorph-Warrior","PACK-Lagomorph","PACK-Lagomorph-2"],
        publisher_code: "LAGOMR",
        data_code: "LAGO",
        priority: 20
    };
    global.CinterForgePackPluginContracts = global.CinterForgePackPluginContracts || {};
    global.CinterForgePackPluginContracts[contract.plugin_id] = contract;
    function LagomorphPackPlugin(hope) { this.gHope = hope; }
    LagomorphPackPlugin.prototype.GetPackContract = function () { return contract; };
    LagomorphPackPlugin.prototype.GetHostConfig = function () {
        return { identityContract: { kind:"partner-pack", pack_id:contract.pack_id, assistant_id:contract.assistant_id }, operations:{} };
    };
    if (global.Hope && typeof global.Hope.RegisterCinterForgePlugin === "function") {
        global.Hope.RegisterCinterForgePlugin(contract.plugin_id, new LagomorphPackPlugin(global.Hope));
    }
})();
