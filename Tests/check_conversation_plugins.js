'use strict';
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const path = require('path');
const root = process.argv[2];
const registrations = new Map();
const context = {
    console,
    setTimeout,
    CinterCompositor: class {
        initialize() { }
    }
};
context.Cinter = {
    RegisterCinterForgePlugin(name, plugin) {
        if (registrations.has(name)) throw new Error('Duplicate plugin: ' + name);
        registrations.set(name, plugin);
    },
    RegisterForgeSessionType() { }
};
context.window = context;
vm.createContext(context);
for (const file of [
    'Cinter Assistant/PluginCode/CONV-CINTER.js',
    'Minecraft Assistant/PluginCode/CONV-CRFT.js'
]) {
    vm.runInContext(fs.readFileSync(path.join(root, file), 'utf8'), context, { filename: file });
}
for (const name of ['CONV-CINTER', 'CONV-CRFT']) {
    const plugin = registrations.get(name);
    assert(plugin, `Missing ${name}`);
    assert.strictEqual(typeof plugin.Initialize, 'function');
    assert.strictEqual(typeof plugin.GetHostConfig, 'function');
    assert.strictEqual(typeof plugin.PrepareSaveMetadata, 'function');
    let initialized = false;
    plugin.Initialize(() => { initialized = true; });
    assert(initialized, `Initialization callback missing: ${name}`);
    const config = plugin.GetHostConfig(name);
    assert(config && config.identityContract && config.forgeUI, `Invalid host config: ${name}`);
    const saveData = { metadata: {} };
    plugin.PrepareSaveMetadata(null, saveData, null, name);
    assert.strictEqual(saveData.metadata.template_name, name);
    console.log(`${name}: registered, initialization callback, host config, metadata identity OK`);
}
assert.notStrictEqual(registrations.get('CONV-CINTER').constructor, registrations.get('CONV-CRFT').constructor);
console.log('Assistant constructor isolation OK');
