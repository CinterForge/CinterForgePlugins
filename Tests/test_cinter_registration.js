const fs = require('fs'), vm = require('vm'), path = require('path');
const root = '/mnt/data/current_files/Cinter Assistant/PluginCode';
const registrations = {};
const cinter = { RegisterCinterForgePlugin(name, plugin) { registrations[name] = plugin; }, RegisterIdentifirePlugin() { throw Error('Cinter registered as a game recognition provider'); } };
function CinterCompositor() { this.initialize = () => { }; }
const context = { window: { Cinter: cinter, CinterCompositor, setTimeout(fn) { fn(); } }, Cinter: cinter, CinterCompositor, console, setTimeout(fn) { fn(); } };
vm.createContext(context);
for (const name of ['PACK-Cinter.js', 'PACK-Identifire.js', 'SOURCE-Timestamp.js', 'UCREG-CINTER.js']) vm.runInContext(fs.readFileSync(path.join(root, name), 'utf8'), context, { filename: name });
for (const name of ['PACK-CINTER', 'PACK-Identifire-Cinter', 'SOURCE-Timestamp', 'UCREG-CINTER']) { if (!registrations[name]) throw Error('missing ' + name); if (typeof registrations[name].Initialize !== 'function') throw Error('no Initialize ' + name); let called = false; registrations[name].Initialize(() => called = true); if (!called) throw Error('Initialize callback missing ' + name); }
console.log('Cinter registry renderers registered and initialized:', Object.keys(registrations).join(', '));
