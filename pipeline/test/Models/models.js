// Models are registered by Hugging Face repository ID, not a fixed CSV catalog.
async function api(path, body) {
    const response = await fetch('/creative-suite/api/' + path, {
        method: body ? 'POST' : 'GET',
        headers: body ? {'Content-Type': 'application/json'} : {},
        body: body ? JSON.stringify(body) : undefined
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
    return result;
}
function status(kind, message) {
    document.querySelector(`[data-hf-status="${kind}"]`).textContent = message;
}
for (const button of document.querySelectorAll('[data-hf-inspect], [data-hf-download]')) {
    button.addEventListener('click', async () => {
        const kind = button.dataset.hfInspect || button.dataset.hfDownload;
        const repo_id = document.querySelector(`[data-hf-input="${kind}"]`).value.trim();
        button.disabled = true;
        try {
            const inspect = Boolean(button.dataset.hfInspect);
            const requestKind = kind.endsWith("-base") ? kind.slice(0, -5) : kind;
            const result = await api(inspect ? 'hf-inspect' : 'hf-download', {kind: requestKind, repo_id});
            status(kind, inspect ? `Revision: ${result.sha || 'unknown'}; pipeline: ${result.pipeline_tag || 'unspecified'}; base: ${result.base_model || 'unspecified'}; ${result.files.length} selected files; ${(result.bytes / 1e9).toFixed(2)} GB; format: ${result.format}. Inference compatibility not verified.` : 'Download started.');
        } catch (error) {
            status(kind, error.message);
        } finally {
            button.disabled = false;
        }
        refresh();
    });
}
function createInstalledCard(entry) {
    const card = document.createElement('article');
    card.className = 'app-card';
    const title = document.createElement('h2');
    title.textContent = entry.repo_id;
    const category = document.createElement('p');
    category.className = 'category';
    category.textContent = 'Repository';
    const state = document.createElement('p');
    state.className = 'description';
    state.textContent = entry.status;
    const remove = document.createElement('button');
    remove.className = 'app-secondary';
    remove.textContent = 'Remove';
    remove.addEventListener('click', async () => {
        if (!confirm(`Remove ${entry.repo_id}?`)) return;
        try { await api('hf-remove', {kind: 'image', repo_id: entry.repo_id}); await refresh(); }
        catch (error) { alert(error.message); }
    });
    card.append(title, category, state, remove);
    return card;
}
async function refresh() {
    try {
        const result = await api('hf-models');
        const sections = [...document.querySelectorAll('[data-hf-list]')];
        sections.forEach((section, index) => {
            section.replaceChildren(...(index === 0 ? result.installed : []).map(createInstalledCard));
        });
        for (const [key, value] of Object.entries(result.jobs)) {
            const [kind] = key.split(':');
            if (value === 'downloading' || value.startsWith('ERROR')) status(kind, value);
        }
    } catch (error) {
        for (const node of document.querySelectorAll('[data-hf-status]')) node.textContent = error.message;
    }
}
refresh();
setInterval(refresh, 3000);

async function refreshCatalog() {
    const data = await api('catalog-models');
    const installedSection = document.querySelector('[data-catalog-installed]');
    installedSection.replaceChildren();
    for (const item of data.models) {
        const cell = document.querySelector(`[data-catalog-cell="${item.id}"]`);
        if (cell) cell.replaceChildren();
        const card = document.createElement('article');
        card.className = 'app-card';
        const label = document.createElement('p');
        label.textContent = `${item.name} — ${item.installed ? 'Installed' : item.available ? 'Package ready' : 'Package missing'}`;
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = item.installed ? 'Remove' : 'Install';
        button.disabled = !item.installed && !item.available;
        button.addEventListener('click', async () => {
            if (item.installed && !confirm(`Remove ${item.name}?`)) return;
            button.disabled = true;
            try {
                await api(item.installed ? 'catalog-remove' : 'catalog-install', {id: item.id});
                await refreshCatalog();
            } catch (error) {
                alert(error.message);
                button.disabled = false;
            }
        });
        if (cell) {
            cell.append(label, button);
        } else {
            card.append(label, button);
            installedSection.append(card);
        }
    }
}
refreshCatalog().catch(error => console.error('Catalog:', error));
