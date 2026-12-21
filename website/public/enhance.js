// Kononect Starlight enhancements (matched to phystools/Chrono):
// 1. Desktop collapsible sidebar toggle (persisted in localStorage, shortcut '[')
// 2. Click-to-zoom image lightbox (excluding banner logos)
// 3. Exact Expressive-Code line-preserving Mermaid v11 renderer with soft Starlight theming

const SIDEBAR_KEY = 'kononect-sidebar-collapsed';

function applySidebarState(collapsed) {
  document.documentElement.classList.toggle('pt-sidebar-collapsed', collapsed);
  const btn = document.querySelector('.pt-sidebar-toggle');
  if (btn) {
    btn.setAttribute('aria-expanded', String(!collapsed));
    btn.title = collapsed ? 'Expand sidebar ([)' : 'Collapse sidebar ([)';
  }
}

function initSidebarToggle() {
  if (!document.querySelector('nav.sidebar')) return;
  try {
    const saved = localStorage.getItem(SIDEBAR_KEY) === '1';
    applySidebarState(saved);
  } catch (_) {}

  const titleWrap = document.querySelector('.title-wrapper');
  if (!titleWrap || document.querySelector('.pt-sidebar-toggle')) return;

  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'pt-sidebar-toggle';
  btn.setAttribute('aria-label', 'Toggle navigation sidebar');
  btn.innerHTML =
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<rect x="3" y="4" width="18" height="16" rx="2.5"></rect>' +
    '<line x1="9" y1="4" x2="9" y2="20"></line>' +
    '</svg>';

  btn.addEventListener('click', () => {
    const next = !document.documentElement.classList.contains('pt-sidebar-collapsed');
    applySidebarState(next);
    try {
      localStorage.setItem(SIDEBAR_KEY, next ? '1' : '0');
    } catch (_) {}
  });

  titleWrap.prepend(btn);
  applySidebarState(document.documentElement.classList.contains('pt-sidebar-collapsed'));

  if (!window.__ptSidebarKeyBound) {
    window.__ptSidebarKeyBound = true;
    document.addEventListener('keydown', (ev) => {
      if (ev.key !== '[' || ev.metaKey || ev.ctrlKey || ev.altKey) return;
      const tag = (ev.target && ev.target.tagName) || '';
      if (tag === 'INPUT' || tag === 'TEXTAREA' || (ev.target && ev.target.isContentEditable)) return;
      const b = document.querySelector('.pt-sidebar-toggle');
      if (b) b.click();
    });
  }
}

function getMermaidThemeConfig(isDark) {
  return {
    startOnLoad: false,
    securityLevel: 'loose',
    theme: 'base',
    fontFamily: "'Roboto', system-ui, -apple-system, sans-serif",
    themeVariables: isDark
      ? {
          background: '#181a20',
          primaryColor: '#20232b',
          primaryTextColor: '#dce0e8',
          primaryBorderColor: '#8f9ceb',
          lineColor: '#8a92a3',
          secondaryColor: '#242834',
          tertiaryColor: '#1c1f26',
          clusterBkg: '#1c1f26',
          clusterBorder: '#343a4a',
          edgeLabelBackground: '#181a20',
        }
      : {
          background: '#ffffff',
          primaryColor: '#f6f7fa',
          primaryTextColor: '#2d3139',
          primaryBorderColor: '#6c7ae0',
          lineColor: '#8e96a4',
          secondaryColor: '#f0f2fc',
          tertiaryColor: '#fafbfe',
          clusterBkg: '#fafbfe',
          clusterBorder: '#dce0ea',
          edgeLabelBackground: '#ffffff',
        },
  };
}

let mermaidModPromise = null;
function loadMermaid() {
  if (!mermaidModPromise) {
    mermaidModPromise = import('https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs')
      .then((m) => m.default);
  }
  return mermaidModPromise;
}

async function renderMermaidDiagrams() {
  const pres = Array.from(document.querySelectorAll('pre[data-language="mermaid"]'));
  pres.forEach((pre) => {
    if (pre.dataset.mermaidConverted) return;
    pre.dataset.mermaidConverted = '1';
    const ecLines = Array.from(pre.querySelectorAll('.ec-line'));
    const raw =
      ecLines.length > 0
        ? ecLines.map((el) => el.textContent || '').join('\n')
        : pre.textContent || '';
    const src = raw.replace(/\u00a0/g, ' ').trim();
    const wrap = pre.closest('.expressive-code') || pre;
    const host = document.createElement('div');
    host.className = 'kononect-mermaid-wrap';
    host.dataset.mermaidSrc = src;
    wrap.replaceWith(host);
  });

  const hosts = Array.from(document.querySelectorAll('.kononect-mermaid-wrap'));
  if (hosts.length === 0) return;

  try {
    const mermaid = await loadMermaid();
    const isDark = document.documentElement.dataset.theme === 'dark';
    mermaid.initialize(getMermaidThemeConfig(isDark));
    for (let i = 0; i < hosts.length; i++) {
      const host = hosts[i];
      const src = host.dataset.mermaidSrc || '';
      if (!src) continue;
      const id = `kononect-mmd-${Date.now()}-${i}`;
      const { svg } = await mermaid.render(id, src);
      host.innerHTML = svg;
    }
  } catch (err) {
    console.warn('Mermaid render skipped:', err);
  }
}

function initLightbox() {
  let dlg = document.querySelector('dialog.kononect-lightbox');
  if (!dlg) {
    dlg = document.createElement('dialog');
    dlg.className = 'kononect-lightbox';
    const big = document.createElement('img');
    big.alt = '';
    dlg.appendChild(big);
    dlg.addEventListener('click', () => dlg.close());
    document.body.appendChild(dlg);
  }
  const bigImg = dlg.querySelector('img');
  document.querySelectorAll('.sl-markdown-content img:not(.kononect-banner-logo)').forEach((img) => {
    if (img.dataset.zoomBound) return;
    img.dataset.zoomBound = '1';
    img.title = img.title || 'Click to zoom full-screen';
    img.addEventListener('click', () => {
      bigImg.src = img.currentSrc || img.src;
      bigImg.alt = img.alt || '';
      dlg.showModal();
    });
  });
}

function initKononectEnhancements() {
  initSidebarToggle();
  initLightbox();
  renderMermaidDiagrams();

  if (!window.__ptThemeObserver) {
    window.__ptThemeObserver = new MutationObserver(() => {
      renderMermaidDiagrams();
    });
    window.__ptThemeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    });
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initKononectEnhancements);
} else {
  initKononectEnhancements();
}
document.addEventListener('astro:page-load', initKononectEnhancements);
