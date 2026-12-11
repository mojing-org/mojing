import './styles.css';
import { MOJING_EXAMPLES, type ExampleName } from './examples-data';
import {
  CODE_TABS,
  STORAGE_KEY,
  STRINGS,
  buildCrossSiteUrl,
  buildDocsUrl,
  highlightCode,
  resolveInitialLocale,
  type CodeTabId,
  type SiteI18nKey,
  type SiteLocale,
} from './site-state';

let currentLocale: SiteLocale = resolveInitialLocale(
  window.location.search,
  (() => {
    try {
      return window.localStorage.getItem(STORAGE_KEY);
    } catch {
      return null;
    }
  })(),
);
let activeTab: CodeTabId = 'cargo';
let activeExampleId: ExampleName | null = null;

function isExampleName(id: string): id is ExampleName {
  return Object.prototype.hasOwnProperty.call(MOJING_EXAMPLES, id);
}

function copyToClipboard(text: string): Promise<void> {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    return navigator.clipboard.writeText(text);
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  document.execCommand('copy');
  document.body.removeChild(ta);
  return Promise.resolve();
}

function downloadRustExample(id: string): void {
  if (!isExampleName(id)) return;
  const code = MOJING_EXAMPLES[id];
  const blob = new Blob([code], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${id}.rs`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderCodeTab(): void {
  const pre = document.getElementById('code-content');
  if (!pre) return;
  const raw = CODE_TABS[activeTab] || CODE_TABS.cargo;
  pre.innerHTML = highlightCode(raw, activeTab === 'cargo' ? 'toml' : 'rust');
  document.querySelectorAll<HTMLButtonElement>('.code-tab').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === activeTab);
  });
}

function applyLocale(locale: SiteLocale): void {
  currentLocale = locale;
  const dict = STRINGS[locale];
  document.documentElement.lang = locale === 'zh' ? 'zh-CN' : 'en';
  document.title = dict.pageTitle;

  document.querySelectorAll<HTMLElement>('[data-i18n]').forEach((el) => {
    const key = el.dataset.i18n as SiteI18nKey | undefined;
    if (key && dict[key]) {
      el.textContent = dict[key];
    }
  });

  document.querySelectorAll<HTMLElement>('[data-i18n-title]').forEach((el) => {
    const key = el.dataset.i18nTitle as SiteI18nKey | undefined;
    if (key && dict[key]) {
      el.title = dict[key];
    }
  });

  document.querySelectorAll<HTMLElement>('[data-i18n-aria]').forEach((el) => {
    const key = el.dataset.i18nAria as SiteI18nKey | undefined;
    if (key && dict[key]) {
      el.setAttribute('aria-label', dict[key]);
    }
  });

  document.querySelectorAll<HTMLAnchorElement>('[data-cross-base]').forEach((el) => {
    const base = el.dataset.crossBase;
    if (base) {
      el.href = buildCrossSiteUrl(base, locale);
    }
  });

  document.querySelectorAll<HTMLAnchorElement>('[data-docs-path]').forEach((el) => {
    const sub = el.dataset.docsPath ?? '';
    el.href = buildDocsUrl(locale, sub);
  });

  try {
    window.localStorage.setItem(STORAGE_KEY, locale);
  } catch {
    // Ignore private-mode storage restrictions
  }

  renderCodeTab();
}

function openExampleModal(id: string): void {
  if (!isExampleName(id)) return;
  const code = MOJING_EXAMPLES[id];
  const backdrop = document.getElementById('code-modal-backdrop');
  const titleEl = document.getElementById('code-modal-title');
  const bodyEl = document.getElementById('code-modal-body');
  if (!backdrop || !titleEl || !bodyEl) return;

  activeExampleId = id;
  titleEl.textContent = `crates/mojing-native/examples/${id}.rs`;
  bodyEl.innerHTML = highlightCode(code, 'rust');
  backdrop.hidden = false;
  document.body.classList.add('nav-open');
}

function closeExampleModal(): void {
  const backdrop = document.getElementById('code-modal-backdrop');
  if (!backdrop) return;
  backdrop.hidden = true;
  activeExampleId = null;
  document.body.classList.remove('nav-open');
}

function init(): void {
  applyLocale(currentLocale);

  // Language toggle
  document.getElementById('btn-site-lang')?.addEventListener('click', () => {
    applyLocale(currentLocale === 'en' ? 'zh' : 'en');
  });

  // Cargo command copy
  const cargoBtn = document.getElementById('btn-copy-cargo');
  cargoBtn?.addEventListener('click', () => {
    copyToClipboard('cargo add mojing').then(() => {
      cargoBtn.textContent = STRINGS[currentLocale].heroCopied;
      setTimeout(() => {
        cargoBtn.textContent = STRINGS[currentLocale].heroCopyBtn;
      }, 1500);
    });
  });

  // Code workbench tabs & copy
  document.querySelectorAll<HTMLButtonElement>('.code-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.tab as CodeTabId | undefined;
      if (tab && tab in CODE_TABS) {
        activeTab = tab;
        renderCodeTab();
      }
    });
  });

  const codeCopyBtn = document.getElementById('btn-copy-code');
  codeCopyBtn?.addEventListener('click', () => {
    copyToClipboard(CODE_TABS[activeTab] || '').then(() => {
      codeCopyBtn.textContent = STRINGS[currentLocale].heroCopied;
      setTimeout(() => {
        codeCopyBtn.textContent = STRINGS[currentLocale].heroCopyBtn;
      }, 1500);
    });
  });

  // Example cards: view source, download .rs, copy cargo command
  document.querySelectorAll<HTMLButtonElement>('[data-view-example]').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (btn.dataset.viewExample) openExampleModal(btn.dataset.viewExample);
    });
  });

  document.querySelectorAll<HTMLButtonElement>('[data-download-example]').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (btn.dataset.downloadExample) downloadRustExample(btn.dataset.downloadExample);
    });
  });

  document.querySelectorAll<HTMLButtonElement>('[data-copy-cmd]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const cmd = btn.dataset.copyCmd || '';
      copyToClipboard(cmd).then(() => {
        btn.textContent = STRINGS[currentLocale].heroCopied;
        setTimeout(() => {
          btn.textContent = STRINGS[currentLocale].exCopyCmd;
        }, 1400);
      });
    });
  });

  // Modal controls
  document.getElementById('btn-modal-close')?.addEventListener('click', closeExampleModal);
  document.getElementById('code-modal-backdrop')?.addEventListener('click', (e) => {
    if (e.target === e.currentTarget) closeExampleModal();
  });
  document.getElementById('btn-modal-download')?.addEventListener('click', () => {
    if (activeExampleId) downloadRustExample(activeExampleId);
  });
  const modalCopyBtn = document.getElementById('btn-modal-copy');
  modalCopyBtn?.addEventListener('click', () => {
    if (!activeExampleId) return;
    copyToClipboard(MOJING_EXAMPLES[activeExampleId]).then(() => {
      modalCopyBtn.textContent = STRINGS[currentLocale].heroCopied;
      setTimeout(() => {
        modalCopyBtn.textContent = STRINGS[currentLocale].heroCopyBtn;
      }, 1500);
    });
  });

  // Mobile hamburger drawer
  const menuBtn = document.getElementById('btn-mobile-menu');
  const drawer = document.getElementById('mobile-nav-drawer');
  const backdrop = document.getElementById('mobile-nav-backdrop');

  function setMenuOpen(open: boolean): void {
    if (!menuBtn || !drawer || !backdrop) return;
    menuBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    drawer.classList.toggle('open', open);
    drawer.setAttribute('aria-hidden', open ? 'false' : 'true');
    backdrop.hidden = !open;
    document.body.classList.toggle('nav-open', open);
  }

  menuBtn?.addEventListener('click', () => {
    const isOpen = menuBtn.getAttribute('aria-expanded') === 'true';
    setMenuOpen(!isOpen);
  });
  backdrop?.addEventListener('click', () => setMenuOpen(false));
  drawer?.querySelectorAll('a').forEach((link) => {
    link.addEventListener('click', () => setMenuOpen(false));
  });

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closeExampleModal();
      setMenuOpen(false);
    }
  });

  // Respect prefers-reduced-motion
  if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    document.querySelectorAll('video').forEach((v) => v.pause());
  }
}

init();
