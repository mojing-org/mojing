import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const siteDir = path.resolve(__dirname, '..');
const repoDir = path.resolve(siteDir, '..');
const docsDir = path.join(siteDir, 'docs');
const distDir = path.join(siteDir, 'dist');

function walkFiles(dir, ext) {
  const results = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === '.vitepress' || entry.name === 'node_modules') continue;
      results.push(...walkFiles(full, ext));
    } else if (entry.name.endsWith(ext)) {
      results.push(full);
    }
  }
  return results.sort();
}

test('1. Bilingual docs have exact 1:1 EN/ZH file parity', () => {
  const allMd = walkFiles(docsDir, '.md').map((f) => path.relative(docsDir, f).split(path.sep).join('/'));
  const enFiles = allMd.filter((rel) => !rel.startsWith('zh/'));
  const zhFiles = allMd.filter((rel) => rel.startsWith('zh/')).map((rel) => rel.slice(3));

  assert.ok(enFiles.length >= 13, `Expected at least 13 EN docs, got ${enFiles.length}`);
  assert.deepEqual(enFiles, zhFiles, 'EN and ZH docs must have 1:1 file parity');
});

test('2. All local /images/* references in docs exist in docs/public/', () => {
  const allMd = walkFiles(docsDir, '.md');
  const publicDir = path.join(docsDir, 'public');
  const imgRegex = /(?:src="|!\[[^\]]*\]\()(\/images\/[^")\s]+)/g;

  for (const file of allMd) {
    const text = fs.readFileSync(file, 'utf8');
    let match;
    while ((match = imgRegex.exec(text)) !== null) {
      const imgPath = path.join(publicDir, match[1].replace(/^\/+/, ''));
      assert.ok(fs.existsSync(imgPath), `Missing doc image ${match[1]} referenced by ${file}`);
    }
  }
});

test('3. Zero CommonMark §6.2 broken CJK bolding in Chinese docs', () => {
  const zhMd = walkFiles(path.join(docsDir, 'zh'), '.md');
  // Closing ** right after CJK punctuation immediately followed by CJK char breaks CommonMark bolding
  const brokenBoldRe = /[）”》】、，。：；]\*\*[\u4e00-\u9fff]/;

  for (const file of zhMd) {
    const text = fs.readFileSync(file, 'utf8');
    assert.ok(!brokenBoldRe.test(text), `Broken CommonMark CJK bolding detected in ${file}`);
  }
});

test('4. Zero internal workflow jargon or pinned wgpu version in public content', () => {
  const filesToCheck = [
    path.join(siteDir, 'website', 'index.html'),
    path.join(siteDir, 'website', 'src', 'site-state.ts'),
    path.join(siteDir, 'website', 'public', 'llms.txt'),
    ...walkFiles(docsDir, '.md'),
  ];

  const forbidden = [
    /\bConstitution\b/i,
    /\bSDD\b/,
    /\bSpec\s+00\d\b/i,
    /\bADR-\d+\b/i,
    /\bWeek\s+[1-6]\b/i,
    /\bwgpu\s+\d+(?!D\b)/i,
  ];

  for (const file of filesToCheck) {
    const text = fs.readFileSync(file, 'utf8');
    for (const pattern of forbidden) {
      assert.ok(!pattern.test(text), `Forbidden pattern ${pattern} found in ${file}`);
    }
  }
});

test('5. All 6 Rust native examples are synced in examples-data.ts', () => {
  const examplesDataPath = path.join(siteDir, 'website', 'src', 'examples-data.ts');
  const examplesData = fs.readFileSync(examplesDataPath, 'utf8');
  const expected = [
    'headless_png',
    'pbr_ibl_studio',
    'shadows_and_bloom',
    'instancing_100k',
    'custom_wgsl_wave',
    'desktop_demo',
  ];

  for (const name of expected) {
    const rsPath = path.join(repoDir, 'crates', 'mojing-native', 'examples', `${name}.rs`);
    assert.ok(fs.existsSync(rsPath), `Missing Rust example ${rsPath}`);
    assert.ok(examplesData.includes(`"${name}":`), `Missing ${name} in examples-data.ts`);
  }
});

test('6. Built landing page satisfies SEO, GEO JSON-LD, video MP4-only, GTM, and Leon Li credit', () => {
  const indexHtmlPath = path.join(distDir, 'index.html');
  assert.ok(fs.existsSync(indexHtmlPath), 'dist/index.html must exist (run npm run build first)');
  const html = fs.readFileSync(indexHtmlPath, 'utf8');

  // SEO meta & links
  assert.match(html, /<link\s+rel="canonical"\s+href="https:\/\/mojing\.gpujs\.org\/"/);
  assert.match(html, /hreflang="en"/);
  assert.match(html, /hreflang="zh-CN"/);
  assert.match(html, /hreflang="x-default"/);
  assert.match(html, /property="og:title"/);
  assert.match(html, /name="twitter:card"/);

  // GTM & Leon Li attribution (preserve referrer & SEO equity: no noopener / noreferrer)
  assert.ok(html.includes('GTM-KSWST2VL'), 'Missing GTM-KSWST2VL');
  assert.ok(html.includes('https://liyang.me'), 'Missing Leon Li link');
  assert.ok(html.includes('Leon Li'), 'Missing Leon Li name');
  assert.match(
    html,
    /<a[^>]+href="https:\/\/liyang\.me"[^>]+target="_blank"[^>]*>Leon Li<\/a>/,
    'Missing Leon Li target="_blank" link',
  );
  assert.ok(
    !/<a[^>]+href="https:\/\/liyang\.me"[^>]+rel="[^"]*(?:noopener|noreferrer)[^"]*"[^>]*>/i.test(html),
    'Leon Li link must not include noopener or noreferrer',
  );

  // Zero .webm references (H.264 .mp4 only)
  assert.ok(!html.includes('.webm'), 'Found broken .webm reference in dist/index.html');

  // Zero empty data-i18n elements
  assert.ok(!/data-i18n="[^"]*"[^>]*>\s*<\//.test(html), 'Found empty data-i18n element in dist/index.html');

  // GEO JSON-LD validation
  const ldMatch = html.match(/<script\s+type="application\/ld\+json">([\s\S]*?)<\/script>/);
  assert.ok(ldMatch, 'Missing application/ld+json script in dist/index.html');
  const ld = JSON.parse(ldMatch[1]);
  assert.ok(Array.isArray(ld['@graph']), 'JSON-LD must contain @graph array');
  const types = new Set(ld['@graph'].map((node) => node['@type']));
  for (const requiredType of ['SoftwareSourceCode', 'Organization', 'Person', 'FAQPage']) {
    assert.ok(types.has(requiredType), `JSON-LD @graph missing ${requiredType}`);
  }
});

test('7. Built VitePress docs include canonical URL, GTM, TechArticle JSON-LD, and Leon Li footer', () => {
  const docsHtml = walkFiles(path.join(distDir, 'docs'), '.html').filter(
    (f) => path.basename(f) !== '404.html',
  );
  assert.ok(docsHtml.length >= 26, `Expected at least 26 built docs pages, got ${docsHtml.length}`);

  for (const file of docsHtml) {
    const html = fs.readFileSync(file, 'utf8');
    assert.ok(html.includes('rel="canonical"'), `Missing canonical tag in ${file}`);
    assert.ok(html.includes('GTM-KSWST2VL'), `Missing GTM-KSWST2VL in ${file}`);
    assert.ok(html.includes('https://liyang.me'), `Missing Leon Li link in ${file}`);
    assert.ok(
      !/<a[^>]+href="https:\/\/liyang\.me"[^>]+rel="[^"]*(?:noopener|noreferrer)[^"]*"[^>]*>/i.test(html),
      `Leon Li link in ${file} must not include noopener or noreferrer`,
    );
    const ldMatch = html.match(/<script\s+type="application\/ld\+json">([\s\S]*?)<\/script>/);
    assert.ok(ldMatch, `Missing TechArticle JSON-LD in ${file}`);
    const parsed = JSON.parse(ldMatch[1]);
    assert.equal(parsed['@type'], 'TechArticle', `Expected TechArticle JSON-LD in ${file}`);
  }
});

test('8. Build artifacts include CNAME, .nojekyll, robots.txt, sitemap.xml, llms.txt, and llms-full.txt', () => {
  assert.equal(fs.readFileSync(path.join(distDir, 'CNAME'), 'utf8').trim(), 'mojing.gpujs.org');
  assert.ok(fs.existsSync(path.join(distDir, '.nojekyll')));

  const robots = fs.readFileSync(path.join(distDir, 'robots.txt'), 'utf8');
  assert.ok(robots.includes('Sitemap: https://mojing.gpujs.org/sitemap.xml'));

  const sitemap = fs.readFileSync(path.join(distDir, 'sitemap.xml'), 'utf8');
  assert.ok(sitemap.includes('<loc>https://mojing.gpujs.org/</loc>'));
  assert.ok(sitemap.includes('<loc>https://mojing.gpujs.org/docs/guide/story-and-logo.html</loc>'));
  assert.ok(sitemap.includes('<loc>https://mojing.gpujs.org/docs/zh/guide/story-and-logo.html</loc>'));

  const llms = fs.readFileSync(path.join(distDir, 'llms.txt'), 'utf8');
  assert.ok(llms.includes('Mojing'));

  const llmsFull = fs.readFileSync(path.join(distDir, 'llms-full.txt'), 'utf8');
  assert.ok(llmsFull.length > 15_000, `Expected llms-full.txt > 15KB, got ${llmsFull.length}`);
  assert.ok(llmsFull.includes('Pinhole Ray-M'));
  assert.ok(llmsFull.includes('Reverse-Z'));
});
