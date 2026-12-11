#!/usr/bin/env node
/**
 * Unified production build for mojing.gpujs.org:
 * 1. Sync 6 Rust native examples -> website/src/examples-data.ts
 * 2. Build VitePress bilingual docs -> docs/.vitepress/dist
 * 3. Build Vite + TS landing page -> dist/
 * 4. Merge docs into dist/docs/
 * 5. Emit CNAME, .nojekyll, SEO sitemap.xml, and GEO llms-full.txt
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const siteDir = path.resolve(__dirname, '..');
const distDir = path.join(siteDir, 'dist');
const docsDir = path.join(siteDir, 'docs');
const docsDistDir = path.join(docsDir, '.vitepress', 'dist');
const SITE_ORIGIN = 'https://mojing.gpujs.org';

function run(cmd, args, cwd = siteDir) {
  console.log(`[mojing-build] $ ${cmd} ${args.join(' ')}`);
  execFileSync(cmd, args, { cwd, stdio: 'inherit' });
}

function walkFiles(dir, ext) {
  const results = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkFiles(full, ext));
    } else if (entry.name.endsWith(ext)) {
      results.push(full);
    }
  }
  return results.sort();
}

function stripFrontmatter(md) {
  return md.replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n*/, '').trim();
}

// 1. Sync Rust examples
run(process.execPath, [path.join(__dirname, 'sync-examples.mjs')]);

// 2. Build VitePress docs
const npxBin = process.platform === 'win32' ? 'npx.cmd' : 'npx';
run(npxBin, ['vitepress', 'build', 'docs']);

// 3. Build Vite website into dist/
run(npxBin, ['vite', 'build', '--config', 'website/vite.config.ts']);

// 4. Copy VitePress dist into dist/docs/
const targetDocsDir = path.join(distDir, 'docs');
fs.rmSync(targetDocsDir, { recursive: true, force: true });
fs.cpSync(docsDistDir, targetDocsDir, { recursive: true });
console.log('[mojing-build] Copied VitePress docs -> dist/docs/');

// 5. Write CNAME & .nojekyll
fs.writeFileSync(path.join(distDir, 'CNAME'), 'mojing.gpujs.org\n', 'utf8');
fs.writeFileSync(path.join(distDir, '.nojekyll'), '', 'utf8');

// 6. Generate SEO sitemap.xml
const today = new Date().toISOString().slice(0, 10);
const htmlFiles = walkFiles(targetDocsDir, '.html').filter(
  (file) => path.basename(file) !== '404.html',
);

const urls = [
  { loc: `${SITE_ORIGIN}/`, priority: '1.0' },
  { loc: `${SITE_ORIGIN}/?lang=zh`, priority: '0.9' },
];

for (const file of htmlFiles) {
  const rel = path.relative(distDir, file).split(path.sep).join('/');
  const cleanRel = rel.replace(/(^|\/)index\.html$/, '$1');
  const priority = cleanRel === 'docs/' || cleanRel === 'docs/zh/' ? '0.9' : '0.8';
  urls.push({ loc: `${SITE_ORIGIN}/${cleanRel}`, priority });
}

const sitemapXml = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${urls
  .map(
    (u) => `  <url>
    <loc>${u.loc}</loc>
    <lastmod>${today}</lastmod>
    <priority>${u.priority}</priority>
  </url>`,
  )
  .join('\n')}
</urlset>
`;
fs.writeFileSync(path.join(distDir, 'sitemap.xml'), sitemapXml, 'utf8');
console.log(`[mojing-build] Generated sitemap.xml (${urls.length} URLs)`);

// 7. Generate GEO llms-full.txt (llms.txt + full EN learning docs)
const llmsSummary = fs.readFileSync(path.join(siteDir, 'website', 'public', 'llms.txt'), 'utf8').trim();
const enDocsOrder = [
  'guide/story-and-logo.md',
  'guide/introduction.md',
  'guide/quick-start.md',
  'fundamentals/3d-math-and-transforms.md',
  'fundamentals/gpu-pipeline-and-reverse-z.md',
  'fundamentals/lighting-pbr-and-hdr.md',
  'fundamentals/gpu-driven-and-compute.md',
  'architecture/core-and-slotmap.md',
  'architecture/render-graph-and-shadows.md',
  'architecture/picking-and-custom-wgsl.md',
  'examples/native-examples.md',
  'ecosystem/mojing-and-gpujs.md',
];

const sections = [llmsSummary];
for (const rel of enDocsOrder) {
  const fullPath = path.join(docsDir, rel);
  if (fs.existsSync(fullPath)) {
    const body = stripFrontmatter(fs.readFileSync(fullPath, 'utf8'));
    sections.push(`\n---\nSource: ${SITE_ORIGIN}/docs/${rel.replace(/\.md$/, '.html')}\n\n${body}`);
  }
}

fs.writeFileSync(path.join(distDir, 'llms-full.txt'), `${sections.join('\n')}\n`, 'utf8');
console.log(`[mojing-build] Generated llms-full.txt (${enDocsOrder.length} docs concatenated)`);
