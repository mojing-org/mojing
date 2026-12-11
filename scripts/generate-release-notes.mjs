#!/usr/bin/env node
/**
 * Standard, engineering-grade GitHub Release Notes generator for Mojing (`《墨经》`).
 *
 * Combines:
 *  1. Curated highlights from `CHANGELOG.md` for the target version
 *  2. Categorized Conventional Commits since the previous release tag (`prev..tag`)
 *  3. Merged Pull Requests & GitHub `@handle` attribution (via `gh api` when running in CI)
 *  4. Per-contributor breakdown (who contributed what & commit counts)
 *  5. Quick installation snippet, crate links, and Full Changelog compare link
 *
 * Usage:
 *   node scripts/generate-release-notes.mjs --tag v0.1.2 --out release-notes.md
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const REPO_SLUG = process.env.GITHUB_REPOSITORY || 'mojing-org/mojing';

function parseArgs(argv) {
  let tag = '';
  let out = '';
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--tag' && argv[i + 1]) tag = argv[++i];
    else if (argv[i] === '--out' && argv[i + 1]) out = argv[++i];
  }
  if (!tag) {
    tag = git(['describe', '--tags', '--abbrev=0']).trim() || 'HEAD';
  }
  return { tag, out };
}

function git(args) {
  try {
    return execFileSync('git', args, { cwd: rootDir, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] });
  } catch {
    return '';
  }
}

function findPreviousTag(currentTag) {
  const tags = git(['tag', '--sort=-creatordate'])
    .split('\n')
    .map((t) => t.trim())
    .filter((t) => /^v\d+\.\d+\.\d+/.test(t));

  const idx = tags.indexOf(currentTag);
  if (idx >= 0 && idx + 1 < tags.length) {
    return tags[idx + 1];
  }
  if (idx === -1 && tags.length > 0) {
    return tags[0];
  }
  return '';
}

function extractChangelogSection(version) {
  const changelogPath = path.join(rootDir, 'CHANGELOG.md');
  if (!fs.existsSync(changelogPath)) return '';
  const content = fs.readFileSync(changelogPath, 'utf8');
  const escaped = version.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const headerRe = new RegExp(`^##\\s+\\[${escaped}\\][^\\n]*\\n`, 'm');
  const match = headerRe.exec(content);
  if (!match) return '';
  const start = match.index + match[0].length;
  const rest = content.slice(start);
  const nextHeader = rest.search(/^##\s+\[/m);
  const section = nextHeader >= 0 ? rest.slice(0, nextHeader) : rest;
  return section.trim();
}

function parseCommits(range) {
  const sep = '\x1f';
  const recSep = '\x1e';
  const raw = git([
    'log',
    range,
    '--no-merges',
    `--format=%H${sep}%h${sep}%an${sep}%ae${sep}%ad${sep}%s${recSep}`,
    '--date=short',
  ]);
  if (!raw.trim()) return [];
  return raw
    .split(recSep)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((entry) => {
      const [hash, shortHash, author, email, date, subject] = entry.split(sep);
      const prMatch = subject.match(/\(#(\d+)\)\s*$/);
      const prNumber = prMatch ? Number(prMatch[1]) : null;
      const convMatch = subject.match(/^([a-z]+)(?:\(([^)]+)\))?(!)?:\s*(.+)$/);
      return {
        hash,
        shortHash,
        author,
        email,
        date,
        subject,
        prNumber,
        type: convMatch ? convMatch[1] : 'other',
        scope: convMatch ? convMatch[2] || '' : '',
        breaking: Boolean(convMatch && convMatch[3]),
        summary: convMatch ? convMatch[4] : subject,
      };
    });
}

function fetchMergedPrs(commits) {
  if (!process.env.GH_TOKEN && !process.env.GITHUB_TOKEN) return [];
  const prNumbers = [...new Set(commits.map((c) => c.prNumber).filter(Boolean))];
  const prs = [];
  for (const num of prNumbers) {
    try {
      const json = execFileSync(
        'gh',
        ['api', `repos/${REPO_SLUG}/pulls/${num}`, '--jq', '{number,title,url:.html_url,author:.user.login}'],
        { cwd: rootDir, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
      );
      prs.push(JSON.parse(json));
    } catch {
      // Ignore individual PR API failures gracefully
    }
  }
  return prs;
}

function fetchGithubHandles(commits) {
  const handles = new Map();
  if (!process.env.GH_TOKEN && !process.env.GITHUB_TOKEN) return handles;
  const seenEmails = new Set();
  for (const c of commits) {
    if (seenEmails.has(c.email)) continue;
    seenEmails.add(c.email);
    try {
      const login = execFileSync(
        'gh',
        ['api', `repos/${REPO_SLUG}/commits/${c.hash}`, '--jq', '.author.login // empty'],
        { cwd: rootDir, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
      ).trim();
      if (login) handles.set(c.email, `@${login}`);
    } catch {
      // Fall back to git author name
    }
  }
  return handles;
}

function categorizeCommits(commits) {
  const groups = [
    { key: 'breaking', title: '### 🚨 Breaking Changes', items: [] },
    { key: 'feat', title: '### ✨ New Features & Enhancements', items: [] },
    { key: 'fix', title: '### 🐛 Bug Fixes', items: [] },
    { key: 'perf', title: '### ⚡ Performance Improvements', items: [] },
    { key: 'docs', title: '### 📚 Documentation & Website', items: [] },
    { key: 'build', title: '### 🛠️ Build, CI & Packaging', items: [] },
    { key: 'other', title: '### 🔧 Maintenance & Other Changes', items: [] },
  ];
  const byKey = Object.fromEntries(groups.map((g) => [g.key, g]));

  for (const c of commits) {
    if (c.breaking) byKey.breaking.items.push(c);
    else if (c.type === 'feat') byKey.feat.items.push(c);
    else if (c.type === 'fix') byKey.fix.items.push(c);
    else if (c.type === 'perf') byKey.perf.items.push(c);
    else if (c.type === 'docs') byKey.docs.items.push(c);
    else if (c.type === 'build' || c.type === 'ci') byKey.build.items.push(c);
    else byKey.other.items.push(c);
  }
  return groups.filter((g) => g.items.length > 0);
}

function buildContributorSummary(commits, handles) {
  const map = new Map();
  for (const c of commits) {
    const key = handles.get(c.email) || c.author;
    if (!map.has(key)) {
      map.set(key, { display: key, authorName: c.author, commits: [] });
    }
    map.get(key).commits.push(c);
  }
  return [...map.values()].sort((a, b) => b.commits.length - a.commits.length);
}

function main() {
  const { tag, out } = parseArgs(process.argv.slice(2));
  const version = tag.replace(/^v/, '');
  const prevTag = findPreviousTag(tag);
  const range = prevTag ? `${prevTag}..${tag}` : tag;

  const commits = parseCommits(range);
  const prs = fetchMergedPrs(commits);
  const handles = fetchGithubHandles(commits);
  const categories = categorizeCommits(commits);
  const contributors = buildContributorSummary(commits, handles);
  const changelogSection = extractChangelogSection(version);

  const lines = [];
  lines.push(`# Mojing (《墨经》) ${tag}`);
  lines.push('');
  lines.push(
    `> **Pure Rust + wgpu GPU-Driven 3D Rendering Engine** · [Website](https://mojing.gpujs.org/) · [Learning Docs](https://mojing.gpujs.org/docs/) · [docs.rs](https://docs.rs/mojing/${version}) · [crates.io](https://crates.io/crates/mojing/${version})`,
  );
  lines.push('');

  // Quick Install
  lines.push('## 📦 Installation');
  lines.push('');
  lines.push('```toml');
  lines.push('[dependencies]');
  lines.push(`mojing = "${version}"`);
  lines.push(`# Native Metal / Vulkan / DX12 headless rendering:`);
  lines.push(`# mojing = { version = "${version}", features = ["native"] }`);
  lines.push(`# Optional native winit WindowApp host (implies native):`);
  lines.push(`# mojing = { version = "${version}", features = ["window"] }`);
  lines.push('```');
  lines.push('');

  // Release Highlights from CHANGELOG.md
  if (changelogSection) {
    lines.push('## 🌟 Release Highlights');
    lines.push('');
    lines.push(changelogSection);
    lines.push('');
  }

  // Merged Pull Requests
  lines.push('## 🔀 Pull Requests Included');
  lines.push('');
  if (prs.length > 0) {
    for (const pr of prs) {
      lines.push(`- **#${pr.number}** ${pr.title} — by @${pr.author} ([view PR](${pr.url}))`);
    }
  } else {
    lines.push(
      '_All changes in this release were committed directly to `main` (no external pull requests merged in this window)._',
    );
  }
  lines.push('');

  // Categorized Commit Log
  lines.push(`## 📝 What's Changed (${commits.length} commits${prevTag ? ` since \`${prevTag}\`` : ''})`);
  lines.push('');
  for (const group of categories) {
    lines.push(group.title);
    lines.push('');
    for (const c of group.items) {
      const scope = c.scope ? `**${c.scope}**: ` : '';
      const who = handles.get(c.email) || c.author;
      const commitLink = `[\`${c.shortHash}\`](https://github.com/${REPO_SLUG}/commit/${c.hash})`;
      lines.push(`- ${scope}${c.summary} (${commitLink} · ${who})`);
    }
    lines.push('');
  }

  // Contributors Breakdown
  lines.push(`## 👥 Contributors (${contributors.length})`);
  lines.push('');
  lines.push('Thank you to everyone who contributed to this release:');
  lines.push('');
  for (const contrib of contributors) {
    const label =
      contrib.display.startsWith('@') && contrib.authorName !== contrib.display.slice(1)
        ? `**${contrib.authorName}** (${contrib.display})`
        : `**${contrib.display}**`;
    const scopes = [...new Set(contrib.commits.map((c) => c.scope || c.type))].slice(0, 6).join(', ');
    lines.push(`- ${label} — **${contrib.commits.length}** commits (${scopes})`);
  }
  lines.push('');

  // Crates Published & Full Changelog
  lines.push('## 🔗 Published Crates & Full Diff');
  lines.push('');
  lines.push(`- [\`mojing\` ${version}](https://crates.io/crates/mojing/${version}) — Unified top-level facade crate`);
  lines.push(`- [\`mojing-core\` ${version}](https://crates.io/crates/mojing-core/${version}) — Pure Rust + wgpu rendering core (Native + \`wasm32\`)`);
  lines.push(`- [\`mojing-native\` ${version}](https://crates.io/crates/mojing-native/${version}) — Native headless renderer, Golden Image harness & optional \`window\` host`);
  if (prevTag) {
    lines.push('');
    lines.push(`**Full Changelog**: https://github.com/${REPO_SLUG}/compare/${prevTag}...${tag}`);
  }
  lines.push('');

  const markdown = lines.join('\n');
  if (out) {
    fs.writeFileSync(out, markdown, 'utf8');
    console.log(`[release-notes] Wrote ${out} (${commits.length} commits, ${prs.length} PRs, ${contributors.length} contributors)`);
  } else {
    process.stdout.write(markdown);
  }
}

main();
