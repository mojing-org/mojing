import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const docsDistDir = path.resolve(__dirname, '../docs/.vitepress/dist');

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.ico': 'image/x-icon',
  '.json': 'application/json',
  '.woff2': 'font/woff2',
  '.mp4': 'video/mp4',
  '.xml': 'application/xml; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
};

/** Mounts built VitePress docs under `/docs/` during `npm run dev` to mirror production. */
function serveDocsInDev(): Plugin {
  return {
    name: 'mojing-serve-docs-in-dev',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const rawUrl = req.url ?? '';
        if (rawUrl === '/docs') {
          res.statusCode = 302;
          res.setHeader('Location', '/docs/');
          res.end();
          return;
        }
        if (!rawUrl.startsWith('/docs/')) {
          next();
          return;
        }
        const pathname = rawUrl.split('?')[0].slice('/docs/'.length);
        const rel = pathname === '' || pathname.endsWith('/') ? `${pathname}index.html` : pathname;
        const candidate = path.resolve(docsDistDir, rel);
        if (!candidate.startsWith(docsDistDir) || !fs.existsSync(candidate) || !fs.statSync(candidate).isFile()) {
          next();
          return;
        }
        const ext = path.extname(candidate).toLowerCase();
        res.statusCode = 200;
        res.setHeader('Content-Type', MIME[ext] || 'application/octet-stream');
        fs.createReadStream(candidate).pipe(res);
      });
    },
  };
}

export default defineConfig({
  root: __dirname,
  base: './',
  plugins: [serveDocsInDev()],
  build: {
    outDir: path.resolve(__dirname, '../dist'),
    emptyOutDir: true,
    sourcemap: false,
  },
});
