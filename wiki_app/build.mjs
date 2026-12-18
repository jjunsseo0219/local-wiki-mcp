import fs from 'node:fs';
import path from 'node:path';
import { build } from 'esbuild';

const root = process.cwd();
const templatePath = path.join(root, 'src', 'template.html');
const outDir = path.join(root, 'dist');
const outPath = path.join(outDir, 'wiki_app.html');

const result = await build({
  entryPoints: [path.join(root, 'src', 'app.ts')],
  bundle: true,
  format: 'iife',
  minify: true,
  write: false,
  target: ['es2022'],
  platform: 'browser',
});

const bundledJs = result.outputFiles[0].text.replace(/<\/script>/gi, '<\\/script>');
const template = fs.readFileSync(templatePath, 'utf-8');

if (!template.includes('/*__APP_BUNDLE__*/')) {
  throw new Error('Placeholder /*__APP_BUNDLE__*/ not found in src/template.html');
}

const finalHtml = template.replace('/*__APP_BUNDLE__*/', () => bundledJs);
fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(outPath, finalHtml, 'utf-8');

const sizeKb = (Buffer.byteLength(finalHtml, 'utf-8') / 1024).toFixed(1);
console.log(`[wiki_app] Built ${outPath} (${sizeKb} KB)`);
