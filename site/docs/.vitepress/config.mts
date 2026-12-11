import { defineConfig } from 'vitepress';

const SITE_ORIGIN = 'https://mojing.gpujs.org';

export default defineConfig({
  base: '/docs/',
  appearance: 'dark',
  lastUpdated: false,
  cleanUrls: false,
  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/docs/favicon.svg' }],
    ['link', { rel: 'icon', href: '/docs/favicon.ico', sizes: 'any' }],
    ['link', { rel: 'apple-touch-icon', href: '/docs/apple-touch-icon.png' }],
    ['meta', { name: 'theme-color', content: '#080b11' }],
    ['meta', { name: 'author', content: 'Leon Li' }],
    ['meta', { name: 'robots', content: 'index, follow, max-image-preview:large, max-snippet:-1' }],
    ['meta', { property: 'og:type', content: 'article' }],
    ['meta', { property: 'og:site_name', content: 'Mojing (《墨经》) Docs' }],
    ['meta', { property: 'og:image', content: `${SITE_ORIGIN}/assets/media/hero-custom-wgsl.png` }],
    ['meta', { name: 'twitter:card', content: 'summary_large_image' }],
    ['script', { async: '', src: 'https://www.googletagmanager.com/gtm.js?id=GTM-KSWST2VL' }],
    [
      'script',
      {},
      "window.dataLayer = window.dataLayer || []; function gtag(){dataLayer.push(arguments);} gtag('js', new Date());",
    ],
  ],
  transformPageData(pageData) {
    const relHtml = pageData.relativePath.replace(/\.md$/, '.html').replace(/(^|\/)index\.html$/, '$1');
    const canonicalUrl = `${SITE_ORIGIN}/docs/${relHtml}`;
    const isZh = pageData.relativePath.startsWith('zh/');
    const pageTitle = pageData.title ? `${pageData.title} | Mojing (《墨经》)` : 'Mojing (《墨经》) Docs';
    const pageDesc =
      pageData.description ||
      (isZh
        ? 'Mojing（《墨经》）纯 Rust + wgpu 现代 GPU-Driven 3D 渲染引擎学习文档：从墨经故事、零基础 3D 图形原理到核心架构与可运行原生示例。'
        : 'Learning documentation for Mojing (《墨经》), a pure Rust + wgpu GPU-driven 3D rendering engine: origin story, 3D fundamentals, core architecture, and runnable native examples.');

    pageData.frontmatter.head ??= [];
    pageData.frontmatter.head.push(
      ['link', { rel: 'canonical', href: canonicalUrl }],
      ['meta', { property: 'og:url', content: canonicalUrl }],
      ['meta', { property: 'og:title', content: pageTitle }],
      ['meta', { property: 'og:description', content: pageDesc }],
      [
        'script',
        { type: 'application/ld+json' },
        JSON.stringify({
          '@context': 'https://schema.org',
          '@type': 'TechArticle',
          headline: pageData.title || 'Mojing Documentation',
          description: pageDesc,
          url: canonicalUrl,
          inLanguage: isZh ? 'zh-CN' : 'en',
          author: {
            '@type': 'Person',
            name: 'Leon Li',
            url: 'https://liyang.me',
          },
          publisher: {
            '@type': 'Organization',
            name: 'mojing-org',
            url: 'https://github.com/mojing-org',
          },
          about: {
            '@type': 'SoftwareSourceCode',
            name: 'Mojing',
            url: `${SITE_ORIGIN}/`,
          },
        }),
      ],
    );
  },
  locales: {
    root: {
      label: 'English',
      lang: 'en',
      title: 'Mojing',
      description: 'Modern GPU-Driven 3D Rendering Engine in Pure Rust & wgpu',
      themeConfig: {
        nav: [
          { text: 'Docs Home', link: '/' },
          { text: 'Story & Guide', link: '/guide/story-and-logo' },
          { text: '3D Fundamentals', link: '/fundamentals/3d-math-and-transforms' },
          { text: 'Architecture', link: '/architecture/core-and-slotmap' },
          { text: 'Examples', link: '/examples/native-examples' },
          { text: 'docs.rs', link: 'https://docs.rs/mojing' },
          { text: 'Mojing Site', link: '/../', target: '_blank' },
          { text: 'gpujs.org', link: 'https://gpujs.org/?lang=en' },
        ],
        sidebar: [
          {
            text: 'Start Here',
            items: [
              { text: 'The Story of《墨经》& Logo', link: '/guide/story-and-logo' },
              { text: 'Introduction & Positioning', link: '/guide/introduction' },
              { text: 'Quick Start (5 Minutes)', link: '/guide/quick-start' },
            ],
          },
          {
            text: '3D Graphics Fundamentals',
            items: [
              { text: '3D Math, Coordinates & Transforms', link: '/fundamentals/3d-math-and-transforms' },
              { text: 'GPU Pipeline & Reverse-Z', link: '/fundamentals/gpu-pipeline-and-reverse-z' },
              { text: 'Lighting, PBR, IBL & HDR', link: '/fundamentals/lighting-pbr-and-hdr' },
              { text: 'GPU-Driven Rendering & Compute', link: '/fundamentals/gpu-driven-and-compute' },
            ],
          },
          {
            text: 'Mojing Core Architecture',
            items: [
              { text: 'Crates, SlotMap & Mega-Buffer', link: '/architecture/core-and-slotmap' },
              { text: '5-Pass HDR Render Graph & Shadows', link: '/architecture/render-graph-and-shadows' },
              { text: 'Dual-Track Picking & Custom WGSL', link: '/architecture/picking-and-custom-wgsl' },
            ],
          },
          {
            text: 'Examples & Ecosystem',
            items: [
              { text: '6 Runnable Native Examples', link: '/examples/native-examples' },
              { text: 'Mojing + gpujs Dual-Target Ecosystem', link: '/ecosystem/mojing-and-gpujs' },
            ],
          },
        ],
        footer: {
          message: 'Dual-licensed under MIT OR Apache-2.0 · Created by <a href="https://liyang.me" target="_blank" rel="noopener">Leon Li</a>',
          copyright: 'Copyright © 2026 mojing-org · Mojing (《墨经》)',
        },
      },
    },
    zh: {
      label: '简体中文',
      lang: 'zh-CN',
      title: 'Mojing 墨经',
      description: '纯 Rust + wgpu 现代 GPU-Driven 3D 渲染引擎学习文档',
      themeConfig: {
        nav: [
          { text: '文档首页', link: '/zh/' },
          { text: '墨经故事与指南', link: '/zh/guide/story-and-logo' },
          { text: '3D 图形基础', link: '/zh/fundamentals/3d-math-and-transforms' },
          { text: '核心架构', link: '/zh/architecture/core-and-slotmap' },
          { text: '原生示例', link: '/zh/examples/native-examples' },
          { text: 'docs.rs API', link: 'https://docs.rs/mojing' },
          { text: '官网首页', link: '/../?lang=zh', target: '_blank' },
          { text: 'gpujs.org', link: 'https://gpujs.org/?lang=zh' },
        ],
        sidebar: [
          {
            text: '从这里开始',
            items: [
              { text: '《墨经》的故事与徽标寓意', link: '/zh/guide/story-and-logo' },
              { text: '引擎定位与架构对比', link: '/zh/guide/introduction' },
              { text: '5 分钟快速上手', link: '/zh/guide/quick-start' },
            ],
          },
          {
            text: '零基础 3D 图形原理',
            items: [
              { text: '3D 数学、坐标系与层级变换', link: '/zh/fundamentals/3d-math-and-transforms' },
              { text: '现代 GPU 管线与 Reverse-Z 深度', link: '/zh/fundamentals/gpu-pipeline-and-reverse-z' },
              { text: '物理光照、PBR、IBL 与 HDR', link: '/zh/fundamentals/lighting-pbr-and-hdr' },
              { text: 'GPU-Driven 渲染与 Compute 剔除', link: '/zh/fundamentals/gpu-driven-and-compute' },
            ],
          },
          {
            text: 'Mojing 核心架构拆解',
            items: [
              { text: 'Crate 分层、SlotMap 与 Mega-Buffer', link: '/zh/architecture/core-and-slotmap' },
              { text: '5-Pass HDR 帧图与软阴影', link: '/zh/architecture/render-graph-and-shadows' },
              { text: '双轨拾取与自定义 WGSL 扩展', link: '/zh/architecture/picking-and-custom-wgsl' },
            ],
          },
          {
            text: '实战示例与双端生态',
            items: [
              { text: '6 个可运行原生示例详解', link: '/zh/examples/native-examples' },
              { text: 'Mojing 与 gpujs 双端同构生态', link: '/zh/ecosystem/mojing-and-gpujs' },
            ],
          },
        ],
        outline: { label: '本页目录' },
        docFooter: { prev: '上一篇', next: '下一篇' },
        returnToTopLabel: '回到顶部',
        sidebarMenuLabel: '文档菜单',
        footer: {
          message: 'MIT OR Apache-2.0 双协议开源 · 作者 <a href="https://liyang.me" target="_blank" rel="noopener">Leon Li</a>',
          copyright: 'Copyright © 2026 mojing-org · Mojing（《墨经》）',
        },
      },
    },
  },
  themeConfig: {
    logo: '/images/logo.svg',
    siteTitle: 'Mojing',
    search: {
      provider: 'local',
    },
    socialLinks: [{ icon: 'github', link: 'https://github.com/mojing-org/mojing' }],
  },
});
