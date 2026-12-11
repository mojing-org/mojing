/**
 * Typed bilingual state (`en` default / `zh` toggle), cross-site `?lang=` helpers,
 * docs URL builder, and zero-dependency Rust/TOML syntax highlighter for Mojing (`《墨经》`).
 */

export type SiteLocale = 'en' | 'zh';
export type CodeTabId = 'cargo' | 'headless' | 'instancing' | 'picking';

export const STORAGE_KEY = 'mojing.locale';

export function resolveInitialLocale(search = '', stored: string | null = null): SiteLocale {
  const params = new URLSearchParams(search || '');
  const queryLang = params.get('lang');
  if (queryLang === 'zh' || queryLang === 'en') {
    return queryLang;
  }
  if (stored === 'zh' || stored === 'en') {
    return stored;
  }
  return 'en';
}

export function buildCrossSiteUrl(baseUrl: string, locale: SiteLocale): string {
  const url = new URL(baseUrl);
  url.searchParams.set('lang', locale === 'zh' ? 'zh' : 'en');
  return url.toString();
}

export function buildDocsUrl(locale: SiteLocale, subPath = ''): string {
  const clean = subPath.replace(/^\/+/, '');
  const prefix = locale === 'zh' ? './docs/zh/' : './docs/';
  return `${prefix}${clean}`;
}

export function escapeHtml(src: string): string {
  return src.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

/** Zero-dependency syntax highlighter for TOML and Rust snippets. */
export function highlightCode(src: string, lang: 'toml' | 'rust'): string {
  const esc = escapeHtml(src);
  if (lang === 'toml') {
    return esc.replace(
      /(#[^\n]*|\[[^\]]+\]|"(?:\\.|[^"])*"|\b(?:version|features|dependencies)\b)/g,
      (m) => {
        if (m.startsWith('#')) return `<span class="tok-cm">${m}</span>`;
        if (m.startsWith('[')) return `<span class="tok-sec">${m}</span>`;
        if (m.startsWith('"')) return `<span class="tok-str">${m}</span>`;
        return `<span class="tok-kw">${m}</span>`;
      },
    );
  }
  return esc.replace(
    /(\/\/[^\n]*|"(?:\\.|[^"])*"|\b[a-z_][a-z0-9_]*!|\b(?:use|fn|let|mut|if|else|for|in|return|struct|impl|const|pub|match|as|true|false|Some|None|Ok|Err|Self)\b|\b(?:[A-Z][A-Za-z0-9_]*|f32|f64|u32|u64|usize|i32|bool|str)\b|\b\d+(?:[._]\d+)*(?:f32|u32|usize)?\b)/g,
    (m) => {
      if (m.startsWith('//')) return `<span class="tok-cm">${m}</span>`;
      if (m.startsWith('"')) return `<span class="tok-str">${m}</span>`;
      if (m.endsWith('!')) return `<span class="tok-mac">${m}</span>`;
      if (/^\d/.test(m)) return `<span class="tok-num">${m}</span>`;
      if (/^[A-Z]/.test(m) || /^(?:f32|f64|u32|u64|usize|i32|bool|str)$/.test(m)) {
        return `<span class="tok-ty">${m}</span>`;
      }
      return `<span class="tok-kw">${m}</span>`;
    },
  );
}

const EN_STRINGS = {
  pageTitle: 'Mojing (《墨经》) — Modern GPU-Driven 3D Rendering Engine in Pure Rust',
  navOrigin: 'Story & Logo',
  navCrates: 'Crates',
  navQuickStart: 'Quick Start',
  navGallery: 'Examples',
  navDocs: 'Docs',
  navRoadmap: 'Roadmap',
  navGpujs: 'gpujs (Web SDK) ↗',
  langToggle: '中文',
  langToggleTitle: '切换为简体中文',
  mobileMenuAria: 'Mobile navigation',

  heroBadge: 'v0.1.2 · Pure Rust + wgpu · Metal / Vulkan / DX12 / WebGPU',
  heroTitlePrefix: 'GPU-Driven 3D Rendering Core',
  heroTitleAccent: 'in Pure Rust.',
  heroSub:
    '2,400 years ago, the Mohists decoded light through a pinhole in a darkened room (《墨经》). Today, Mojing rebuilds those optical laws in pure Rust on modern GPUs — Reverse-Z PBR, compute frustum culling, dual-track picking, and deterministic headless rendering.',
  heroCopyBtn: 'Copy',
  heroCopied: 'Copied!',
  heroLearnBtn: 'Read Learning Docs',
  heroDocsBtn: 'API on docs.rs',
  heroCratesBtn: 'crates.io',
  heroTryWebBtn: 'Try Live WebGPU Demo on gpujs.org →',
  heroVideoBadge: 'NATIVE METAL 60 FPS · Rendered by Mojing',
  heroVideoCaption: 'Raw WGSL Hologram + PBR-Hook Wave + Displaced Reverse-Z PCF Soft Shadows',

  stat1Val: '3 Pure Crates',
  stat1Lbl: 'mojing · mojing-core · mojing-native',
  stat2Val: '52 + 7 Tests',
  stat2Lbl: 'Unit + Metal Headless Golden Baselines',
  stat3Val: '6 Examples',
  stat3Lbl: 'Runnable native demos & headless PNG export',
  stat4Val: '100k+ Instances',
  stat4Lbl: 'GPU compute frustum culling + indirect draw',

  originEyebrow: 'THE STORY OF MOJING (《墨经》)',
  originTitle: 'A 2,400-Year Dialogue Between Ancient Optics and Modern GPUs',
  originStoryLead:
    'In the 4th century BCE, inside a pitch-black wooden chamber, Mozi and his disciples carved a single pinhole ("Duan") into the southern wall. Sunlight streamed through and projected an inverted world onto the northern wall — humanity’s earliest systematic proof of rectilinear light propagation. Mo (墨) honors the Mohist spirit of empirical rigor and the deep obsidian backdrop of light; Jing (经) stands for both woven structural order and timeless physical laws of optics.',
  originReadMore: 'Read the full story & emblem philosophy →',
  o1Quote: '“景到，在午有端，与景长，说在端。”',
  o1Title: 'Pinhole Projection → Reverse-Z Camera',
  o1Desc:
    'Rectilinear light rays passing through an aperture inspire our Right-Handed Y-up pinhole camera and Reverse-Z [1, 0] Depth32Float precision across 0.05–50,000+ unit scenes.',
  o2Quote: '“景二，说在重。”',
  o2Title: 'Umbra & Penumbra → PCF Soft Shadows',
  o2Desc:
    'Multi-source shadow boundaries translate into texel-snapped Reverse-Z directional shadow maps with rotated Poisson PCF filtering and synchronized displaced-geometry shadows.',
  o3Quote: '“鉴位，量一小而易，一大而缶。”',
  o3Title: 'Curved Mirror Optics → PBR & Compute IBL',
  o3Desc:
    'Planar and curved bronze mirror reflectance guides our Cook-Torrance GGX BRDF, GPU Compute HDR IBL prefiltering, 6-level Karis Bloom, and ACES / AgX tone mapping.',
  o4Quote: '“光之人，煦若射。”',
  o4Title: 'Ray Reasoning → SAH BVH & GPU Culling',
  o4Desc:
    'Treating light as geometric rays powers our 8-bin SAH CPU BVH (< 0.5 ms on 50k triangles), O(1) Rgba32Uint GPU ID-buffer picking, and compute frustum culling.',

  logoEyebrow: 'EMBLEM PHILOSOPHY · PINHOLE RAY-M',
  logoTitle: 'Every Geometry in the Mojing Logo Tells the Pinhole Story',
  logoDesc:
    'Designed on an obsidian badge matching the mojing-org ecosystem, the Pinhole Ray-M emblem distills《墨经》’s optical experiment into three crisp geometric layers that stay razor-sharp even at 16×16 pixels.',
  logoP1Title: 'Dark-Room Walls (Letter M)',
  logoP1Desc:
    'Twin molten-copper pillars form the architectural walls of the Mohist camera obscura and anchor the bold initial M.',
  logoP2Title: 'Pinhole Aperture (“端”)',
  logoP2Desc:
    'Converging golden rays meet at the luminous white focal point in the center — the exact optical aperture described in Jing Xia.',
  logoP3Title: 'Refracted Optical Core',
  logoP3Desc:
    'The cool cyan diamond below symbolizes the inverted projection and modern GPU compute precision inside the core.',

  cratesEyebrow: 'WORKSPACE ARCHITECTURE',
  cratesTitle: 'Modular Rust Crates. Zero Unwanted Dependencies.',
  cratesSub:
    'Consume the unified facade crate or link individual layers. Core crates stay 100% platform-agnostic and compile identically for native GPUs and WebAssembly.',
  c1Tag: 'FACADE CRATE · default = []',
  c1Title: 'mojing',
  c1Desc:
    'Unified top-level entry point. Re-exports mojing-core by default with zero windowing overhead; opt into features = ["native"] for offscreen rendering and Golden Image helpers.',
  c2Tag: 'CORE ENGINE · Native + wasm32',
  c2Title: 'mojing-core',
  c2Desc:
    'Pure Rust + wgpu engine: flat SlotMap scene graph, 48B VertexPbr Mega-Buffer, PBR/IBL/glTF 2.0, 5-pass HDR Render Graph, GPU culling, SAH BVH, and compile-time WGSL minifier.',
  c3Tag: 'NATIVE HOST · Metal / Vulkan / DX12',
  c3Title: 'mojing-native',
  c3Desc:
    'Deterministic HeadlessRenderer with 256-byte row-aligned RGBA8 readback and Golden Image regression harness. Interactive winit desktop demos stay isolated in examples/.',

  codeEyebrow: 'RUST QUICK START',
  codeTitle: 'Ergonomic Rust. Deterministic Pixels.',
  codeSub:
    'Add mojing from crates.io and start rendering PBR scenes, 100k GPU-culled instances, or automated headless PNG frames in minutes.',
  tabCargo: 'Cargo.toml',
  tabHeadless: 'Headless PBR',
  tabInstancing: '100k Instancing',
  tabPicking: 'Dual Picking',

  galleryEyebrow: 'RUNNABLE NATIVE EXAMPLES & 60 FPS SHOWCASE',
  galleryTitle: 'Real Metal-Rendered Animations & Downloadable Rust Examples',
  gallerySub:
    'Every animation below is rendered frame-by-frame by mojing-native HeadlessRenderer at 60 FPS. Inspect the verified Rust source right here, download the .rs file, or run it locally with one cargo command.',
  exViewCode: 'View Source',
  exDownload: 'Download .rs',
  exCopyCmd: 'Copy cmd',
  exLiveWeb: 'Live WebGPU →',
  exVideoTag: '60 FPS Native Render',

  g1Title: 'Custom WGSL Hologram & PBR-Hook Wave',
  g1Desc: 'Raw WGSL Fresnel hologram alongside a PBR vertex-hook wave casting synchronized displaced PCF soft shadows.',
  g2Title: '5×5 Cook-Torrance PBR & Compute HDR IBL',
  g2Desc: '25 metallic-roughness spheres sharing 1 cached RenderPipeline under GPU-prefiltered HDR environment lighting.',
  g3Title: '100k GPU Compute Frustum Culling Wave',
  g3Desc: 'Compact 48-byte TRS transforms culled by compute shaders into a single draw_indexed_indirect submission.',
  g4Title: 'Reverse-Z PCF Soft Shadows, Bloom & ACES/AgX',
  g4Desc: '5-pass Rgba16Float HDR Render Graph with orbiting emissive orbs, 4× MSAA, and 6-level Karis Bloom.',
  g5Title: 'Pure Headless Offscreen PNG Export',
  g5Desc: 'Zero-window CLI renderer for CI visual regression, server-side rendering, and automated synthetic datasets.',
  g6Title: 'Reverse-Z Hierarchy & Desktop Swapchain',
  g6Desc: 'Minimal winit + wgpu desktop host with parent-child transforms across 0.05–50,000 Reverse-Z depth range.',

  modalClose: 'Close',

  ecoEyebrow: 'WEB ECOSYSTEM',
  ecoTitle: 'Targeting the Browser? Meet gpujs — Powered by Mojing.',
  ecoDesc:
    'gpujs (@gpujs-org/core) compiles mojing-core to WebAssembly (328.3 KB Brotli) with a zero-dependency TypeScript SDK, an isolated 24 KB lazy WebGL2 mobile fallback, interactive WebGPU Playground, and 60 bilingual docs pages.',
  ecoBtnSite: 'Explore gpujs.org →',
  ecoBtnPlay: 'Launch Live Playground',
  ecoBtnDocs: 'Read Mojing Docs',

  roadEyebrow: 'ROADMAP',
  roadTitle: 'Built as an Independent Rust Graphics Foundation',
  r1Badge: 'v0.1.0 · Foundation',
  r1Title: 'Core GPU-Driven Engine',
  r1Desc: 'Reverse-Z PBR, Compute IBL, glTF 2.0, 100k GPU culling, 5-pass HDR Render Graph, SAH BVH + GPU picking, custom WGSL, and HeadlessRenderer.',
  r2Badge: 'v0.1.2 · Latest Release',
  r2Title: 'Rust DX, RenderTarget & Window Host',
  r2Desc: 'Builder-style Rust scene API, pure-Rust OrbitController, offscreen RenderTarget for egui/iced embedding, optional window feature, and interactive docs.',
  r3Badge: 'v0.2.0 · Horizon',
  r3Title: 'Compute API, 3DGS & Point Clouds',
  r3Desc: 'First-class StorageBuffer & ComputePass with zero-copy InstancedPool interop, native 3D Gaussian Splatting (GPU Radix Sort), and million-point clouds.',
  r4Badge: 'v0.3.0+ · Scale',
  r4Title: 'glTF Skinning, CSM & Hi-Z Occlusion',
  r4Desc: 'GPU skeletal animation, KTX2 compressed textures, 4-cascade Reverse-Z shadows, Hi-Z depth pyramid occlusion culling, GTAO, and CAD clipping planes.',

  footerTagline: 'Modern GPU-Driven 3D Rendering Core in Pure Rust',
  footerLicense: 'Dual-licensed under MIT OR Apache-2.0 · Created by',
} as const;

export type SiteI18nKey = keyof typeof EN_STRINGS;

const ZH_STRINGS: Record<SiteI18nKey, string> = {
  pageTitle: 'Mojing（《墨经》）— 纯 Rust + wgpu 现代 GPU-Driven 3D 渲染引擎',
  navOrigin: '墨经故事',
  navCrates: 'Crate 架构',
  navQuickStart: '快速上手',
  navGallery: '示例展厅',
  navDocs: '学习文档',
  navRoadmap: '路线图',
  navGpujs: 'gpujs（Web SDK）↗',
  langToggle: 'EN',
  langToggleTitle: 'Switch to English',
  mobileMenuAria: '移动端导航',

  heroBadge: 'v0.1.2 · 纯 Rust + wgpu · Metal / Vulkan / DX12 / WebGPU',
  heroTitlePrefix: '纯 Rust 打造的现代',
  heroTitleAccent: 'GPU-Driven 3D 渲染内核',
  heroSub:
    '两千四百年前，墨家在暗室小孔中读懂了光；今天，Mojing 用纯 Rust 在现代 GPU 上重建光影法则 —— Reverse-Z PBR、GPU Compute 视锥剔除、双轨拾取与像素级无头渲染，原生与 WebGPU 双端同构。',
  heroCopyBtn: '复制',
  heroCopied: '已复制!',
  heroLearnBtn: '阅读学习文档',
  heroDocsBtn: 'docs.rs API',
  heroCratesBtn: 'crates.io',
  heroTryWebBtn: '前往 gpujs.org 在线体验 WebGPU 演示台 →',
  heroVideoBadge: '原生 METAL 60 FPS 实录 · Mojing 逐帧渲染',
  heroVideoCaption: 'Raw WGSL 菲涅尔全息球 + PBR-Hook 金属波浪 + 同步形变软阴影',

  stat1Val: '3 个纯库 Crate',
  stat1Lbl: 'mojing · mojing-core · mojing-native',
  stat2Val: '52 + 7 项测试',
  stat2Lbl: '核心单测 + Metal 无头 Golden 像素基准',
  stat3Val: '6 个原生示例',
  stat3Lbl: '一键 cargo run 桌面窗口与无头出图',
  stat4Val: '10 万+ 实例',
  stat4Lbl: 'GPU Compute 视锥剔除 + 间接绘制',

  originEyebrow: '《墨经》名字的由来与故事',
  originTitle: '跨越两千四百年的光影之约',
  originStoryLead:
    '公元前 4 世纪的战国时期，墨子与弟子在一间四壁漆黑的木屋南墙凿出一枚小孔（“端”）。阳光穿过微孔，在北墙映出天地倒影——人类历史上第一次以严谨实证写下“光沿直线传播”与“小孔成像”。“墨”既致敬墨家格物实证、尚工求精的工程师精神，也寓意承托万千光影的深邃暗场；“经”既是织布之经线（有序连续的数据驱动架构），也是永恒不变的物理光学法则。',
  originReadMore: '阅读完整《墨经》故事与徽标寓意 →',
  o1Quote: '“景到，在午有端，与景长，说在端。”',
  o1Title: '小孔成像 → Reverse-Z 针孔相机',
  o1Desc:
    '光沿直线穿过针孔投影的原理，映射为引擎的右手 Y-up 透视相机与 Reverse-Z [1, 0] 浮点深度精度，在 0.05–50,000 超大纵深下彻底消灭 Z-Fighting。',
  o2Quote: '“景二，说在重。”',
  o2Title: '本影与半影 → 纹素吸附 PCF 软阴影',
  o2Desc:
    '对阴影明暗过渡与重影边界的洞察，落地为纹素吸附 Reverse-Z 方向光阴影贴图、旋转 Poisson PCF 软滤波，以及与形变顶点同步的实时阴影。',
  o3Quote: '“鉴位，量一小而易，一大而缶。”',
  o3Title: '鉴镜反射 → Cook-Torrance PBR 与 IBL',
  o3Desc:
    '平面镜与凹凸面镜的物理反射规律，化身为基于物理的 Cook-Torrance GGX 材质、全 GPU Compute HDR IBL 预滤波、6 级 Karis Bloom 与 ACES/AgX 色调映射。',
  o4Quote: '“光之人，煦若射。”',
  o4Title: '光线几何推演 → SAH BVH 与 GPU 剔除',
  o4Desc:
    '将光线抽象为可计算几何射线的思想，驱动着 8-bin SAH CPU BVH（5 万面 < 0.5 ms）、O(1) Rgba32Uint GPU ID 拾取与 Compute 视锥剔除。',

  logoEyebrow: '徽标设计理念 · 小孔光束 M',
  logoTitle: '每一道几何切面，都是《墨经》小孔光路的凝练',
  logoDesc:
    'Mojing 徽标沿用 mojing-org 家族同源的深空黑曜石圆角底板，将两千年前的小孔成像实验浓缩为三层极简高对比几何结构，即使缩至 16×16 像素依然锐利如刃。',
  logoP1Title: '暗室之壁（几何 M）',
  logoP1Desc: '左右两根熔铜琥珀金立柱宛如墨家光学暗室的屏壁，同时撑起硬朗对称的首字母 M 骨架。',
  logoP2Title: '午端光孔（“端”）',
  logoP2Desc: '两束高能金光在正中交汇于一枚微光白点——正是《墨经·经下》所述的“午端”小孔焦点。',
  logoP3Title: '光学棱核（折射倒影）',
  logoP3Desc: '焦点下方折射出的电光青色菱形，象征小孔倒影成像与现代 GPU 精确计算内核。',

  cratesEyebrow: '工作区 CRATE 架构',
  cratesTitle: '纯粹模块化 Rust 引擎，拒绝多余依赖',
  cratesSub:
    '既可通过顶层伞包一行接入，也可按需链接独立内核。核心层 100% 平台无关，一套代码同时编译至桌面原生 GPU 与 WebAssembly。',
  c1Tag: '顶层统一伞包 · default = []',
  c1Title: 'mojing',
  c1Desc:
    '面向 Rust 开发者的统一入口：默认仅重导出零窗口依赖的 mojing-core；按需开启 features = ["native"] 即可解锁无头离屏渲染与视觉回归工具。',
  c2Tag: '平台无关核心 · Native + wasm32',
  c2Title: 'mojing-core',
  c2Desc:
    '纯 Rust + wgpu 渲染核：扁平 SlotMap 场景图、48B Mega-Buffer、PBR/IBL/glTF 2.0、5-Pass HDR 帧图、GPU 剔除、SAH BVH 与编译期 WGSL 压缩器。',
  c3Tag: '原生离屏宿主 · Metal / Vulkan / DX12',
  c3Title: 'mojing-native',
  c3Desc:
    '提供确定性 HeadlessRenderer（自动处理 256B 行对齐 RGBA8 回读）与 Golden Image 像素比对框架；交互式 winit 演示隔离在 examples/ 中，不污染库依赖。',

  codeEyebrow: 'RUST 快速上手',
  codeTitle: '优雅的 Rust 接口，像素级确定性输出',
  codeSub:
    '直接从 crates.io 引入 mojing，几分钟即可运行原生 PBR 渲染、10 万级 GPU 剔除实例化或自动化无头 PNG 批量出图。',
  tabCargo: 'Cargo.toml',
  tabHeadless: '无头 PBR 渲染',
  tabInstancing: '10 万实例化',
  tabPicking: '双轨拾取',

  galleryEyebrow: '可运行原生示例与 60 FPS 实录展厅',
  galleryTitle: 'Mojing 逐帧实录动画 · 在线看源码 · 一键下载本地编译',
  gallerySub:
    '以下每一段流畅动画均由 mojing-native HeadlessRenderer 在原生 GPU 逐帧离屏渲染而成。点击即可在线阅读完整 Rust 源码、下载 .rs 文件或复制一条 cargo 命令本地编译运行。',
  exViewCode: '查看源码',
  exDownload: '下载 .rs',
  exCopyCmd: '复制命令',
  exLiveWeb: '浏览器试玩 →',
  exVideoTag: '60 FPS 原生实录',

  g1Title: 'Raw WGSL 全息球与 PBR-Hook 形变波浪',
  g1Desc: '菲涅尔发光全息球与 PBR 顶点钩子波浪同屏运行，波浪实时形变同步投射软阴影。',
  g2Title: '5×5 Cook-Torrance PBR 与 Compute HDR IBL',
  g2Desc: '25 颗金属度/粗糙度球体在 GPU 预滤波环境光下仅复用 1 个缓存 RenderPipeline。',
  g3Title: '10 万动态立方体 GPU Compute 视锥剔除',
  g3Desc: '48 字节紧凑 TRS 变换经 Compute 视锥剔除后由单次 draw_indexed_indirect 完成绘制。',
  g4Title: 'Reverse-Z PCF 软阴影、Bloom 与 ACES/AgX',
  g4Desc: '5-Pass Rgba16Float HDR 帧图，双发光球环绕投射动态软阴影、4× MSAA 与 6 级 Bloom。',
  g5Title: '纯无头离屏高清 PNG 批量渲染',
  g5Desc: '无需桌面窗口的 CLI 无头渲染示例，适用于 CI 视觉回归、服务端出图与合成数据集。',
  g6Title: 'Reverse-Z 层级场景与原生桌面窗口',
  g6Desc: '极简 winit + wgpu 桌面宿主示例，展示 0.05–50,000 大纵深下的父子层级变换。',

  modalClose: '关闭',

  ecoEyebrow: 'WEB 生态联动',
  ecoTitle: '面向浏览器与前端团队？体验由 Mojing 驱动的 gpujs。',
  ecoDesc:
    'gpujs（@gpujs-org/core）将 mojing-core 编译为 328.3 KB Brotli WebAssembly，配套零依赖 TypeScript SDK、24 KB 物理隔离懒加载 WebGL2 移动兼容后端、在线 WebGPU 演示台与 60 页中英文全流程文档。',
  ecoBtnSite: '访问 gpujs.org →',
  ecoBtnPlay: '打开在线演示台',
  ecoBtnDocs: '阅读中文学习文档',

  roadEyebrow: '演进路线图',
  roadTitle: '打造独立、长期演进的 Rust 现代图形底座',
  r1Badge: 'v0.1.0 · 奠基版',
  r1Title: 'GPU-Driven 核心引擎闭环',
  r1Desc: 'Reverse-Z PBR、Compute IBL、glTF 2.0、10 万级 GPU 剔除、5-Pass HDR 帧图、SAH BVH + GPU 拾取、自定义 WGSL 与无头渲染器。',
  r2Badge: 'v0.1.2 · 最新正式版',
  r2Title: 'Rust 开发体验、离屏目标与系统学习文档',
  r2Desc: 'Builder 风格 Rust 场景 API、纯 Rust OrbitController、支持 egui/iced 嵌入的 RenderTarget、可选 window 特性与完整双语学习文档站。',
  r3Badge: 'v0.2.0 · 核心跃迁',
  r3Title: '一等公民 Compute API、3DGS 与点云',
  r3Desc: '开放 StorageBuffer 与 ComputePass（与 InstancedPool 零拷贝互通）、原生 GPU Radix Sort 3DGS 高斯泼溅与百万级点云渲染。',
  r4Badge: 'v0.3.0+ · 大场景纵深',
  r4Title: 'glTF 骨骼动画、CSM 阴影与 Hi-Z 遮挡',
  r4Desc: 'GPU 蒙皮动画、KTX2 压缩纹理、4 级 Reverse-Z 级联阴影、Hi-Z 深度金字塔遮挡剔除、GTAO 与 CAD 剖切面。',

  footerTagline: '纯 Rust + wgpu 现代 GPU-Driven 3D 渲染内核',
  footerLicense: 'MIT OR Apache-2.0 双协议开源 · 作者',
};

export const STRINGS: Record<SiteLocale, Record<SiteI18nKey, string>> = {
  en: EN_STRINGS,
  zh: ZH_STRINGS,
};

export const CODE_TABS: Record<CodeTabId, string> = {
  cargo: `# Platform-agnostic core (compiles on Native + wasm32-unknown-unknown)
[dependencies]
mojing = "0.1.2"

# Or enable native Metal / Vulkan / DX12 headless rendering & Golden Image utilities
[dependencies]
mojing = { version = "0.1.2", features = ["native"] }

# Or enable the optional winit WindowApp host (implies native)
[dependencies]
mojing = { version = "0.1.2", features = ["window"] }`,

  headless: `use glam::{Vec3, Vec4};
use mojing::geometry::GeometryData;
use mojing::native::{HeadlessRenderer, save_rgba_png};
use mojing::resource::{CullMode, MeshAttachment, PbrMaterialDesc};
use mojing::scene::light::{LightKind, LightRecord};
use mojing::scene::{CameraRecord, Transform};

fn main() -> mojing::MojingResult<()> {
    let mut renderer = HeadlessRenderer::new(1280, 720)?;
    let mut cam = CameraRecord::new_perspective(45f32.to_radians(), 16.0 / 9.0, 0.05, 50_000.0);
    cam.look_at(Vec3::new(0.0, 2.2, 5.5), Vec3::ZERO, Vec3::Y);
    let cam_key = renderer.engine.scene.create_camera(cam);

    let sphere = renderer.engine.create_geometry(&GeometryData::sphere(1.0, 48, 32));
    let gold = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.95, 0.72, 0.28, 1.0),
        metallic: 0.92,
        roughness: 0.18,
        cull_mode: CullMode::Back,
        ..Default::default()
    });
    let node = renderer.engine.scene.create_node(1, 1, true);
    renderer.engine.scene.set_transform(node, Transform::IDENTITY)?;
    renderer.engine.scene.attach_mesh(node, Some(MeshAttachment {
        geometry: sphere, material: gold, cast_shadow: true, receive_shadow: true,
    }))?;
    renderer.engine.scene.lights.insert(LightRecord {
        client_id: 1, enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.55, 0.85, 0.45).normalize(),
            color: Vec3::ONE, intensity: 2.8, cast_shadow: false,
        },
    });

    let rgba = renderer.render_to_rgba8(cam_key, 0.0)?;
    save_rgba_png(std::path::Path::new("frame.png"), 1280, 720, &rgba);
    Ok(())
}`,

  instancing: `use glam::{Quat, Vec3, Vec4};
use mojing::geometry::GeometryData;
use mojing::resource::PbrMaterialDesc;
use mojing::scene::instanced_pool::TransformMode;

// Allocate a 100,000-instance GPU-driven pool (48-byte TRS layout per instance)
let cube = engine.create_geometry(&GeometryData::box_mesh(0.5, 0.5, 0.5));
let mat = engine.create_pbr_material(PbrMaterialDesc {
    base_color: Vec4::ONE, metallic: 0.78, roughness: 0.24, ..Default::default()
});
let pool_key = engine.create_instanced_pool(
    100, cube, mat, 100_000, TransformMode::Trs, true, // GPU Compute frustum culling
);

if let Some(pool) = engine.instanced_pools.get_mut(pool_key) {
    pool.set_active_count(100_000)?;
    for i in 0..100_000 {
        let x = (i % 316) as f32 * 0.9 - 142.0;
        let z = (i / 316) as f32 * 0.9 - 142.0;
        pool.set_trs(i, Vec3::new(x, 0.0, z), Quat::IDENTITY, Vec3::ONE)?;
        pool.set_color(i, [0.95, 0.62, 0.20, 1.0])?;
    }
}`,

  picking: `use mojing::math::Ray;

// Track 1: Synchronous CPU 8-bin SAH BVH raycast (< 0.5 ms on 50k triangles)
let ray = Ray::new(glam::Vec3::new(0.0, 2.0, 6.0), glam::Vec3::new(0.0, -0.3, -1.0).normalize());
let hits = engine.raycast(ray, u32::MAX, f32::INFINITY);
if let Some(first) = hits.first() {
    println!("BVH hit node={} dist={:.3} normal={:?}", first.node_client_id, first.distance, first.world_normal);
}

// Track 2: O(1) GPU Rgba32Uint ID-Buffer picking (independent of instance count)
let gpu_hit = pollster::block_on(engine.pick_pixel_async(640, 360, cam_key, 0.0))?;
if let Some(hit) = gpu_hit {
    println!("GPU hit node={} instance={} world={:?}", hit.node_client_id, hit.instance_id, hit.world_pos);
}`,
};
