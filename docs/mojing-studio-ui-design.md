# Mojing Studio — 专业桌面 3D 软件 UI 设计系统规范

> **定位**：对标 Blender / Rerun / Foxglove Studio / Unreal Editor 的现代专业级 3D 渲染与仿真工作台  
> **技术栈**：纯 Rust + `egui 0.37` + `EguiWgpuBridge (wgpu 31)` + `muda`（macOS 原生菜单）  
> **视觉基因**：承袭 Mojing（《墨经》）品牌色系 —— **深空黑曜石暗场 + 熔铜琥珀金 + 电光青**

---

## 1. 设计原则（Design Principles）

1. **视口优先（Viewport First）**：中央 3D 画布始终占据 **≥ 65%** 的屏幕面积，面板紧凑克制，绝不喧宾夺主。
2. **暗色低眩光工作环境**：采用 4 级黑曜石灰度层级区分景深，避免纯黑（`#000000`）与刺眼高对比，保护长时间 3D 调试与仿真观察的视觉舒适度。
3. **高信息密度与可读性平衡**：使用统一的 4px 间距网格、卡片分组（`SectionCard`）与等宽对齐数值（`DragValue`），让复杂参数一目了然。
4. **专业 3D 肌肉记忆**：统一遵循 `X=红 / Y=绿 / Z=蓝` 轴向配色、`F` 键对焦、`⌘O/Ctrl+O` 打开、`⌘,/Ctrl+,` 设置，零学习成本。
5. **跨平台原生感**：macOS 使用系统顶部全局菜单栏（`NSMenu`），Windows/Linux 使用同色系暗黑顶部菜单栏，且全界面 100% 中英文双语即时切换。

---

## 2. Design Tokens（视觉规范变量）

所有视觉常量集中封装于 `apps/mojing-studio/src/theme.rs`，严禁在业务面板中散落硬编码颜色与间距。

### 2.1 色彩体系（Color Palette）

| Token 名称 | Hex / RGBA | 用途说明 |
| :--- | :--- | :--- |
| `BG_CANVAS` | `#070A10` | 最底层窗口/3D 视口底色（墨家暗场） |
| `BG_PANEL` | `#0C111B` | 左右侧边栏、顶部工具条、底部状态栏背景 |
| `BG_CARD` | `#111827` | Inspector 内部折叠卡片 / 设置弹窗背景 |
| `BG_WIDGET` | `#172033` | 输入框、滑块底槽、下拉框默认背景 |
| `BG_WIDGET_HOVER` | `#1E293B` | 控件悬停背景 |
| `BORDER_SUBTLE` | `rgba(255, 255, 255, 0.08)` | 面板分割线、卡片细边框 |
| `BORDER_ACCENT` | `rgba(245, 158, 11, 0.55)` | 焦点边框、当前选中项外框 |
| `TEXT_PRIMARY` | `#E6EDF3` | 主文字、标题、数值 |
| `TEXT_SECONDARY` | `#94A3B8` | 标签文字、次级说明 |
| `TEXT_MUTED` | `#64748B` | 占位符、快捷键提示、禁用态 |
| `ACCENT_AMBER` | `#F59E0B` | **主品牌强调色**：主按钮、选中高亮、滑块填充 |
| `ACCENT_COPPER` | `#EA580C` | 主按钮悬停/按下、品牌渐变尾色 |
| `ACCENT_CYAN` | `#38BDF8` | **科技/仿真辅助色**：GPU 拾取命中、射线法线、URDF 活动关节 |
| `AXIS_X` | `#EF4444` | 3D 变换 X 轴色标（红） |
| `AXIS_Y` | `#22C55E` | 3D 变换 Y 轴色标（绿） |
| `AXIS_Z` | `#3B82F6` | 3D 变换 Z 轴色标（蓝） |
| `STATUS_OK` | `#22C55E` | 成功提示（导出完成、字体就绪） |
| `STATUS_WARN` | `#F59E0B` | 警告提示（降级占位、缺失贴图） |
| `STATUS_ERR` | `#EF4444` | 错误提示（文件解码失败、WGSL 报错） |

### 2.2 排版与尺寸体系（Typography & Spacing）

| 角色 | 字号 | 用途 |
| :--- | :---: | :--- |
| Panel Heading | `14px` SemiBold | 面板主标题、设置弹窗标题 |
| Section Title | `12.5px` SemiBold | Inspector 折叠卡片标题（Transform / PBR / Joints） |
| Body / Label | `12px` Regular | 表单标签、场景树节点名、按钮文字 |
| Micro / Telemetry | `11px` Regular/Mono | 状态栏、FPS 胶囊、坐标遥测、快捷键提示 |

- **间距网格**：基础单位 `4px`（控件内边距 `6px 8px`，行间距 `6px`，卡片内边距 `10px`，面板边缘 `8px`）。
- **圆角规范**：输入框/小按钮 `4px`，主按钮/卡片 `6px`，浮动弹窗/HUD 胶囊 `8px`。
- **数值对齐**：所有 `DragValue`、FPS、距离、关节角度均使用固定精度格式化（如 `0.00`）与等宽对齐，防止拖动滑块时界面抖动。

---

## 3. 五区专业工作台布局（Workbench Shell）

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ ① Top Toolbar (34px)                                                         │
│ [Open ⌘O] [Reset] │ [Orbit | Fly] │ [Pick: GPU O(1) | CPU BVH] │ [Export ⌘E] │
├────────────────────┬────────────────────────────────────┬────────────────────┤
│ ② Scene Outliner   │ ③ Central 3D Viewport              │ ④ Inspector        │
│ (240–280px 可调宽) │ (Zero-Copy OffscreenTarget)        │ (296–320px 可调宽) │
│                    │                                    │                    │
│ [🔍 Filter nodes…] │  ┌──────────────────────────┐      │ [Object|Robot|Env] │
│                    │  │ Metal · 60 FPS · 14 draw │      │                    │
│ ▾ ◇ Root           │  └──────────────────────────┘      │ ┌─ Node ─────────┐ │
│   👁 ▣ Hero Sphere │                                    │ │ Name  [Hero]   │ │
│   👁 ▣ Ground      │                                    │ │ [✓] Visible    │ │
│   ▾ ◇ Panda_Robot  │              3D Scene              │ └────────────────┘ │
│     👁 ⚙ joint_1   │                                    │ ┌─ Transform ────┐ │
│       👁 ● link_1  │                                    │ │ Pos [X][Y][Z]  │ │
│                    │  ┌───────────────────────────────┐ │ │ Rot [X][Y][Z]  │ │
│                    │  │ GPU Hit: link_1 · dist 3.42m  │ │ │ Scl [X][Y][Z]  │ │
│                    │  └───────────────────────────────┘ │ └────────────────┘ │
│                    │                                    │ ┌─ PBR Material ─┐ │
│                    │                                    │ │ Color / Metal  │ │
├────────────────────┴────────────────────────────────────┴────────────────────┤
│ ⑤ Status Bar (24px) · [● Ready]   [Selected: 1]   [F Focus · ⌘O Open · ⌘,]  │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 各区域职责详解

1. **① 顶部快捷工具栏（Top Toolbar, `34px`）**
   - **macOS**：全局系统菜单在屏幕最顶端（`Mojing → Settings… ⌘,`、`File → Open… ⌘O / Export PNG ⌘E`），窗口顶部仅展示极简 `34px` 工具条。
   - **Windows / Linux**：顶部合并暗黑菜单栏 + 工具条，保持垂直空间最大化。
   - **核心快捷控件**：
     - 资产组：`Open…`（`.glb/.hdr/.urdf`）、`Reset`；
     - 交互组：分段切换按钮（Segmented Control）`Orbit / Fly`、`GPU Pick / BVH Pick`；
     - 输出组：`Export PNG`、语言/设置图标按钮。

2. **② 左侧场景大纲（Scene Outliner）**
   - 顶部带清除按钮的实时过滤搜索框（`Filter nodes…`）；
   - 树节点前缀微图标区分类型（`◇` 分组根、`▣` 网格、`⚙` 关节、`☀` 光源）；
   - 当前选中行左侧显示 **2px 琥珀金竖条** + 柔和琥珀底色；
   - 行尾悬停/常驻显示眼睛显隐开关（`👁`），支持点击快速隐藏/显示。

3. **③ 中央 3D 视口（Viewport + Floating Overlays）**
   - 画布四周 **0 内边距**，边缘仅保留 1px `BORDER_SUBTLE` 细线；
   - **左上角性能胶囊**：半透明黑曜石圆角胶囊，显示 `Metal · 60.0 FPS · 14 draws · 1280×720`；
   - **右上角视角快捷条**：`Persp`、`Top`、`Front`、`Right` 一键正交/标准视角切换 + `F` 聚焦按钮；
   - **左下角拾取遥测条**：显示最近一次拾取结果（轨道类型、命中节点名、世界坐标、距离、BVH 法线与耗时）；
   - **拖拽悬停遮罩**：拖入文件经过窗口时，在视口中央覆盖半透明琥珀金边框提示框（`Drop DamagedHelmet.glb to import`）。

4. **④ 右侧属性检查器（Contextual Inspector）**
   - 顶部采用 **3 个分段 Tab** 避免面板无限拉长、滚动条失控：
     - **`Object`（对象）**：选中节点信息 + 红/绿/蓝三色 `Transform (Pos / Rot° / Scale)` 卡片 + 动态 `PBR Material` 卡片；
     - **`Robot`（关节）**：加载 URDF 后自动亮起角标（如 `Robot (7)`），集中展示所有可动关节限位滑块 + 弧度/角度切换 + `Reset Pose`；
     - **`Render`（渲染与环境）**：`HDR Skybox / Solid Dark` 背景、天空盒模糊、环境光强度、方向光软阴影、`4× MSAA`、`ACES / AgX / None`、`Exposure`、`Karis Bloom`。
   - 所有子区块封装为统一的 **`SectionCard`** 组件（带圆角卡片背景、可折叠标题、微边框），视觉层次清晰专业。

5. **⑤ 底部状态栏 & 可折叠日志抽屉（Status Bar `24px` + Console）**
   - 默认单行 `24px` 极窄状态栏：左侧带状态圆点展示最近日志/报错（点击可展开 `160px` 日志历史抽屉），右侧显示选中数与核心快捷键提示。

---

## 4. 可复用基础组件库规划（`src/theme.rs` & `src/widgets.rs`）

为保证后续扩展游戏编辑器、物理仿真面板、时间轴时风格永远统一，先沉淀 5 个高复用 UI 原语：

1. **`apply_mojing_theme(ctx: &egui::Context)`**（`theme.rs`）：一次性配置 `egui::Visuals::dark()` 的全部配色、圆角、间距、选中态、滚动条与字号。
2. **`section_card(ui, id, title, default_open, add_contents)`**（`widgets.rs`）：统一的可折叠深色卡片容器。
3. **`vec3_editor(ui, label, value: &mut Vec3, speed, suffix)`**（`widgets.rs`）：带 `X`(红) / `Y`(绿) / `Z`(蓝) 色块标签的三分量数值行，支持拖拽微调与双击输入。
4. **`segmented_toggle(ui, current: &mut T, options: &[(T, &str)])`**（`widgets.rs`）：专业级分段切换器（用于 `Orbit | Fly`、`GPU | BVH`、`ACES | AgX | None`、`Object | Robot | Render`）。
5. **`viewport_pill(ui, text)`**（`widgets.rs`）：视口悬浮半透明黑曜石信息胶囊。

---

## 5. 快捷键与无障碍交互矩阵

| 快捷键（macOS / Win&Linux） | 动作 | 生效条件 |
| :--- | :--- | :--- |
| `⌘O` / `Ctrl+O` | 打开 `.glb / .hdr / .urdf` 文件对话框 | 全局 |
| `⌘E` / `Ctrl+E` | 导出 `1280×720` 无损 PNG | 全局 |
| `⌘,` / `Ctrl+,` | 打开偏好设置（语言 / 主题 / 路径） | 全局 |
| `F` | 相机平滑对焦到当前选中节点 | 非文本输入态 |
| `H` | 切换当前选中节点显隐 | 非文本输入态 |
| `Esc` | 关闭设置弹窗 / 取消节点选中 | 全局 |
| `LMB Click` | 视口双轨拾取选中 | 3D 视口内 |
| `LMB Drag` / `RMB Drag` / `Scroll` | Orbit 旋转 / Pan 平移 / Zoom 缩放 | 3D 视口内 |

---

## 6. 落地节奏（与功能开发无缝融合）

1. **Step 0（先立视觉底座）**：实现 `src/theme.rs` + `src/widgets.rs`，把现有 `Mojing Studio` 升级到专业黑曜石 + 琥珀金设计系统与五区工作台骨架；
2. **Step 1（Phase A 功能）**：接入 `.glb`/`.hdr` 拖拽与 `⌘O` 打开、左侧 Scene Outliner、双轨拾取遥测胶囊、动态 `Object / Render` Inspector 与底部状态栏；
3. **Step 2（Phase B 功能）**：接入 URDF 机器人加载器、`.stl` + 圆柱体网格与 `Robot` 关节滑块 Tab。
