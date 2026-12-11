# Mojing Studio — 技术实现方案：资产加载（.glb/.hdr/.urdf）、场景树与双轨拾取

> **适用范围**：`apps/mojing-studio`（独立桌面客户端，`publish = false`，零侵入 `mojing-core` / `mojing-native`）  
> **前置基础**：Mojing `v0.1.2`（`OffscreenTarget`、`OrbitController`、`Engine::load_glb`、`Engine::load_hdr_environment_bytes`、`Engine::pick_pixel_sync_for_target`、`Engine::raycast`）  
> **开发规范**：严格遵循 TDD（Red → Green → Refactor）与双语（EN / 简体中文）全覆盖  
> **交付节奏**：**Phase A**（`.glb`/`.hdr` + 场景树 + 双轨拾取 + 动态 Inspector）→ **Phase B**（URDF 机器人加载器 + `.stl` + 实时关节滑块）

---

## 1. 整体界面布局与模块拆分

在现有 `apps/mojing-studio/src/` 基础上，按职责拆分为清晰模块，单文件控制在 300–450 行以内：

```text
apps/mojing-studio/src/
├── main.rs            # StudioApp 协调器（WindowApp 生命周期、事件分发、渲染调度）
├── bridge.rs          # [已有] Route A EguiWgpuBridge（wgpu 31 零拷贝渲染桥）
├── fonts.rs           # [已有] 跨平台系统 CJK 字体加载器
├── i18n.rs            # [扩展] 新增场景树、拖拽提示、拾取、背景与节点属性双语文案
├── menu.rs            # [扩展] File 新增 Open .glb/.hdr… (⌘O/Ctrl+O) 与 Reset Scene
├── scene_state.rs     # [新增] 客户端场景元数据（节点显示名、选中状态、拾取模式、聚焦计算）
├── asset_loader.rs    # [新增] .glb / .hdr / .urdf 拖拽与文件对话框解析、自动居中和相机取景
├── picking.rs         # [新增] 视口坐标→像素/射线转换、双轨拾取（GPU ID + CPU SAH BVH）
├── urdf/              # [Phase B 新增] 纯 Rust URDF 机器人描述与正运动学模块（零侵入核心库）
│   ├── mod.rs         # URDF 场景导入器（Z-up→Y-up 根变换、Link/Joint 映射到 Engine）
│   ├── parser.rs      # 基于 roxmltree 的 URDF XML 解析（Link/Joint/Origin/Material/Mesh）
│   ├── stl.rs         # 轻量纯 Rust 二进制 & ASCII .stl 网格解析 + 沿 Z 轴圆柱体生成器
│   └── kinematics.rs  # JointState 与正运动学（Revolute/Continuous/Prismatic 局部变换更新）
└── panels/
    ├── mod.rs
    ├── hierarchy.rs   # [新增] 左侧场景树面板（树形展开、显隐眼图标、点击选中、右键聚焦/删除）
    ├── inspector.rs   # [新增] 右侧属性检查器（选中节点 Transform/PBR + URDF 关节滑块 + 全局 HDR/阴影）
    └── viewport.rs    # [新增] 中央 3D 视口（拖拽覆盖层提示、点击拾取、左下角拾取遥测浮层）
```

### 工作区三栏布局
```text
┌─────────────────────────────────────────────────────────────────────────┐
│ [macOS 系统菜单 / Win&Linux 暗黑菜单: File(Open ⌘O / Export ⌘E) | Settings] │
├──────────────────┬───────────────────────────────────┬──────────────────┤
│ Scene Hierarchy  │         Live Mojing 3D            │ Inspector        │
│                  │      (Zero-Copy OffscreenTarget)  │                  │
│ ▾ Root           │                                   │ [Selected Node]  │
│   👁 Hero Sphere  │   • Left Click: Pick Node         │  Name / ID       │
│   👁 Ground       │   • LMB Drag: Orbit               │  Visible [✓]     │
│   ▾ DamagedHelmet│   • RMB Drag: Pan  / Scroll: Zoom │  Transform (TRS) │
│     👁 Helmet_0   │   • F Key: Focus Selected         │   Pos / Rot / Scl│
│                  │   • Drop .glb/.hdr anywhere       │                  │
│ [+ Reset Scene]  │                                   │ [PBR Material]   │
│                  │ [Pick Mode: GPU O(1) | CPU BVH]   │  Color/Metal/Rgh │
│                  │ [Hit: Helmet_0 | dist 3.42m]      │ [Environment/HDR]│
│                  │                                   │  Skybox / Solid  │
│                  │                                   │ [Shadows & Bloom]│
└──────────────────┴───────────────────────────────────┴──────────────────┘
```

---

## 2. 三大核心功能详细技术设计

### 模块一：拖拽与文件对话框加载 `.glb` / `.hdr`（`asset_loader.rs`）

1. **事件捕获（零额外核心依赖）**：
   - 在 `StudioApp::on_window_event` 中拦截 `winit` 原生文件拖拽事件（**在转发给 `egui_winit` 之前**，避免事件被吞）：
     - `WindowEvent::HoveredFile(path)` → 记录 `hovered_file: Option<PathBuf>`，在 3D 视口中央渲染半透明琥珀金高亮拖拽提示框（如“释放以加载 DamagedHelmet.glb”）。
     - `WindowEvent::HoveredFileCancelled` → 清空 `hovered_file`。
     - `WindowEvent::DroppedFile(path)` → 推入 `pending_drops: Vec<PathBuf>`，下一帧在 `update()` 中执行加载。
   - **原生文件打开对话框**（菜单 `File → Open .glb / .hdr…`，快捷键 `⌘O` / `Ctrl+O`）：
     - 在 `apps/mojing-studio/Cargo.toml` 中引入轻量跨平台原生文件选择框 `rfd = "0.15"`（macOS 原生 `NSOpenPanel`、Win32 原生对话框），过滤后缀 `["glb", "hdr"]`。
2. **加载流程与错误处理**：
   - **`.glb` 模型**：
     1. 读取文件字节 `fs::read(&path)`，调用 `engine.load_glb(&bytes)`（复用 `v0.1.2` 高位 `0x8000_0000` 自动 ID 分配器，自动注册全部子节点到 `ClientIdTable`）。
     2. 将 `GltfImportResult.nodes` 中的 `name`（若为空则回退为 `文件名 / Node #id`）写入 `SceneMetadata.names: HashMap<NodeKey, String>`。
     3. 选中导入的 `root_node`，并计算导入子树世界包围球（若无几何体则回退原点），自动调用 `OrbitController::set_target` + 合适观察距离完成**自动对焦取景**。
   - **`.hdr` 环境贴图**：
     1. 读取字节调用 `engine.load_hdr_environment_bytes(&bytes)`（全 GPU Compute 预滤波 Irradiance / Prefilter / BRDF LUT）。
     2. 自动将 `engine.scene.background` 切换为 `BackgroundMode::Skybox { blur, intensity }`，并在右侧 Inspector 中开放 `Background`（`HDR Skybox` / `Solid Dark`）、`Skybox Blur` 与 `Env Intensity` 滑块。
   - **不支持的后缀或损坏文件**：捕获 `MojingError`，在底部状态栏展示友好错误码与文案，绝不崩溃。

---

### 模块二：左侧场景树（Scene Hierarchy，`panels/hierarchy.rs` + `scene_state.rs`）

1. **数据结构设计**：
   - `mojing-core` 的 `Scene` 保持极简（不存字符串名字以节省 WASM 体积），节点显示名由客户端 `SceneMetadata` 维护：
     ```rust
     pub struct SceneMetadata {
         pub names: HashMap<NodeKey, String>,
         pub selected: Option<NodeKey>,
         pub expanded: HashSet<NodeKey>,
     }
     ```
   - 根节点列表动态从 `engine.scene.nodes` 查询所有 `parent.is_none()` 的节点（按 `client_id` 稳定排序，避免 `SlotMap` 遍历顺序抖动）。
2. **交互能力**：
   - **层级折叠/展开**：有子节点的项显示 `▾` / `▸` 箭头，递归渲染 `node.children`。
   - **单节点显隐切换**：每行左侧提供眼睛按钮（`👁` / `○`），直接调用 `engine.scene.set_visible(key, !visible)`。
   - **双向选中高亮**：点击树节点立即设置 `selected = Some(key)`；反过来在 3D 视口点中物体时，自动展开其所有祖先节点并高亮滚动到该项。
   - **快捷键与快捷操作**：
     - 选中节点后按 **`F` 键**（当 `!egui_ctx.wants_keyboard_input()`）：平滑将 `OrbitController` 对焦到选中节点的世界坐标位置；
     - 顶部提供 **`Reset Scene`** 按钮恢复默认展示场景。
3. **动态 Inspector 联动（`panels/inspector.rs`）**：
   - 当选中任意节点时，右侧 Inspector 自动切换为**选中节点属性**：
     - **Transform**：`Position (X/Y/Z)`、`Rotation (Pitch/Yaw/Roll 度)`、`Scale (X/Y/Z)` 实时拖拽数值（`DragValue`），修改后立即调用 `engine.scene.set_transform(key, new_trs)`；
     - **Material**：若该节点挂载了 `MeshAttachment` 且材质为 `MaterialRecord::Pbr`，直接读取其真实 `PbrMaterialDesc` 供实时编辑并调用 `engine.update_pbr_material`（不再写死只改默认金球！）。

---

### 模块三：视口双轨拾取选中（`picking.rs` + `panels/viewport.rs`）

1. **点击 vs 拖拽区分（避免旋转镜头误触拾取）**：
   - 在 `egui::Image` 的 `response` 上监听 `response.clicked_by(egui::PointerButton::Primary)`（`egui` 内置拖拽阈值判断，只有短按无拖拽才触发 `clicked_by`！）。
2. **精确的视口局部物理像素坐标映射**：
   ```text
   local_pt = pointer_pos - viewport_rect.min
   px = (local_pt.x / viewport_rect.width()  * target.width()  as f32).clamp(0, target.width()  - 1)
   py = (local_pt.y / viewport_rect.height() * target.height() as f32).clamp(0, target.height() - 1)
   ```
   - 归一化比例映射可彻底免疫 `ResizeHysteresis` 延迟期间 `viewport_rect` 与 `OffscreenTarget` 像素尺寸微小差异导致的拾取偏移！
3. **双轨拾取模式切换（视口左上角或右侧面板切换）**：
   - **Track 1 — GPU `O(1)` ID-Buffer（默认）**：
     - 调用 `engine.pick_pixel_sync_for_target(target, cam_key, px, py, elapsed)`；
     - 命中 `GpuPickHit { client_id, instance_id, world_position, depth }` 后，通过 `engine.id_table.nodes.get(&client_id)` 反查 `NodeKey`，设置 `selected = Some(node_key)` 并记录拾取耗时（ms）与世界坐标。
   - **Track 2 — CPU 8-Bin SAH BVH Raycast**：
     - 通过 `screen_point_to_ray(cam, u, v)`（纯数学函数，严格遵循右手 Y-up + 透视/正交相机）生成 `Ray`；
     - 调用 `engine.raycast(ray, RaycastOptions::default())`，取最近命中 `RaycastHit`，设置 `selected = Some(hit.node_key)` 并显示精确击中距离与世界空间表面法线 `world_normal`！
   - **点击空白背景**：清空选中（`selected = None`）。

---

### 模块四（Phase B）：URDF 机器人加载器与实时关节控制（`urdf/`）

1. **坐标系转换（ROS 右手 Z-up → Mojing 右手 Y-up）**：
   - 导入 URDF 时创建一个顶层包装节点 `urdf_root`，赋予固定旋转 **`Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)`**（绕 X 轴 `-90°`，将 `+Z` 映射至 `+Y` 且严格保持右手性）。
   - 子树内所有 `<link>`、`<joint>` 的 `origin (xyz, rpy)` 与 `axis` 均原样保留 URDF 原始数值，无需手工换轴。
2. **URDF XML 解析（`urdf/parser.rs`）**：
   - 使用零 C 依赖、极轻量的纯 Rust `roxmltree = "0.20"` 解析：
     - `<robot name="...">`、全局 `<material>` 定义（RGBA 颜色）；
     - `<link>` 下的所有 `<visual>`（支持 `<origin>`、`<geometry>` 中的 `<box>` / `<sphere>` / `<cylinder>` / `<mesh filename="..." scale="..."/>` 与局部 `<material>`）；
     - `<joint>`（`fixed` / `revolute` / `continuous` / `prismatic`、`parent`、`child`、`origin`、`axis`、`limit lower/upper`）。
   - 自动拓扑校验：找到唯一根 `<link>`（无入边），检测环路与缺失父连杆并返回结构化 `MojingError::AssetDecodeError`。
3. **网格加载与 `package://` 路径解析（`urdf/stl.rs` & `urdf/mod.rs`）**：
   - **路径解析顺序**：
     1. `package://<pkg_name>/<rel_path>`：从 `.urdf` 所在目录逐级向上搜索，匹配同名目录 `<pkg_name>/<rel_path>` 或含 `package.xml` 的包目录（后续支持在 Settings 中配置额外 ROS 包搜索目录）；
     2. 相对路径：基于 `.urdf` 所在目录拼接；
     3. 绝对路径 / `file://`：直接读取。
   - **网格解码**：
     - 内置几何体：`<box>` → `GeometryData::box_mesh`、`<sphere>` → `GeometryData::sphere`、`<cylinder radius length>` → 自研沿 **Z 轴** 居中拉伸的程序化圆柱体 `cylinder_z_mesh`；
     - **`.stl`（二进制 & ASCII）**：纯 Rust 轻量解析器（~100 行，自动识别 80B 头 + 三角形数判断二进制 vs `solid` 文本，自动计算面法线并生成 `GeometryData::from_attributes`）；
     - **`.glb`**：直接复用 `engine.load_glb(&bytes)` 并挂载至对应 visual 节点；
     - 暂不支持的后缀（如 `.dae` / `.obj`）输出清晰警告占位框而非中断整机加载（Phase C 再按需补 `.obj` / `.dae`）。
4. **正运动学（FK）与右侧「Joint Controls」面板（`urdf/kinematics.rs`）**：
   - 为每个可动关节保存 `JointRuntime { name, kind, node_key, origin_pos, origin_rot, axis, lower, upper, value }`；
   - 拖动滑块修改 `value` 时实时计算局部变换：
     - `Revolute` / `Continuous`：`rot = origin_rot * Quat::from_axis_angle(axis, value)`
     - `Prismatic`：`pos = origin_pos + origin_rot * (axis * value)`
   - 直接调用 `engine.scene.set_transform(joint.node_key, ...)`，Mojing 场景图自动传播整机世界矩阵、软阴影与双轨拾取；
   - 右侧 Inspector 自动出现 **Joint Controls（关节控制）** 折叠区（所有可动关节滑块 + 弧度/米数值显示 + **Reset Pose 一键归零**）。
5. **未来演进边界**：
   - 前期先在 `apps/mojing-studio/src/urdf/` 中打磨验证，成熟后可直接抽成独立 opt-in 工作区 crate **`mojing-urdf`** 发布至 crates.io，保持 `mojing-core` 永远轻量。

---

## 3. 依赖变更与架构守则

| 改动项 | 位置 | 对 `mojing-core` / `mojing-native` 影响 |
| :--- | :--- | :--- |
| 新增 `rfd = "0.15"`（Phase A） | 仅 `apps/mojing-studio/Cargo.toml` | **0 影响**（不进入 crates.io、不进入 wasm32） |
| 新增 `roxmltree = "0.20"`（Phase B） | 仅 `apps/mojing-studio/Cargo.toml` | **0 影响**（零 C 依赖，后期可独立抽为 `mojing-urdf`） |
| 场景树 / 拾取 / 拖拽 / URDF 逻辑 | 仅 `apps/mojing-studio/src/` | **0 影响**（全部复用 `v0.1.2` 已发布 API） |

---

## 4. TDD 单元测试规划（严格先 Red 后 Green）

1. **`picking.rs` 纯数学单测**：
   - `viewport_local_to_target_pixel_maps_corners_and_clamps`（含比例缩放与边界钳制）
   - `screen_point_to_ray_center_matches_camera_forward`（右手 Y-up 中心射线沿 `-Z`）
   - `screen_point_to_ray_corners_respect_fov_and_aspect`
2. **`scene_state.rs` 状态与层级单测**：
   - `scene_metadata_fallback_name_and_ancestry_expansion`
   - `sorted_root_nodes_is_deterministic_by_client_id`
3. **`asset_loader.rs` 后缀识别与错误路径单测**：
   - `classify_asset_path_handles_glb_hdr_urdf_and_unsupported`（大小写不敏感 `.GLB` / `.HDR` / `.URDF`）
4. **`urdf/` 单测（Phase B）**：
   - `parse_urdf_minimal_two_link_revolute_robot`（验证 link/joint/origin/limit/material 解析）
   - `parse_urdf_detects_cycle_or_missing_parent`
   - `resolve_package_uri_walks_ancestor_directories`
   - `parse_binary_and_ascii_stl_triangles`
   - `cylinder_z_mesh_bounds_match_radius_and_length`
   - `joint_fk_revolute_and_prismatic_transforms`
5. **`i18n.rs` 双语完整度单测**：
   - 断言所有新增场景树/拾取/拖拽/环境光/URDF 关节中英文文案均非空。

---

## 5. 分步实施顺序

### Phase A：`.glb` / `.hdr` + 场景树 + 双轨拾取 + 动态 Inspector
1. **Step A1**：新建 `scene_state.rs`、`picking.rs`、`asset_loader.rs`（含 Red → Green 单测）
2. **Step A2**：扩展 `i18n.rs` 与 `menu.rs`（`Open .glb/.hdr/.urdf… ⌘O`、`Reset Scene` 及全部中英文文案）
3. **Step A3**：拆分 `panels/{hierarchy,inspector,viewport}.rs` 并接入 `main.rs`（拖拽事件、文件对话框、双向选中、`F` 键对焦、双轨拾取遥测）
4. **Step A4**：全量测试验证（`cargo test -p mojing-studio`、`cargo check -p mojing-studio`、`cargo fmt --check`）

### Phase B：URDF 机器人加载器 + `.stl` + 实时关节滑块
5. **Step B1**：实现 `urdf/{parser,stl,kinematics}.rs`（纯 Rust `roxmltree` + 二进制/ASCII STL + 沿 Z 轴圆柱体 + FK 单测 Red → Green）
6. **Step B2**：实现 `urdf/mod.rs` 导入器并接入 `asset_loader.rs` 与 `panels/inspector.rs`（Joint Controls 面板 + Reset Pose）
7. **Step B3**：内置一个最小可验证示例 URDF 测试用例，跑通全量测试与本地实机拖拽验证
