//! Concise interactive desktop showcase using `mojing_native::window::WindowApp` and `OrbitController`.

use glam::{Quat, Vec3};
use mojing_core::error::MojingResult;
use mojing_core::geometry::GeometryData;
use mojing_core::resource::{CameraKey, NodeKey, PbrMaterialBuilder};
use mojing_core::scene::light::LightBuilder;
use mojing_core::scene::{OrbitController, Transform};
use mojing_native::window::winit::event::MouseButton;
use mojing_native::window::winit::keyboard::KeyCode;
use mojing_native::window::{FrameContext, InitContext, WindowApp, WindowConfig, run_window_app};

struct DesktopDemo {
    camera: Option<CameraKey>,
    root_cube: Option<NodeKey>,
    orbit: OrbitController,
}

impl WindowApp for DesktopDemo {
    fn init(&mut self, ctx: &mut InitContext<'_>) -> MojingResult<()> {
        let aspect = ctx.width as f32 / ctx.height.max(1) as f32;
        self.camera = Some(ctx.engine.spawn_camera_perspective(
            50f32.to_radians(),
            aspect,
            0.05,
            50_000.0,
            Vec3::new(0.0, 2.0, 5.2),
            Vec3::ZERO,
        )?);
        ctx.engine.spawn_light(
            LightBuilder::directional([0.6, 1.0, 0.5])
                .color([1.0, 0.96, 0.9])
                .intensity(3.0),
        )?;
        let box_geo = ctx
            .engine
            .create_geometry(&GeometryData::box_mesh(1.5, 1.5, 1.5));
        let torus_geo = ctx
            .engine
            .create_geometry(&GeometryData::torus(0.45, 0.16, 20, 32));
        let blue = ctx.engine.create_pbr_material(
            PbrMaterialBuilder::new()
                .base_color([0.24, 0.56, 0.96, 1.0])
                .metallic(0.2)
                .roughness(0.35)
                .build(),
        );
        let coral = ctx.engine.create_pbr_material(
            PbrMaterialBuilder::new()
                .base_color([0.98, 0.44, 0.28, 1.0])
                .metallic(0.7)
                .roughness(0.25)
                .build(),
        );
        let root = ctx.engine.spawn_mesh(box_geo, blue, Transform::default())?;
        let child = ctx.engine.spawn_mesh(
            torus_geo,
            coral,
            Transform::from_position(Vec3::new(2.0, 0.4, 0.0)),
        )?;
        ctx.engine.scene.set_parent(child, Some(root))?;
        self.root_cube = Some(root);
        Ok(())
    }

    fn update(&mut self, ctx: &mut FrameContext<'_>) -> MojingResult<Option<CameraKey>> {
        if ctx.input.just_pressed(KeyCode::Escape) {
            ctx.request_exit();
        }
        if ctx.input.is_mouse_button_pressed(MouseButton::Left) {
            let d = ctx.input.drag_delta();
            self.orbit.orbit(-d.x * 0.005, d.y * 0.005);
        }
        let scroll = ctx.input.scroll_delta().y;
        if scroll.abs() > 0.0 {
            self.orbit.zoom(scroll / 32.0);
        }
        self.orbit.update(ctx.dt);
        if let Some(cam_key) = self.camera
            && let Some(cam) = ctx.engine.scene.cameras.get_mut(cam_key)
        {
            cam.set_aspect(ctx.width as f32 / ctx.height.max(1) as f32);
            self.orbit.apply_to_camera(cam);
        }
        if let Some(root) = self.root_cube {
            let t = ctx.elapsed_secs;
            let _ = ctx.engine.scene.set_transform(
                root,
                Transform::default().with_rotation(Quat::from_euler(
                    glam::EulerRot::YXZ,
                    t * 0.6,
                    t * 0.3,
                    0.0,
                )),
            );
        }
        Ok(self.camera)
    }
}

fn main() -> MojingResult<()> {
    let config = WindowConfig {
        title: "Mojing v0.1.2 — Desktop Demo".into(),
        width: 960,
        height: 640,
        ..Default::default()
    };
    run_window_app(
        config,
        DesktopDemo {
            camera: None,
            root_cube: None,
            orbit: OrbitController::from_look_at(Vec3::new(0.0, 2.0, 5.2), Vec3::ZERO),
        },
    )
}
