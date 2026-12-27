use crate::{
    core_3d::Opaque3d,
    skybox::{SkyboxBindGroup, SkyboxPipelineId},
};
use bevy_camera::{MainPassResolutionOverride, Viewport};
use bevy_ecs::prelude::*;
use bevy_log::error;
#[cfg(feature = "trace")]
use bevy_log::info_span;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_phase::{SortedRenderPhase, ViewBinnedRenderPhases, ViewSortedRenderPhases},
    render_resource::{PipelineCache, RenderPassDescriptor, StoreOp},
    renderer::{RenderContext, ViewQuery},
    view::{ExtractedView, ViewDepthStencilTexture, ViewTarget, ViewUniformOffset},
};

use super::{AlphaMask3d, Transparent3d};
use crate::oit::OrderIndependentTransparencySettings;

/// Allows adjacent opaque and sorted transparent draws to share an MSAA render
/// pass. Insert in the render world only if nothing uses the intermediate color
/// or changes pass state between these systems. The per-view predicate must be
/// stable during the main pass and reject transmission, atmosphere and custom
/// effects that need the separate passes. Absent by default.
#[derive(Resource)]
pub struct JoinMsaaPasses(pub fn(&World, Entity) -> bool);

fn eligible_for_join(multisampled: bool, full_view: bool, oit: bool, adjacent: bool) -> bool {
    multisampled && full_view && !oit && adjacent
}

// Both systems consult the same immutable phase lists. The standalone pass
// still runs if the opaque system lacks any of its required view data.
pub(super) fn joined_transparency<'w>(
    world: &'w World,
    entity: Entity,
    view: &ExtractedView,
    camera: &ExtractedCamera,
    target: &ViewTarget,
    resolution: Option<&MainPassResolutionOverride>,
) -> Option<&'w SortedRenderPhase<Transparent3d>> {
    let enabled = world.get_resource::<JoinMsaaPasses>()?;
    if !eligible_for_join(
        target.sampled_main_texture().is_some(),
        camera.viewport.is_none() && resolution.is_none(),
        world
            .get::<OrderIndependentTransparencySettings>(entity)
            .is_some(),
        (enabled.0)(world, entity),
    ) {
        return None;
    }
    let key = &view.retained_view_entity;
    world.get::<ViewUniformOffset>(entity)?;
    world
        .get_resource::<ViewBinnedRenderPhases<Opaque3d>>()?
        .get(key)?;
    world
        .get_resource::<ViewBinnedRenderPhases<AlphaMask3d>>()?
        .get(key)?;
    world
        .get_resource::<ViewSortedRenderPhases<Transparent3d>>()?
        .get(key)
        .filter(|phase| !phase.items.is_empty())
}

#[test]
fn join_requires_adjacent_full_multisampled_views_without_oit() {
    for flags in 0..16 {
        assert_eq!(
            eligible_for_join(
                flags & 1 != 0,
                flags & 2 != 0,
                flags & 4 != 0,
                flags & 8 != 0
            ),
            flags == 0b1011,
        );
    }
}

pub fn main_opaque_pass_3d(
    world: &World,
    view: ViewQuery<(
        &ExtractedCamera,
        &ExtractedView,
        &ViewTarget,
        &ViewDepthStencilTexture,
        Option<&SkyboxPipelineId>,
        Option<&SkyboxBindGroup>,
        &ViewUniformOffset,
        Option<&MainPassResolutionOverride>,
    )>,
    opaque_phases: Res<ViewBinnedRenderPhases<Opaque3d>>,
    alpha_mask_phases: Res<ViewBinnedRenderPhases<AlphaMask3d>>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let view_entity = view.entity();

    let (
        camera,
        extracted_view,
        target,
        depth,
        skybox_pipeline,
        skybox_bind_group,
        view_uniform_offset,
        resolution_override,
    ) = view.into_inner();

    let (Some(opaque_phase), Some(alpha_mask_phase)) = (
        opaque_phases.get(&extracted_view.retained_view_entity),
        alpha_mask_phases.get(&extracted_view.retained_view_entity),
    ) else {
        return;
    };

    #[cfg(feature = "trace")]
    let _main_opaque_pass_3d_span = info_span!("main_opaque_pass_3d").entered();

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let joined = joined_transparency(
        world,
        view_entity,
        extracted_view,
        camera,
        target,
        resolution_override,
    );
    let label = if joined.is_some() {
        "main_color_pass_3d"
    } else {
        "main_opaque_pass_3d"
    };

    let color_attachments = [Some(target.get_color_attachment())];
    let depth_stencil_attachment = Some(depth.get_attachment(StoreOp::Store));

    let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some(label),
        color_attachments: &color_attachments,
        depth_stencil_attachment,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let pass_span = diagnostics.pass_span(&mut render_pass, label);

    if let Some(viewport) =
        Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution_override)
    {
        render_pass.set_camera_viewport(&viewport);
    }

    if !opaque_phase.is_empty() {
        #[cfg(feature = "trace")]
        let _opaque_main_pass_3d_span = info_span!("opaque_main_pass_3d").entered();
        if let Err(err) = opaque_phase.render(&mut render_pass, world, view_entity) {
            error!("Error encountered while rendering the opaque phase {err:?}");
        }
    }

    if !alpha_mask_phase.is_empty() {
        #[cfg(feature = "trace")]
        let _alpha_mask_main_pass_3d_span = info_span!("alpha_mask_main_pass_3d").entered();
        if let Err(err) = alpha_mask_phase.render(&mut render_pass, world, view_entity) {
            error!("Error encountered while rendering the alpha mask phase {err:?}");
        }
    }

    if let (Some(skybox_pipeline), Some(SkyboxBindGroup(skybox_bind_group))) =
        (skybox_pipeline, skybox_bind_group)
        && let Some(pipeline) = pipeline_cache.get_render_pipeline(skybox_pipeline.0)
    {
        render_pass.set_render_pipeline(pipeline);
        render_pass.set_bind_group(
            0,
            &skybox_bind_group.0,
            &[view_uniform_offset.offset, skybox_bind_group.1],
        );
        render_pass.draw(0..3, 0..1);
    }

    // Preserve the draw order, the multisample color and the depth attachment.
    // The only resolve happens after the final blended draw.
    if let Some(phase) = joined
        && let Err(err) = phase.render(&mut render_pass, world, view_entity)
    {
        error!("Error encountered while rendering the transparent phase {err:?}");
    }

    pass_span.end(&mut render_pass);
}
