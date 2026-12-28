//! Optional bounds for receivers of directional shadow cascades.
use bevy_ecs::prelude::*;
use bevy_math::{Mat4, UVec4, Vec4};
use bevy_platform::collections::HashMap;
use bevy_render::view::RetainedViewEntity;

/// Current-frame directional receiver footprints in the render world.
///
/// Hosts opting in must clear and repopulate this resource on every extraction,
/// including frames with no receivers. Include all consumers of a cascade,
/// normal and depth biases, filter taps and blend regions. Omit an entry when
/// this is unknown. The full attachment is still cleared and stored.
/// Scissors do not change the projection, map size, or caster list.
#[derive(Resource, Default)]
pub struct DirectionalShadowScissors {
    regions: HashMap<RetainedViewEntity, (Mat4, Vec4)>,
}

impl DirectionalShadowScissors {
    /// Begin a new extraction while retaining the map's capacity.
    pub fn clear(&mut self) {
        self.regions.clear();
    }

    /// Register an inclusive NDC rectangle (left, bottom, right, top) using
    /// the light and camera entities from the main world.
    pub fn insert(
        &mut self,
        light: Entity,
        camera: Entity,
        cascade: u32,
        clip_from_world: Mat4,
        bounds: Vec4,
    ) {
        let key = RetainedViewEntity::new(light.into(), Some(camera.into()), cascade);
        self.regions.insert(key, (clip_from_world, bounds));
    }

    pub(super) fn rect(
        &self,
        key: RetainedViewEntity,
        clip: Option<Mat4>,
        viewport: UVec4,
    ) -> Option<UVec4> {
        let &(expected, bounds) = self.regions.get(&key)?;
        if clip? != expected
            || !expected.is_finite()
            || !bounds.is_finite()
            || viewport.x != 0
            || viewport.y != 0
            || viewport.z == 0
            || viewport.w == 0
        {
            return None;
        }
        let b = bounds.clamp(Vec4::splat(-1.), Vec4::ONE);
        if b.x >= b.z || b.y >= b.w {
            return None;
        }
        // NDC is y-up, the texture starts at the top left. Round outwards
        // and leave one guard texel even for bounds on exact pixel edges.
        let lo = |v: f32, n: u32| (((v + 1.) * 0.5 * n as f32) as u32).saturating_sub(1);
        let hi = |v: f32, n: u32| {
            (((v + 1.) * 0.5 * n as f32).ceil() as u32)
                .saturating_add(1)
                .min(n)
        };
        let x = lo(b.x, viewport.z);
        let y = lo(-b.w, viewport.w);
        let right = hi(b.z, viewport.z);
        let bottom = hi(-b.y, viewport.w);
        if x >= right
            || y >= bottom
            || (x == 0 && y == 0 && right == viewport.z && bottom == viewport.w)
        {
            return None;
        }
        Some(UVec4::new(x, y, right - x, bottom - y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: UVec4 = UVec4::new(0, 0, 128, 64);
    fn lookup(bounds: Vec4) -> Option<UVec4> {
        let e = Entity::from_raw_u32(5).unwrap();
        let c = Entity::from_raw_u32(6).unwrap();
        let mut maps = DirectionalShadowScissors::default();
        maps.insert(e, c, 2, Mat4::IDENTITY, bounds);
        maps.rect(
            RetainedViewEntity::new(e.into(), Some(c.into()), 2),
            Some(Mat4::IDENTITY),
            SIZE,
        )
    }

    #[test]
    fn outward_rounding_and_top_left_origin() {
        assert_eq!(
            lookup(Vec4::new(-0.5, 0., 0.5, 0.5)),
            Some(UVec4::new(31, 15, 66, 18))
        );
        assert_eq!(
            lookup(Vec4::new(-5., -3., -0.49, 0.49)),
            Some(UVec4::new(0, 15, 34, 49))
        );
        assert_eq!(
            lookup(Vec4::new(0., 0., 1., 1.)),
            Some(UVec4::new(63, 0, 65, 33))
        );
    }

    #[test]
    fn invalid_empty_and_full_regions_keep_normal_rasterization() {
        for b in [
            Vec4::NAN,
            Vec4::ZERO,
            Vec4::new(-1., -1., 1., 1.),
            Vec4::new(0., 1., 1., -1.),
            Vec4::new(2., 2., 3., 3.),
        ] {
            assert_eq!(lookup(b), None);
        }
    }

    #[test]
    fn only_the_matching_camera_light_projection_cascade_and_frame_use_a_region() {
        let a = Entity::from_raw_u32(1).unwrap();
        let b = Entity::from_raw_u32(2).unwrap();
        let c = Entity::from_raw_u32(3).unwrap();
        let mut maps = DirectionalShadowScissors::default();
        maps.insert(a, b, 3, Mat4::IDENTITY, Vec4::new(0., 0., 1., 1.));
        let key = |x: Entity, y: Entity, i| RetainedViewEntity::new(x.into(), Some(y.into()), i);
        let clip = Some(Mat4::IDENTITY);
        assert!(maps.rect(key(a, b, 3), clip, SIZE).is_some());
        for k in [key(a, c, 3), key(c, b, 3), key(a, b, 1)] {
            assert!(maps.rect(k, clip, SIZE).is_none());
        }
        assert!(maps.rect(key(a, b, 3), Some(Mat4::ZERO), SIZE).is_none());
        assert!(maps.rect(key(a, b, 3), None, SIZE).is_none());
        assert!(maps.rect(key(a, b, 3), clip, UVec4::ZERO).is_none());
        maps.clear();
        assert!(maps.rect(key(a, b, 3), clip, SIZE).is_none());
    }
}
