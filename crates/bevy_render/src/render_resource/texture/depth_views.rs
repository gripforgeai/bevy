//! Per-texture depth view reuse for render targets with stable array layers.
//! Keep the views with their owner so resizing or replacing the texture never
//! returns a view of a previous allocation. Attachments and clears stay per pass.
use super::TextureView;
use std::sync::Mutex;
use wgpu::TextureViewDescriptor;

const MAX_VIEWS: usize = 16;
type ViewKey = (TextureViewDescriptor<'static>, Option<Box<str>>);

#[derive(Debug, Default)]
pub(crate) struct DepthViews(Mutex<Vec<(ViewKey, TextureView)>>);

impl DepthViews {
    pub(crate) fn get(
        &self,
        desc: &TextureViewDescriptor<'_>,
        create: impl FnOnce() -> TextureView,
    ) -> TextureView {
        let Ok(mut views) = self.0.try_lock() else {
            return create();
        };
        // Compare the full descriptor and the borrowed label. Only copy the
        // label on a miss. A layer or aspect change must select a distinct view.
        let key = desc.map_label(|_| None);
        if let Some((_, view)) = views
            .iter()
            .find(|((stored, label), _)| *stored == key && label.as_deref() == desc.label)
        {
            return view.clone();
        }
        let view = create();
        if views.len() < MAX_VIEWS {
            views.push(((key, desc.label.map(Box::from)), view.clone()));
        }
        view
    }
}
