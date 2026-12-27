//! Short-lived reuse for buffer-only bind groups on devices with expensive
//! per-object cleanup. A hit requires the same handles, not just the same sizes.
use super::wgpu_wrapper;
use crate::render_resource::{BindGroup, BindGroupLayout, BindGroupLayoutId};
use std::sync::Mutex;
use wgpu::{BindGroupEntry, BindingResource, Buffer, BufferSize};

const MAX_GROUPS: usize = 96;
const MAX_BINDINGS: usize = 12;

#[derive(Default)]
pub(super) struct Recent<T>(Vec<(T, u8)>);

impl<T> Recent<T> {
    fn lookup(&mut self, matches: impl Fn(&T) -> bool) -> Option<&T> {
        let (item, age) = self.0.iter_mut().find(|(item, _)| matches(item))?;
        *age = 0;
        Some(item)
    }

    fn record(&mut self, item: T) {
        if self.0.len() < MAX_GROUPS {
            self.0.push((item, 0));
        }
    }

    fn finish_frame(&mut self) {
        // Keep a single idle frame for double-buffered instance data.
        self.0.retain_mut(|(_, age)| {
            let keep = *age < 2;
            *age += 1;
            keep
        });
    }
}

pub(super) struct Entry {
    label: Option<Box<str>>,
    layout: BindGroupLayoutId,
    buffers: Vec<(u32, Buffer, u64, Option<BufferSize>)>,
    group: BindGroup,
}

wgpu_wrapper! {
    pub(super) struct BufferGroups(Mutex<Recent<Entry>>);
}

impl BufferGroups {
    pub(super) fn empty() -> Self {
        Self::new(Mutex::new(Recent(Vec::new())))
    }

    pub(super) fn finish_frame(&self) {
        if let Ok(mut recent) = self.try_lock() {
            recent.finish_frame();
        }
    }

    pub(super) fn get_or_create(
        &self,
        label: Option<&str>,
        layout: &BindGroupLayout,
        entries: &[BindGroupEntry<'_>],
        create: impl FnOnce() -> BindGroup,
    ) -> BindGroup {
        if entries.is_empty()
            || entries.len() > MAX_BINDINGS
            || !entries
                .iter()
                .all(|e| matches!(e.resource, BindingResource::Buffer(_)))
        {
            return create();
        }
        let Ok(mut recent) = self.try_lock() else {
            return create();
        };
        if let Some(hit) = recent.lookup(|entry| {
            entry.layout == layout.id()
                && entry.label.as_deref() == label
                && entry.buffers.len() == entries.len()
                && entry.buffers.iter().zip(entries).all(|((slot, buffer, offset, size), e)| {
                    matches!(&e.resource, BindingResource::Buffer(b)
                        if *slot == e.binding && buffer == b.buffer && *offset == b.offset && *size == b.size)
                })
        }) {
            return hit.group.clone();
        }
        let group = create();
        if recent.0.len() < MAX_GROUPS {
            let buffers = entries
                .iter()
                .map(|e| {
                    let BindingResource::Buffer(b) = &e.resource else {
                        unreachable!()
                    };
                    (e.binding, b.buffer.clone(), b.offset, b.size)
                })
                .collect();
            recent.record(Entry {
                label: label.map(Box::from),
                layout: layout.id(),
                buffers,
                group: group.clone(),
            });
        }
        group
    }
}

#[test]
fn reuse_preserves_alternating_groups_and_evicts_idle_entries() {
    let mut recent = Recent::default();
    recent.record(1);
    recent.finish_frame();
    recent.record(2);
    recent.finish_frame();
    assert_eq!(recent.lookup(|v| *v == 1), Some(&1));
    recent.finish_frame();
    assert_eq!(recent.lookup(|v| *v == 2), Some(&2));
    recent.finish_frame();
    recent.finish_frame();
    recent.finish_frame();
    assert!(recent.lookup(|_| true).is_none());
    for n in 0..=MAX_GROUPS {
        recent.record(n);
    }
    assert_eq!(recent.0.len(), MAX_GROUPS);
    assert!(recent.lookup(|v| *v == MAX_GROUPS).is_none());
}
