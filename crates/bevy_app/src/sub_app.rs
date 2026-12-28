use crate::{App, AppLabel, First, InternedAppLabel, Plugin, Plugins, PluginsState};
use alloc::{boxed::Box, string::String, vec::Vec};
use bevy_ecs::{
    message::{message_update_system, MessageRegistry},
    observer::IntoObserver,
    prelude::*,
    schedule::{
        InternedScheduleLabel, InternedSystemSet, ScheduleBuildSettings, ScheduleCleanupPolicy,
        ScheduleError, ScheduleLabel,
    },
    system::{ScheduleSystem, SystemId, SystemInput},
};
use bevy_platform::collections::{HashMap, HashSet};
use core::fmt::Debug;

#[cfg(feature = "trace")]
use tracing::{info_span, warn};

type ExtractFn = Box<dyn FnMut(&mut World, &mut World) + Send>;

/// A secondary application with its own [`World`]. These can run independently of each other.
///
/// These are useful for situations where certain processes (e.g. a render thread) need to be kept
/// separate from the main application.
///
/// # Example
///
/// ```
/// # use bevy_app::{App, SubApp, Main};
/// # use bevy_derive::AppLabel;
/// # use bevy_ecs::prelude::*;
/// # use bevy_ecs::schedule::ScheduleLabel;
///
/// #[derive(Resource, Default)]
/// struct Val(pub i32);
///
/// #[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, AppLabel, Default)]
/// struct ExampleApp;
///
/// // Create an app with a certain resource.
/// let mut app = App::new();
/// app.insert_resource(Val(10));
///
/// // Create a sub-app with the same resource and a single schedule.
/// let mut sub_app = SubApp::new();
/// sub_app.update_schedule = Some(Main.intern());
/// sub_app.insert_resource(Val(100));
///
/// // Setup an extract function to copy the resource's value in the main world.
/// sub_app.set_extract(|main_world, sub_world| {
///     sub_world.resource_mut::<Val>().0 = main_world.resource::<Val>().0;
/// });
///
/// // Schedule a system that will verify extraction is working.
/// sub_app.add_systems(Main, |counter: Res<Val>| {
///     // The value will be copied during extraction, so we should see 10 instead of 100.
///     assert_eq!(counter.0, 10);
/// });
///
/// // Add the sub-app to the main app.
/// app.insert_sub_app(ExampleApp, sub_app);
///
/// // Update the application once (using the default runner).
/// app.run();
/// ```
pub struct SubApp {
    /// The data of this application.
    world: World,
    /// List of plugins that have been added.
    pub(crate) plugin_registry: Vec<Box<dyn Plugin>>,
    /// The names of plugins that have been added to this app. (used to track duplicates and
    /// already-registered plugins)
    pub(crate) plugin_names: HashSet<String>,
    /// Panics if an update is attempted while plugins are building.
    pub(crate) plugin_build_depth: usize,
    pub(crate) plugins_state: PluginsState,
    /// The schedule that will be run by [`update`](Self::update).
    pub update_schedule: Option<InternedScheduleLabel>,
    /// A function that gives mutable access to two app worlds. This is primarily
    /// intended for copying data from the main world to secondary worlds.
    extract: Option<ExtractFn>,
}

impl Debug for SubApp {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "SubApp")
    }
}

impl Default for SubApp {
    /// As part of default initialization, we schedule a [`message_update_system`] in [`First`].
    /// We expect all [`SubApp`] implementations to schedule [`First`] regularly.
    fn default() -> Self {
        let mut world = World::new();
        world.init_resource::<Schedules>();
        world.resource_mut::<Schedules>().add_systems(
            First,
            message_update_system
                .in_set(bevy_ecs::message::MessageUpdateSystems)
                .run_if(bevy_ecs::message::message_update_condition),
        );
        Self {
            world,
            plugin_registry: Vec::default(),
            plugin_names: HashSet::default(),
            plugin_build_depth: 0,
            plugins_state: PluginsState::Adding,
            update_schedule: None,
            extract: None,
        }
    }
}

impl SubApp {
    /// Returns a default, empty [`SubApp`].
    pub fn new() -> Self {
        Self::default()
    }

    /// This method is a workaround. Each [`SubApp`] can have its own plugins, but [`Plugin`]
    /// works on an [`App`] as a whole.
    fn run_as_app<F>(&mut self, f: F)
    where
        F: FnOnce(&mut App),
    {
        let mut app = App::empty();
        core::mem::swap(self, &mut app.sub_apps.main);
        f(&mut app);
        core::mem::swap(self, &mut app.sub_apps.main);
    }

    /// Returns a reference to the [`World`].
    pub fn world(&self) -> &World {
        &self.world
    }

    /// Returns a mutable reference to the [`World`].
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// Runs the default schedule.
    ///
    /// Does not clear internal trackers used for change detection.
    pub fn run_default_schedule(&mut self) {
        if self.is_building_plugins() {
            panic!("SubApp::update() was called while a plugin was building.");
        }

        if let Some(label) = self.update_schedule {
            self.world.run_schedule(label);
        }
    }

    /// Runs the default schedule and updates internal component trackers.
    pub fn update(&mut self) {
        self.run_default_schedule();
        self.world.clear_trackers();
    }

    /// Extracts data from `world` into the app's world using the registered extract method.
    ///
    /// **Note:** There is no default extract method. Calling `extract` does nothing if
    /// [`set_extract`](Self::set_extract) has not been called.
    pub fn extract(&mut self, world: &mut World) {
        if let Some(f) = self.extract.as_mut() {
            f(world, &mut self.world);
        }
    }

    /// Sets the method that will be called by [`extract`](Self::extract).
    ///
    /// The first argument is the `World` to extract data from, the second argument is the app `World`.
    pub fn set_extract<F>(&mut self, extract: F) -> &mut Self
    where
        F: FnMut(&mut World, &mut World) + Send + 'static,
    {
        self.extract = Some(Box::new(extract));
        self
    }

    /// Take the function that will be called by [`extract`](Self::extract) out of the app, if any was set,
    /// and replace it with `None`.
    ///
    /// If you use Bevy, `bevy_render` will set a default extract function used to extract data from
    /// the main world into the render world as part of the Extract phase. In that case, you cannot replace
    /// it with your own function. Instead, take the Bevy default function with this, and install your own
    /// instead which calls the Bevy default.
    ///
    /// ```
    /// # use bevy_app::SubApp;
    /// # let mut app = SubApp::new();
    /// let mut default_fn = app.take_extract();
    /// app.set_extract(move |main, render| {
    ///     // Do pre-extract custom logic
    ///     // [...]
    ///
    ///     // Call Bevy's default, which executes the Extract phase
    ///     if let Some(f) = default_fn.as_mut() {
    ///         f(main, render);
    ///     }
    ///
    ///     // Do post-extract custom logic
    ///     // [...]
    /// });
    /// ```
    pub fn take_extract(&mut self) -> Option<ExtractFn> {
        self.extract.take()
    }

    /// See [`App::insert_resource`].
    pub fn insert_resource<R: Resource>(&mut self, resource: R) -> &mut Self {
        self.world.insert_resource(resource);
        self
    }

    /// See [`App::init_resource`].
    pub fn init_resource<R: Resource + FromWorld>(&mut self) -> &mut Self {
        self.world.init_resource::<R>();
        self
    }

    /// See [`App::add_systems`].
    pub fn add_systems<M>(
        &mut self,
        schedule: impl ScheduleLabel,
        systems: impl IntoScheduleConfigs<ScheduleSystem, M>,
    ) -> &mut Self {
        let mut schedules = self.world.resource_mut::<Schedules>();
        schedules.add_systems(schedule, systems);

        self
    }

    /// See [`App::remove_systems_in_set`]
    pub fn remove_systems_in_set<M>(
        &mut self,
        schedule: impl ScheduleLabel,
        set: impl IntoSystemSet<M>,
        policy: ScheduleCleanupPolicy,
    ) -> Result<usize, ScheduleError> {
        self.world.schedule_scope(schedule, |world, schedule| {
            schedule.remove_systems_in_set(set, world, policy)
        })
    }

    /// See [`App::register_system`].
    pub fn register_system<I, O, M>(
        &mut self,
        system: impl IntoSystem<I, O, M> + 'static,
    ) -> SystemId<I, O>
    where
        I: SystemInput + 'static,
        O: 'static,
    {
        self.world.register_system(system)
    }

    /// See [`App::register_tracked_system`].
    pub fn register_tracked_system<I, O, M>(
        &mut self,
        system: impl IntoSystem<I, O, M> + 'static,
    ) -> bevy_ecs::system::SystemHandle<I, O>
    where
        I: SystemInput + 'static,
        O: 'static,
    {
        self.world.register_tracked_system(system)
    }

    /// See [`App::configure_sets`].
    #[track_caller]
    pub fn configure_sets<M>(
        &mut self,
        schedule: impl ScheduleLabel,
        sets: impl IntoScheduleConfigs<InternedSystemSet, M>,
    ) -> &mut Self {
        let mut schedules = self.world.resource_mut::<Schedules>();
        schedules.configure_sets(schedule, sets);
        self
    }

    /// See [`App::add_schedule`].
    pub fn add_schedule(&mut self, schedule: Schedule) -> &mut Self {
        let mut schedules = self.world.resource_mut::<Schedules>();
        let _old_schedule = schedules.insert(schedule);

        #[cfg(feature = "trace")]
        if let Some(schedule) = _old_schedule {
            warn!(
                "Schedule {:?} was re-inserted, all previous configuration has been removed",
                schedule.label()
            );
        }

        self
    }

    /// See [`App::init_schedule`].
    pub fn init_schedule(&mut self, label: impl ScheduleLabel) -> &mut Self {
        let label = label.intern();
        let mut schedules = self.world.resource_mut::<Schedules>();
        if !schedules.contains(label) {
            schedules.insert(Schedule::new(label));
        }
        self
    }

    /// See [`App::get_schedule`].
    pub fn get_schedule(&self, label: impl ScheduleLabel) -> Option<&Schedule> {
        let schedules = self.world.get_resource::<Schedules>()?;
        schedules.get(label)
    }

    /// See [`App::get_schedule_mut`].
    pub fn get_schedule_mut(&mut self, label: impl ScheduleLabel) -> Option<&mut Schedule> {
        let schedules = self.world.get_resource_mut::<Schedules>()?;
        // We must call `.into_inner` here because the borrow checker only understands reborrows
        // using ordinary references, not our `Mut` smart pointers.
        schedules.into_inner().get_mut(label)
    }

    /// See [`App::edit_schedule`].
    pub fn edit_schedule(
        &mut self,
        label: impl ScheduleLabel,
        mut f: impl FnMut(&mut Schedule),
    ) -> &mut Self {
        let label = label.intern();
        let mut schedules = self.world.resource_mut::<Schedules>();
        if !schedules.contains(label) {
            schedules.insert(Schedule::new(label));
        }

        let schedule = schedules.get_mut(label).unwrap();
        f(schedule);

        self
    }

    /// See [`App::configure_schedules`].
    pub fn configure_schedules(
        &mut self,
        schedule_build_settings: ScheduleBuildSettings,
    ) -> &mut Self {
        self.world_mut()
            .resource_mut::<Schedules>()
            .configure_schedules(schedule_build_settings);
        self
    }

    /// See [`App::allow_ambiguous_component`].
    pub fn allow_ambiguous_component<T: Component>(&mut self) -> &mut Self {
        self.world_mut().allow_ambiguous_component::<T>();
        self
    }

    /// See [`App::allow_ambiguous_resource`].
    pub fn allow_ambiguous_resource<T: Resource>(&mut self) -> &mut Self {
        self.world_mut().allow_ambiguous_resource::<T>();
        self
    }

    /// See [`App::ignore_ambiguity`].
    #[track_caller]
    pub fn ignore_ambiguity<M1, M2, S1, S2>(
        &mut self,
        schedule: impl ScheduleLabel,
        a: S1,
        b: S2,
    ) -> &mut Self
    where
        S1: IntoSystemSet<M1>,
        S2: IntoSystemSet<M2>,
    {
        let schedule = schedule.intern();
        let mut schedules = self.world.resource_mut::<Schedules>();

        schedules.ignore_ambiguity(schedule, a, b);

        self
    }

    /// See [`App::add_observer`].
    pub fn add_observer<M>(&mut self, observer: impl IntoObserver<M>) -> &mut Self {
        self.world_mut().add_observer(observer);
        self
    }

    /// See [`App::add_message`].
    pub fn add_message<T>(&mut self) -> &mut Self
    where
        T: Message,
    {
        if !self.world.contains_resource::<Messages<T>>() {
            MessageRegistry::register_message::<T>(self.world_mut());
        }

        self
    }

    /// See [`App::add_plugins`].
    pub fn add_plugins<M>(&mut self, plugins: impl Plugins<M>) -> &mut Self {
        self.run_as_app(|app| plugins.add_to_app(app));
        self
    }

    /// See [`App::is_plugin_added`].
    pub fn is_plugin_added<T>(&self) -> bool
    where
        T: Plugin,
    {
        self.plugin_names.contains(core::any::type_name::<T>())
    }

    /// See [`App::get_added_plugins`].
    pub fn get_added_plugins<T>(&self) -> Vec<&T>
    where
        T: Plugin,
    {
        self.plugin_registry
            .iter()
            .filter_map(|p| p.downcast_ref())
            .collect()
    }

    /// Returns `true` if there is no plugin in the middle of being built.
    pub(crate) fn is_building_plugins(&self) -> bool {
        self.plugin_build_depth > 0
    }

    /// Return the state of plugins.
    #[inline]
    pub fn plugins_state(&mut self) -> PluginsState {
        match self.plugins_state {
            PluginsState::Adding => {
                let mut state = PluginsState::Ready;
                let plugins = core::mem::take(&mut self.plugin_registry);
                self.run_as_app(|app| {
                    for plugin in &plugins {
                        if !plugin.ready(app) {
                            state = PluginsState::Adding;
                            return;
                        }
                    }
                });
                self.plugin_registry = plugins;
                state
            }
            state => state,
        }
    }

    /// Runs [`Plugin::finish`] for each plugin.
    pub fn finish(&mut self) {
        // do hokey pokey with a boxed zst plugin (doesn't allocate)
        let mut hokeypokey: Box<dyn Plugin> = Box::new(crate::HokeyPokey);
        for i in 0..self.plugin_registry.len() {
            core::mem::swap(&mut self.plugin_registry[i], &mut hokeypokey);
            #[cfg(feature = "trace")]
            let _plugin_finish_span =
                info_span!("plugin finish", plugin = hokeypokey.name()).entered();
            self.run_as_app(|app| {
                hokeypokey.finish(app);
            });
            core::mem::swap(&mut self.plugin_registry[i], &mut hokeypokey);
        }
        self.plugins_state = PluginsState::Finished;
    }

    /// Runs [`Plugin::cleanup`] for each plugin.
    pub fn cleanup(&mut self) {
        // do hokey pokey with a boxed zst plugin (doesn't allocate)
        let mut hokeypokey: Box<dyn Plugin> = Box::new(crate::HokeyPokey);
        for i in 0..self.plugin_registry.len() {
            core::mem::swap(&mut self.plugin_registry[i], &mut hokeypokey);
            #[cfg(feature = "trace")]
            let _plugin_cleanup_span =
                info_span!("plugin cleanup", plugin = hokeypokey.name()).entered();
            self.run_as_app(|app| {
                hokeypokey.cleanup(app);
            });
            core::mem::swap(&mut self.plugin_registry[i], &mut hokeypokey);
        }
        self.plugins_state = PluginsState::Cleaned;
    }

    /// See [`App::register_type`].
    #[cfg(feature = "bevy_reflect")]
    pub fn register_type<T: bevy_reflect::GetTypeRegistration>(&mut self) -> &mut Self {
        let registry = self.world.resource_mut::<AppTypeRegistry>();
        registry.write().register::<T>();
        self
    }

    /// See [`App::register_type_data`].
    #[cfg(feature = "bevy_reflect")]
    pub fn register_type_data<
        T: bevy_reflect::Reflect + bevy_reflect::TypePath,
        D: bevy_reflect::CreateTypeData<T>,
    >(
        &mut self,
    ) -> &mut Self {
        let registry = self.world.resource_mut::<AppTypeRegistry>();
        registry.write().register_type_data::<T, D>();
        self
    }

    /// See [`App::register_type_conversion`].
    #[cfg(feature = "bevy_reflect")]
    pub fn register_type_conversion<T, U, F>(&mut self, function: F) -> &mut Self
    where
        T: bevy_reflect::Reflect + bevy_reflect::TypePath,
        U: bevy_reflect::Reflect + bevy_reflect::TypePath,
        F: Fn(T) -> Result<U, T> + Clone + Send + Sync + 'static,
    {
        let registry = self.world.resource_mut::<AppTypeRegistry>();
        registry
            .write()
            .register_type_conversion::<T, U, _>(function);
        self
    }

    /// See [`App::register_into_type_conversion`].
    #[cfg(feature = "bevy_reflect")]
    pub fn register_into_type_conversion<T, U>(&mut self) -> &mut Self
    where
        T: bevy_reflect::Reflect + bevy_reflect::TypePath,
        U: bevy_reflect::Reflect + bevy_reflect::TypePath + From<T>,
    {
        let registry = self.world.resource_mut::<AppTypeRegistry>();
        registry.write().register_into_type_conversion::<T, U>();
        self
    }

    /// See [`App::register_function`].
    #[cfg(feature = "reflect_functions")]
    pub fn register_function<F, Marker>(&mut self, function: F) -> &mut Self
    where
        F: bevy_reflect::func::IntoFunction<'static, Marker> + 'static,
    {
        let registry = self.world.resource_mut::<AppFunctionRegistry>();
        registry.write().register(function).unwrap();
        self
    }

    /// See [`App::register_function_with_name`].
    #[cfg(feature = "reflect_functions")]
    pub fn register_function_with_name<F, Marker>(
        &mut self,
        name: impl Into<alloc::borrow::Cow<'static, str>>,
        function: F,
    ) -> &mut Self
    where
        F: bevy_reflect::func::IntoFunction<'static, Marker> + 'static,
    {
        let registry = self.world.resource_mut::<AppFunctionRegistry>();
        registry.write().register_with_name(name, function).unwrap();
        self
    }
}

/// A single, unfinished secondary update returned by [`SubApps::extract_before_wait`].
///
/// Carries no world borrow. Keep the set of apps stable until [`Self::finish`].
#[must_use = "finish the secondary update before starting another main schedule"]
pub struct PendingSubApps(Option<InternedAppLabel>);

impl PendingSubApps {
    /// Whether the requested extraction has already run.
    pub fn extracted(&self) -> bool {
        self.0.is_some()
    }

    /// Run the remaining work exactly once on the original collection.
    pub fn finish(self, apps: &mut SubApps) {
        if let Some(label) = self.0 {
            let app = apps
                .sub_apps
                .get_mut(&label)
                .expect("prepared sub-app removed");
            app.update();
            apps.main.world.clear_trackers();
        } else {
            apps.update_after_main();
        }
    }
}

/// The collection of sub-apps that belong to an [`App`].
#[derive(Default)]
pub struct SubApps {
    /// The primary sub-app that contains the "main" world.
    pub main: SubApp,
    /// Other, labeled sub-apps.
    pub sub_apps: HashMap<InternedAppLabel, SubApp>,
}

impl SubApps {
    /// Calls [`update`](SubApp::update) for the main sub-app, and then calls
    /// [`extract`](SubApp::extract) and [`update`](SubApp::update) for the rest.
    pub fn update(&mut self) {
        #[cfg(feature = "trace")]
        let _bevy_update_span = info_span!("update").entered();
        {
            #[cfg(feature = "trace")]
            let _bevy_frame_update_span = info_span!("main app").entered();
            self.main.run_default_schedule();
        }
        self.update_after_main();
    }

    /// Extract the named secondary world after the main schedule, before waiting
    /// for permission to run the secondary schedule. Only opt in when extraction
    /// itself can run before this boundary. A collection with other secondary
    /// apps keeps its ordinary interleaved extraction and update order at resume.
    ///
    /// Consume the returned value with [`PendingSubApps::finish`] instead of
    /// calling [`Self::update_after_main`]. Do not mutate the main world or
    /// change the collection between the two calls.
    pub fn extract_before_wait(&mut self, label: impl AppLabel) -> PendingSubApps {
        if self.sub_apps.len() == 1 {
            let label = label.intern();
            if let Some(app) = self.sub_apps.get_mut(&label) {
                app.extract(&mut self.main.world);
                return PendingSubApps(Some(label));
            }
        }
        PendingSubApps(None)
    }

    /// Extracts and updates the secondary apps, then clears main world trackers.
    ///
    /// A host waiting for a render slot can run [`SubApp::run_default_schedule`]
    /// on [`Self::main`] first and call this exactly once when the slot opens.
    /// Do not run another main schedule or clear trackers in between. Prefer
    /// [`Self::update`] when no scheduling boundary is needed.
    pub fn update_after_main(&mut self) {
        for (_label, sub_app) in self.sub_apps.iter_mut() {
            #[cfg(feature = "trace")]
            let _sub_app_span = info_span!("sub app", name = ?_label).entered();
            sub_app.extract(&mut self.main.world);
            sub_app.update();
        }

        self.main.world.clear_trackers();
    }

    /// Returns an iterator over the sub-apps (starting with the main one).
    pub fn iter(&self) -> impl Iterator<Item = &SubApp> + '_ {
        core::iter::once(&self.main).chain(self.sub_apps.values())
    }

    /// Returns a mutable iterator over the sub-apps (starting with the main one).
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut SubApp> + '_ {
        core::iter::once(&mut self.main).chain(self.sub_apps.values_mut())
    }

    /// Extract data from the main world into the [`SubApp`] with the given label and perform an update if it exists.
    pub fn update_subapp_by_label(&mut self, label: impl AppLabel) {
        if let Some(sub_app) = self.sub_apps.get_mut(&label.intern()) {
            sub_app.extract(&mut self.main.world);
            sub_app.update();
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sub_app_add_message_schedules_update_system() {
        use crate::{First, SubApp};
        use bevy_ecs::message::Messages;
        use bevy_ecs::prelude::Message;
        use bevy_ecs::schedule::ScheduleLabel;

        #[derive(Message, Clone, Copy)]
        struct TestMsg;

        // Wire the sub-app to actually run `First` each update so the test
        // does not silently pass simply because nothing in the schedule runs.
        let mut sub_app = SubApp {
            update_schedule: Some(First.intern()),
            ..Default::default()
        };

        sub_app.add_message::<TestMsg>();

        {
            let mut msgs = sub_app.world_mut().resource_mut::<Messages<TestMsg>>();
            msgs.write(TestMsg);
            msgs.write(TestMsg);
        }

        assert_eq!(sub_app.world().resource::<Messages<TestMsg>>().len(), 2);

        // Two updates will let the double buffer rotate twice and drop
        // the events. As long as a `message_update_system` is set up,
        // the following assertion should pass.
        sub_app.update();
        sub_app.update();

        assert_eq!(sub_app.world().resource::<Messages<TestMsg>>().len(), 0);
    }

    #[test]
    fn deferred_extraction_consumes_one_main_update_and_clears_trackers_last() {
        use crate::{App, Main, SubApp, Update};
        use bevy_derive::AppLabel;
        use bevy_ecs::{prelude::*, schedule::ScheduleLabel};

        #[derive(AppLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)]
        struct View;
        #[derive(Resource, Default)]
        struct Counts(u32, u32);

        let mut app = App::new();
        app.init_resource::<Counts>();
        app.add_systems(Update, |mut counts: ResMut<Counts>| counts.0 += 1);
        let mut view = SubApp::new();
        view.update_schedule = Some(Main.intern());
        view.init_resource::<Counts>();
        view.set_extract(|world, target| {
            assert!(world.is_resource_changed::<Counts>());
            target.resource_mut::<Counts>().0 = world.resource::<Counts>().0;
        });
        view.add_systems(Main, |mut counts: ResMut<Counts>| {
            counts.1 += 1;
            assert_eq!(counts.0, counts.1);
        });
        app.insert_sub_app(View, view);
        app.update();
        let apps = app.sub_apps_mut();
        apps.main.run_default_schedule();
        assert_eq!(apps.main.world().resource::<Counts>().0, 2);
        assert_eq!(app.sub_app(View).world().resource::<Counts>().1, 1);
        app.sub_apps_mut().update_after_main();
        assert!(!app.world().is_resource_changed::<Counts>());
        assert_eq!(app.sub_app(View).world().resource::<Counts>().1, 2);
        app.update();
        assert_eq!(app.sub_app(View).world().resource::<Counts>().1, 3);
    }

    #[test]
    fn only_the_requested_single_sub_app_extracts_before_the_wait() {
        use crate::{App, Main, SubApp, Update};
        use bevy_derive::AppLabel;
        use bevy_ecs::{prelude::*, schedule::ScheduleLabel};

        #[derive(AppLabel, Debug, Clone, Copy, PartialEq, Eq, Hash)]
        enum Target {
            Render,
            Other,
        }
        #[derive(Resource, Default)]
        struct Counts(u32, u32);

        let mut app = App::new();
        let mut render = SubApp::new();
        render.update_schedule = Some(Main.intern());
        render.init_resource::<Counts>();
        app.init_resource::<Counts>();
        app.add_systems(Update, |mut n: ResMut<Counts>| n.0 += 1);
        render.set_extract(|main, view| {
            assert!(main.is_resource_changed::<Counts>());
            let mut counts = view.resource_mut::<Counts>();
            counts.0 += 1;
            assert_eq!(counts.0, main.resource::<Counts>().0);
        });
        render.add_systems(Main, |mut n: ResMut<Counts>| {
            n.1 += 1;
            assert_eq!(n.0, n.1);
        });
        app.insert_sub_app(Target::Render, render);
        for (index, target) in [Target::Render, Target::Other, Target::Render]
            .into_iter()
            .enumerate()
        {
            if index == 2 {
                app.insert_sub_app(Target::Other, SubApp::new());
            }
            let apps = app.sub_apps_mut();
            apps.main.run_default_schedule();
            let pending = apps.extract_before_wait(target);
            assert_eq!(pending.extracted(), index == 0);
            let view = app.sub_app(Target::Render).world().resource::<Counts>();
            assert_eq!(view.0, index as u32 + u32::from(index == 0));
            assert_eq!(view.1, index as u32);
            assert!(app.world().is_resource_changed::<Counts>());
            pending.finish(app.sub_apps_mut());
            assert!(!app.world().is_resource_changed::<Counts>());
            assert_eq!(
                app.sub_app(Target::Render).world().resource::<Counts>().1,
                index as u32 + 1
            );
        }
        app.update();
        assert_eq!(
            app.sub_app(Target::Render).world().resource::<Counts>().1,
            4
        );
    }
}
