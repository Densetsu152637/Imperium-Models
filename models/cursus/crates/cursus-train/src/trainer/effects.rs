use std::cell::Cell;

#[derive(Clone, Copy, Default, Debug, Eq, PartialEq)]
pub(crate) struct Effects {
    pub(crate) model_creation: usize,
    pub(crate) forward: usize,
    pub(crate) apply: usize,
    pub(crate) sample: usize,
    pub(crate) publish: usize,
}

thread_local! {
    static EFFECTS: Cell<Effects> = const { Cell::new(Effects { model_creation: 0, forward: 0, apply: 0, sample: 0, publish: 0 }) };
}

pub(crate) fn effects() -> Effects {
    EFFECTS.with(Cell::get)
}

pub(crate) fn record(mark: impl FnOnce(&mut Effects)) {
    EFFECTS.with(|counter| {
        let mut effects = counter.get();
        mark(&mut effects);
        counter.set(effects);
    });
}
