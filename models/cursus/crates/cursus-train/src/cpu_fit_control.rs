//! Disposable hosted negative controls. This module is compiled only into the unit-test library.

use std::{cell::Cell, env, sync::OnceLock};

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum Fault {
    OldWeights,
    DropTarget,
    Executable,
    PermitBinding,
    UnclippedPermit,
    PermitWindowEnd,
    IncludeWindowEnd,
    ReuseIssuedWindow,
    ZeroStorageReserve,
    Nonexclusive,
    StepPublication,
    HistoryDigest,
    MissingAck,
    CrossSession,
    TerminalKnown,
    GrantLineage,
    MissingLayout,
    MissingLayoutResume,
    PackedLayout,
    MaskLayout,
    PackedResume,
    MaskResume,
    PartialObject,
    Preregistration,
    PositionPin,
    ByteBound,
    HostBound,
    Inventory,
    LaneIndex,
    LaneObject,
    LaneRange,
    LaneTokens,
    MaskLength,
    RamReserve,
    StorageReserve,
    WorkerPressure,
    KeepRam,
    KeepStorage,
    ForgetLiveRam,
    ForgetLiveStorage,
    ForgetTerminalRam,
    ForgetTerminalStorage,
    WorkFloor,
    DuplicateDebit,
    LegacyStaging,
    Reread,
    SurveySample,
    SurveyUpdate,
    SurveyPublish,
}

thread_local! {
    static OVER_WINDOW_FIXTURE: Cell<bool> = const { Cell::new(false) };
    static REACHED: Cell<Option<Fault>> = const { Cell::new(None) };
}

pub(crate) fn record_boundary(fault: Fault) {
    REACHED.set(Some(fault));
}

pub(crate) fn take_boundary(fault: Fault) -> bool {
    REACHED.replace(None) == Some(fault)
}

pub(crate) struct OverWindowFixture;

impl Drop for OverWindowFixture {
    fn drop(&mut self) {
        OVER_WINDOW_FIXTURE.set(false);
    }
}

pub(crate) fn over_window_fixture() -> OverWindowFixture {
    assert!(!OVER_WINDOW_FIXTURE.replace(true));
    OverWindowFixture
}

pub(crate) fn bypass_fixture_window_end() -> bool {
    active(Fault::PermitWindowEnd) && OVER_WINDOW_FIXTURE.get()
}

static MODE: OnceLock<Option<Fault>> = OnceLock::new();

pub(crate) fn selected() -> Option<Fault> {
    *MODE.get_or_init(|| {
        let name = match env::var("CURSUS_CPU_FIT_CONTROL") {
            Ok(name) => name,
            Err(env::VarError::NotPresent) => return None,
            Err(error) => panic!("invalid synthetic CPU FIT control selector: {error}"),
        };
        Some(parse(&name))
    })
}

pub(crate) fn active(fault: Fault) -> bool {
    selected() == Some(fault)
}

pub(crate) fn reject(mismatch: bool, fault: Fault) -> bool {
    mismatch && !active(fault)
}

fn parse(name: &str) -> Fault {
    match name {
        "old-weights" => Fault::OldWeights,
        "drop-target" => Fault::DropTarget,
        "executable" => Fault::Executable,
        "permit-binding" => Fault::PermitBinding,
        "unclipped-permit" => Fault::UnclippedPermit,
        "permit-window-end" => Fault::PermitWindowEnd,
        "include-window-end" => Fault::IncludeWindowEnd,
        "reuse-issued-window" => Fault::ReuseIssuedWindow,
        "zero-storage-reserve" => Fault::ZeroStorageReserve,
        "nonexclusive" => Fault::Nonexclusive,
        "step-publication" => Fault::StepPublication,
        "history-digest" => Fault::HistoryDigest,
        "missing-ack" => Fault::MissingAck,
        "cross-session" => Fault::CrossSession,
        "terminal-known" => Fault::TerminalKnown,
        "grant-lineage" => Fault::GrantLineage,
        "missing-layout" => Fault::MissingLayout,
        "missing-layout-resume" => Fault::MissingLayoutResume,
        "packed-layout" => Fault::PackedLayout,
        "mask-layout" => Fault::MaskLayout,
        "packed-resume" => Fault::PackedResume,
        "mask-resume" => Fault::MaskResume,
        "partial-object" => Fault::PartialObject,
        "preregistration" => Fault::Preregistration,
        "position-pin" => Fault::PositionPin,
        "byte-bound" => Fault::ByteBound,
        "host-bound" => Fault::HostBound,
        "inventory" => Fault::Inventory,
        "lane-index" => Fault::LaneIndex,
        "lane-object" => Fault::LaneObject,
        "lane-range" => Fault::LaneRange,
        "lane-tokens" => Fault::LaneTokens,
        "mask-length" => Fault::MaskLength,
        "ram-reserve" => Fault::RamReserve,
        "storage-reserve" => Fault::StorageReserve,
        "worker-pressure" => Fault::WorkerPressure,
        "keep-ram" => Fault::KeepRam,
        "keep-storage" => Fault::KeepStorage,
        "forget-live-ram" => Fault::ForgetLiveRam,
        "forget-live-storage" => Fault::ForgetLiveStorage,
        "forget-terminal-ram" => Fault::ForgetTerminalRam,
        "forget-terminal-storage" => Fault::ForgetTerminalStorage,
        "work-floor" => Fault::WorkFloor,
        "duplicate-debit" => Fault::DuplicateDebit,
        "legacy-staging" => Fault::LegacyStaging,
        "reread" => Fault::Reread,
        "survey-sample" => Fault::SurveySample,
        "survey-update" => Fault::SurveyUpdate,
        "survey-publish" => Fault::SurveyPublish,
        _ => panic!("unknown synthetic CPU FIT control selector"),
    }
}
