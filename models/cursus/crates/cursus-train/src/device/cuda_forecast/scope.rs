use crate::{
    Error, Result,
    admission::{AuthorityProvider, Plan, Purpose},
    arms::SelectedInputs,
    checkpoint::Checkpoint,
    ledger::MemoryLedger,
    trainer::cpu_capacity,
};

use super::{
    super::{
        Backend, FitInvocation, FitRequest, FitRoute, VerifiedFit,
        policy::{Policy, Snapshot},
        reference::{Reference, ReferenceSet},
        resources::Workload,
    },
    CheckedSelectedCase, SelectedCudaScope,
};

pub(super) fn prepare(
    plan: &Plan,
    inputs: SelectedInputs<'_>,
    authority: &dyn AuthorityProvider,
    fit: &VerifiedFit,
) -> Result<CheckedSelectedCase> {
    fit.check_selected_inputs(plan, &inputs)?;
    let plan = plan.with_selection(inputs)?;
    let authority = Snapshot(authority.current()?);
    fit.check_selected_evidence(&plan, &authority)?;
    let policy = fit.legacy_policy()?;
    let approval = policy.selected.as_ref().ok_or(Error::Admission("selected FIT is absent"))?;
    let selected = plan.selected.as_deref().ok_or(Error::Invalid("no arm selected"))?;
    let arm = approval.selection.dense_arm;
    let run = plan.run();
    let shape = cpu_capacity(&plan);
    if !matches!(policy.workload, Workload::Dense)
        || !policy.savings.is_empty()
        || !policy.enabled.is_empty()
        || !selected.has_supervision()
    {
        return Err(Error::Admission("selected CUDA forecast requires bounded dense supervision"));
    }
    let required_stages = 1 + u64::from(policy.schedule.evaluations != 0);
    if policy.schedule.stages < required_stages {
        return Err(Error::Admission("selected schedule omits a required staging slot"));
    }
    if policy.schedule.evaluations != 0 {
        plan.authorize(&authority, Purpose::Evaluate)?;
        if !plan.input().token_shards.iter().any(|shard| {
            shard.partition == crate::manifest::Partition::Development
                && (shard.range.end - shard.range.start) / 4 < run.max_eval_positions
        }) {
            return Err(Error::Invalid("no development prompt fits the signed evaluation extent"));
        }
    }
    let [batch, tokens] = shape;
    if batch
        .checked_mul(tokens)
        .and_then(|rows| rows.checked_mul(tokens))
        .is_none_or(|mask| mask > i32::MAX as usize)
    {
        return Err(Error::Invalid("selected padded attention extent"));
    }
    let dense = MemoryLedger::calculate(run.arm(arm), batch, tokens)?;
    let (start, resume) = references(&plan, policy, shape, &dense)?;
    Checkpoint::check_header_bound(&plan, arm, shape)?;
    let scope = SelectedCudaScope {
        run_sha256: plan.digest().into(),
        selection_sha256: selected.digest.clone(),
        grants_sha256: approval.grants_sha256.clone(),
        start_reference_sha256: start,
        resume_reference_sha256: resume,
        arm,
        mask: run.arm(arm).mask.clone(),
        shape,
        accumulation: run.accumulation,
        budget: run.budget(arm),
    };
    Ok(CheckedSelectedCase {
        plan,
        arm,
        shape,
        schedule: policy.schedule,
        ceiling: policy.ceiling,
        reserve: policy.reserve,
        scope,
    })
}

fn references(
    plan: &Plan,
    policy: &Policy,
    [batch, tokens]: [usize; 2],
    dense: &MemoryLedger,
) -> Result<(String, Option<String>)> {
    let approval = policy.selected.as_ref().ok_or(Error::Admission("selected FIT is absent"))?;
    let arm = approval.selection.dense_arm;
    let check = |resume| {
        let request = FitRequest {
            invocation: "selected-cuda-forecast",
            device_index: 0,
            batch,
            tokens,
            resume,
            purpose: Purpose::Train,
            extra_host_bytes: 0,
        };
        // Reference::actual reads the workload identity fields only. No invocation fingerprint,
        // nonce, storage binding or monitor is involved.
        let invocation = FitInvocation {
            manifest_sha256: plan.digest(),
            arm,
            backend: Backend::Cpu,
            budget: plan.run().budget(arm),
            request: &request,
            memory: dense,
            route: FitRoute::Train,
            trial_step: None,
            storage_sha256: None,
            nonce: String::new(),
            selection_sha256: None,
        };
        let actual = Reference::actual(
            plan,
            &invocation,
            FitRoute::Train,
            policy.driver.clone(),
            &policy.workload,
        )?;
        ReferenceSet::verify(&policy.references, &approval.references_sha256, &actual)
    };
    Ok((check(false)?, (policy.schedule.resumes != 0).then(|| check(true)).transpose()?))
}
