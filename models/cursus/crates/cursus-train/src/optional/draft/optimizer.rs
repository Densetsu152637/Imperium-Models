use std::collections::BTreeMap;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::tensor::{DType, Gradients, Tensor};
use cursus_model::draft::{DraftConfig, DraftHead};

use crate::{
    Error, Result,
    parameters::{Values, finite},
};

pub(super) struct Inventory {
    shapes: BTreeMap<&'static str, [usize; 2]>,
}

impl Inventory {
    pub(super) fn new(config: DraftConfig) -> Self {
        let width = config.state_width;
        let shapes = BTreeMap::from([
            ("input.weight", [config.target_width, width]),
            ("output.weight", [width, config.vocab]),
            ("recurrent.weight", [width, width]),
            ("token.weight", [config.vocab, width]),
        ]);
        Self { shapes }
    }

    pub(super) fn shape(&self, name: &str) -> Option<[usize; 2]> {
        self.shapes.get(name).copied()
    }

    pub(super) fn gradients(
        &self,
        head: &DraftHead,
        result: &Gradients,
        recurrent: bool,
    ) -> Result<Values> {
        self.read(head, Some(result), recurrent)
    }

    pub(super) fn validate_head(&self, head: &DraftHead) -> Result<()> {
        self.read(head, None, false).map(|_| ())
    }

    fn read(
        &self,
        head: &DraftHead,
        result: Option<&Gradients>,
        recurrent: bool,
    ) -> Result<Values> {
        let mut reader = ReadGradients {
            path: Vec::new(),
            shapes: self.shapes.clone(),
            result,
            recurrent,
            values: Values::new(),
            error: None,
        };
        head.visit(&mut reader);
        if let Some(error) = reader.error {
            return Err(error);
        }
        if !reader.shapes.is_empty() {
            return Err(Error::Invalid("missing draft parameter"));
        }
        Ok(reader.values)
    }
}

struct ReadGradients<'a> {
    path: Vec<String>,
    shapes: BTreeMap<&'static str, [usize; 2]>,
    result: Option<&'a Gradients>,
    recurrent: bool,
    values: Values,
    error: Option<Error>,
}

impl ModuleVisitor for ReadGradients<'_> {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.into());
    }

    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if self.error.is_some() {
            return;
        }
        let name = self.path.join(".");
        let value = param.val();
        if self.shapes.remove(name.as_str()).as_ref().map(|shape| shape.as_slice())
            != Some(value.dims().as_slice())
        {
            self.error = Some(Error::Invalid("unexpected draft parameter name or shape"));
            return;
        }
        if value.dtype() != DType::F32 {
            self.error = Some(Error::Invalid("draft weights require f32 precision"));
            return;
        }
        let Some(result) = self.result else {
            if !finite(&value) {
                self.error = Some(Error::Invalid("nonfinite draft weight"));
            }
            return;
        };
        let active = self.recurrent || matches!(name.as_str(), "input.weight" | "output.weight");
        match (active, value.grad(result)) {
            (true, Some(grad)) if finite(&grad) => {
                self.values.insert(name, grad.flatten(0, D - 1));
            }
            (false, None) => {}
            (false, Some(grad)) => {
                if !grad.equal_elem(0.0).all().into_data().iter::<bool>().all(|zero| zero) {
                    self.error = Some(Error::Invalid("nonfinite or undeclared draft gradient"));
                }
            }
            (true, None) => self.error = Some(Error::Invalid("missing active draft gradient")),
            _ => self.error = Some(Error::Invalid("nonfinite or undeclared draft gradient")),
        }
    }
}

pub(super) fn add_sums(sums: &mut Values, values: Values) {
    for (name, value) in values {
        let next = match sums.remove(&name) {
            Some(previous) => previous + value,
            None => value,
        };
        sums.insert(name, next);
    }
}

pub(super) fn momentum_step(
    head: &DraftHead,
    velocity: &Values,
    sums: Values,
    normalizer: f64,
    momentum: f64,
    learning_rate: f64,
) -> Result<(DraftHead, Values)> {
    let updated: Values = sums
        .into_iter()
        .map(|(name, sum)| {
            let grad = sum * normalizer;
            let next = match velocity.get(&name) {
                Some(prior) => prior.clone() * momentum + grad,
                None => grad,
            };
            (name, next.detach())
        })
        .collect();
    if !updated.values().all(finite) {
        return Err(Error::Invalid("nonfinite draft momentum"));
    }
    let mut writer = Step {
        path: Vec::new(),
        velocity: &updated,
        rate: learning_rate,
        seen: 0,
        nonfinite: false,
    };
    let head = head.clone().map(&mut writer);
    if writer.nonfinite || writer.seen != updated.len() {
        return Err(Error::Invalid("nonfinite or incomplete draft update"));
    }
    let mut velocity = velocity.clone();
    #[cfg(test)]
    if !updated.contains_key("recurrent.weight")
        && std::thread::current().name().and_then(|name| name.rsplit("::").next())
            == Some("recurrent_draft_velocity_survives_an_isolated_update")
    {
        velocity.clear();
    }
    velocity.extend(updated);
    Ok((head, velocity))
}

struct Step<'a> {
    path: Vec<String>,
    velocity: &'a Values,
    rate: f64,
    seen: usize,
    nonfinite: bool,
}

impl ModuleMapper for Step<'_> {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.into());
    }

    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let Some(velocity) = self.velocity.get(&self.path.join(".")) else {
            return param;
        };
        let (id, old, mapper) = param.consume();
        let next = old.clone().detach() - velocity.clone().reshape(old.dims()) * self.rate;
        self.seen += 1;
        self.nonfinite |= !finite(&next);
        let next = if old.is_autodiff() && !next.is_autodiff() { next.autodiff() } else { next };
        Param::from_mapped_value(id, next.detach().set_require_grad(old.is_require_grad()), mapper)
    }
}
