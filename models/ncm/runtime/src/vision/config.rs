use std::net::SocketAddr;

const COMPONENTS_SOURCE: &str = "components-v1";
const EXPERT_PATH: &str = "/v1/chat/completions";

/// Selects the image observation mode. The default disables image processing.
#[derive(Debug, Clone, Default)]
pub struct VisionConfig {
    /// Enables deterministic connected-component labels.
    pub components: bool,
    /// Enables semantic labels from a configured local expert.
    pub expert: Option<ExpertConfig>,
}

/// A local OpenAI-compatible expert for semantic image labels.
#[derive(Clone, Debug)]
pub struct ExpertConfig {
    /// The HTTP chat completions URL with a literal loopback address and explicit port.
    pub endpoint: String,
    /// The model identifier sent to the expert.
    pub model: String,
}

impl VisionConfig {
    /// Creates a configuration for disabled, components, or local expert mode.
    ///
    /// # Errors
    ///
    /// Returns an error if modes are combined, only one expert setting is supplied,
    /// or the expert endpoint or model fails validation.
    pub fn new(
        components: bool,
        endpoint: Option<String>,
        model: Option<String>,
    ) -> Result<Self, String> {
        if components && (endpoint.is_some() || model.is_some()) {
            return Err("vision components and expert modes are mutually exclusive".into());
        }

        let expert = match (endpoint, model) {
            (None, None) => None,
            (Some(endpoint), Some(model)) => {
                let expert = ExpertConfig { endpoint, model };
                expert.validate()?;
                Some(expert)
            }
            (Some(_), None) | (None, Some(_)) => {
                return Err("vision expert mode requires both an endpoint and a model".into());
            }
        };
        Ok(Self { components, expert })
    }

    /// Returns whether an image observation mode is configured.
    pub fn enabled(&self) -> bool {
        self.components || self.expert.is_some()
    }

    /// Returns the observation source for the configured mode, or `disabled`.
    pub fn source(&self) -> String {
        match &self.expert {
            Some(expert) => format!("expert:{}", expert.model),
            None if self.components => COMPONENTS_SOURCE.into(),
            None => "disabled".into(),
        }
    }
}

impl ExpertConfig {
    /// Rechecks the expert settings before transport because its fields are public.
    pub(crate) fn validate(&self) -> Result<(), String> {
        let address = self
            .endpoint
            .strip_prefix("http://")
            .and_then(|value| value.strip_suffix(EXPERT_PATH))
            .and_then(|authority| authority.parse::<SocketAddr>().ok());
        if !address.is_some_and(|address| address.ip().is_loopback() && address.port() != 0) {
            return Err(
                "vision expert endpoint must be http://<loopback IP>:<port>/v1/chat/completions"
                    .into(),
            );
        }
        if self.model.trim().is_empty() || self.model.chars().any(char::is_control) {
            return Err(
                "vision expert model must be nonempty and contain no control characters".into(),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::VisionConfig;

    const LOCAL_ENDPOINT: &str = "http://127.0.0.1:8085/v1/chat/completions";

    fn expert(endpoint: &str, model: &str) -> Result<VisionConfig, String> {
        VisionConfig::new(false, Some(endpoint.into()), Some(model.into()))
    }

    #[test]
    fn vision_is_disabled_by_default() {
        assert!(!VisionConfig::default().enabled());
        assert!(!VisionConfig::new(false, None, None).unwrap().enabled());
    }

    #[test]
    fn component_mode_has_its_own_source() {
        let config = VisionConfig::new(true, None, None).unwrap();
        assert!(config.enabled());
        assert!(config.expert.is_none());
        assert_eq!(config.source(), "components-v1");
    }

    #[test]
    fn expert_mode_accepts_literal_loopback_addresses() {
        for endpoint in [
            LOCAL_ENDPOINT,
            "http://127.0.0.2:80/v1/chat/completions",
            "http://[::1]:8085/v1/chat/completions",
        ] {
            let config = expert(endpoint, "local/vision").unwrap();
            assert!(config.enabled());
            assert!(!config.components);
            assert_eq!(config.source(), "expert:local/vision");
            let expert = config.expert.unwrap();
            assert_eq!(expert.endpoint, endpoint);
            assert_eq!(expert.model, "local/vision");
        }
    }

    #[test]
    fn expert_mode_rejects_missing_or_conflicting_settings() {
        let endpoint = Some(LOCAL_ENDPOINT.to_string());
        let model = Some("local/vision".to_string());
        assert!(VisionConfig::new(false, endpoint.clone(), None).is_err());
        assert!(VisionConfig::new(false, None, model.clone()).is_err());
        assert!(VisionConfig::new(true, endpoint, model).is_err());
        for model in ["", "  ", "local\nvision"] {
            assert!(expert(LOCAL_ENDPOINT, model).is_err());
        }
    }

    #[test]
    fn expert_mode_rejects_nonconforming_endpoints() {
        for endpoint in [
            "http://localhost:8085/v1/chat/completions",
            "http://192.0.2.1:8085/v1/chat/completions",
            "http://[::]:8085/v1/chat/completions",
            "https://127.0.0.1:8085/v1/chat/completions",
            "http://name@127.0.0.1:8085/v1/chat/completions",
            "http://127.0.0.1/v1/chat/completions",
            "http://127.0.0.1:0/v1/chat/completions",
            "http://127.0.0.1:8085/chat/completions",
            "http://127.0.0.1:8085/v1/chat/completions/",
            "http://127.0.0.1:8085/v1/chat/completions?mode=vision",
            "http://127.0.0.1:8085/v1/chat/completions#vision",
        ] {
            assert!(expert(endpoint, "local/vision").is_err(), "{endpoint}");
        }
    }
}
