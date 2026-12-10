mod account_commands;
#[cfg(feature = "api")]
mod api;
mod pipeline_handler;
mod registry_commands;
mod telemetry;

/// Build an HTTP client for talking to the coordination server.
///
/// `reqwest::Client::new()` applies **no** request timeout, so an unresponsive or
/// black-holed coordinator would hang a CLI command forever with no output — the
/// worst failure mode for a command-line tool. Every outbound call goes through
/// here so that cannot happen.
pub fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(20))
        .connect_timeout(std::time::Duration::from_secs(10))
        .build()
        // Fall back to the default client rather than aborting the command: a
        // missing timeout is still better than refusing to run.
        .unwrap_or_else(|e| {
            tracing::warn!("Falling back to default HTTP client: {e}");
            reqwest::Client::new()
        })
}

use clap::{Parser, Subcommand};
use colored::Colorize;
use futures::StreamExt;
use hivebear_core::types::format_bytes;
use hivebear_core::{Config, HardwareProfile, ModelRecommendation};
use hivebear_inference::{ChatMessage, GenerateRequest, LoadConfig, Orchestrator, SamplingParams};
use hivebear_mesh::discovery::PeerDiscovery;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

#[derive(Parser)]
#[command(
    name = "hivebear",
    about = "Run open-source AI models on any device",
    version,
    long_about = "HiveBear makes open-source LLMs accessible on any hardware.\n\
                   It profiles your device, recommends the best models,\n\
                   and optimizes inference for your specific hardware."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// Enable verbose logging
    #[arg(short, long, global = true)]
    verbose: bool,
}

#[derive(Subcommand)]
enum Commands {
    /// Show hardware profile for this device
    Profile,

    /// Get model recommendations for this device
    Recommend {
        /// Output as JSON
        #[arg(long)]
        json: bool,

        /// Maximum number of recommendations
        #[arg(short, long)]
        top: Option<usize>,

        /// Include community benchmark data from similar hardware
        #[arg(short, long)]
        community: bool,

        /// Skip community data even if enabled in config
        #[arg(long)]
        local_only: bool,
    },

    /// Run inference benchmark
    Benchmark {
        /// Duration in seconds (for synthetic benchmark)
        #[arg(short, long, default_value = "5")]
        duration: u32,

        /// Model to benchmark (runs real inference benchmark instead of synthetic)
        #[arg(short, long)]
        model: Option<String>,

        /// Number of tokens to generate per iteration
        #[arg(long, default_value = "256")]
        generate_tokens: u32,

        /// Number of benchmark iterations
        #[arg(long, default_value = "3")]
        iterations: u32,

        /// Share the result to the community leaderboard without asking
        /// (anonymous unless you are logged in)
        #[arg(long)]
        share: bool,

        /// Don't share the result or ask, even if config enables sharing
        #[arg(long, conflicts_with = "share")]
        no_share: bool,
    },

    /// View or manage configuration
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },

    /// Run inference on a model (file path or installed model ID)
    Run {
        /// Model file path or installed model ID
        model: String,

        /// Single prompt (non-interactive mode)
        #[arg(long)]
        prompt: Option<String>,

        /// Start as OpenAI-compatible API server
        #[arg(long)]
        api: bool,

        /// API server port
        #[arg(long, default_value = "8080")]
        port: u16,

        /// Context length
        #[arg(long, default_value = "4096")]
        context_length: u32,

        /// Number of GPU layers to offload (default: auto)
        #[arg(long)]
        gpu_layers: Option<u32>,

        /// Temperature for sampling
        #[arg(long, default_value = "0.7")]
        temperature: f32,

        /// Disable API authentication
        #[arg(long)]
        no_auth: bool,

        /// API key (overrides config; auto-generated if not set)
        #[arg(long)]
        api_key: Option<String>,

        /// Bind address for API server
        #[arg(long)]
        bind: Option<String>,
    },

    /// List available inference engines
    Engines,

    /// Search for models on HuggingFace
    Search {
        /// Search query (e.g., "code generation", "llama 8b")
        query: String,

        /// Maximum results to show
        #[arg(short, long, default_value = "10")]
        limit: usize,

        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Download and install a model
    Install {
        /// Model ID (e.g., "llama-3.1-8b") or HuggingFace repo (e.g., "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF")
        model: String,

        /// Specific quantization to download (e.g., "Q4_K_M")
        #[arg(short, long)]
        quant: Option<String>,

        /// Specific file to download from the repo
        #[arg(long)]
        file: Option<String>,
    },

    /// List installed models
    List {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },

    /// Remove an installed model
    Remove {
        /// Model ID to remove
        model: String,

        /// Skip confirmation prompt
        #[arg(short = 'y', long)]
        yes: bool,
    },

    /// Convert a model to a different format
    Convert {
        /// Model ID or path to convert
        model: String,

        /// Target format (e.g., "gguf")
        #[arg(long)]
        to: String,

        /// Target quantization (e.g., "Q4_K_M")
        #[arg(long)]
        quant: Option<String>,
    },

    /// Show disk usage for installed models
    Storage {
        /// Clean up stale partial downloads
        #[arg(long)]
        cleanup: bool,
    },

    /// Import models from a local Ollama installation
    ImportOllama {
        /// Specific model to import (e.g., "llama3:8b"). Lists all if omitted.
        model: Option<String>,
    },

    /// P2P mesh distributed inference
    Mesh {
        #[command(subcommand)]
        action: MeshAction,
    },

    /// Contribute your compute to the network and earn the right to use it
    Contribute {
        /// QUIC listen port
        #[arg(long, default_value = "7878")]
        port: u16,

        /// Override model to serve (auto-selected if omitted)
        #[arg(long)]
        model: Option<String>,

        /// Coordinator server URL (defaults to the configured mesh coordinator)
        #[arg(long)]
        coordinator: Option<String>,
    },

    /// Profile hardware, recommend a model, install it, and start chatting — all in one command
    Quickstart {
        /// Temperature for sampling
        #[arg(long, default_value = "0.7")]
        temperature: f32,

        /// Context length
        #[arg(long, default_value = "4096")]
        context_length: u32,
    },

    /// Manage your account (login, device activation, billing, API keys)
    Account {
        #[command(subcommand)]
        action: account_commands::AccountAction,
    },

    /// Start a persistent API server (Ollama + OpenAI compatible).
    /// Unlike `run --api`, this starts with no model loaded and downloads
    /// models on demand — just like Ollama's `ollama serve`.
    #[cfg(feature = "api")]
    Serve {
        /// API server port (default: 11434, Ollama's default)
        #[arg(long, default_value = "11434")]
        port: u16,

        /// Pre-load specific models (can be repeated)
        #[arg(long)]
        model: Vec<String>,

        /// Disable mesh network for overflow
        #[arg(long)]
        no_mesh: bool,

        /// Coordinator server URL
        #[arg(long)]
        coordinator: Option<String>,

        /// Bind address
        #[arg(long, default_value = "127.0.0.1")]
        bind: String,

        /// Disable API authentication
        #[arg(long)]
        no_auth: bool,

        /// API key (overrides config; auto-generated if not set)
        #[arg(long)]
        api_key: Option<String>,
    },

    /// Share your hive with a public link anyone can chat with
    Share {
        /// Title for the shared hive
        #[arg(long)]
        title: Option<String>,

        /// Model being shared (auto-detected from running swarm if omitted)
        #[arg(long)]
        model: Option<String>,

        /// Maximum concurrent chat users
        #[arg(long, default_value = "10")]
        max_chatters: u32,

        /// Link expiry (e.g., "24h", "7d", "never")
        #[arg(long, default_value = "24h")]
        expires: String,

        /// Coordinator server URL
        #[arg(long)]
        coordinator: Option<String>,
    },

    /// Update HiveBear to the latest version
    Update {
        /// Check for updates without installing
        #[arg(long)]
        check: bool,
    },

    /// Uninstall HiveBear from this system
    Uninstall {
        /// Also remove downloaded models, config, and all data
        #[arg(long)]
        purge: bool,

        /// Skip confirmation prompt
        #[arg(short = 'y', long)]
        yes: bool,
    },

    /// Show crash-reporting status, and optionally send a test event
    SentryCheck {
        /// Send a test event to verify reporting works end to end
        #[arg(long)]
        send: bool,
    },
}

#[derive(Subcommand)]
enum MeshAction {
    /// Join the mesh as a contributor
    Start {
        /// QUIC listen port
        #[arg(long, default_value = "7878")]
        port: u16,
    },

    /// Show mesh status (connected peers, contribution stats)
    Status,

    /// Run a model across the mesh
    Run {
        /// Model file path or installed model ID
        model: String,

        /// Single prompt (non-interactive mode)
        #[arg(long)]
        prompt: Option<String>,

        /// Context length
        #[arg(long, default_value = "4096")]
        context_length: u32,

        /// Temperature for sampling
        #[arg(long, default_value = "0.7")]
        temperature: f32,
    },

    /// Leave the mesh
    Stop,
}

#[derive(Subcommand)]
enum ConfigAction {
    /// Show current configuration
    Show,
    /// Show configuration file path
    Path,
    /// Reset configuration to defaults
    Reset,
}

/// Auto-start a background mesh node if mesh is enabled and auto_join is true.
///
/// Returns `Some(Arc<MeshNode>)` if the node was started (or is starting),
/// `None` if mesh is disabled or the command doesn't benefit from it.
fn maybe_start_mesh(
    config: &hivebear_core::Config,
    hw: &HardwareProfile,
) -> Option<std::sync::Arc<hivebear_mesh::MeshNode>> {
    use std::sync::Arc;

    if !config.mesh.enabled || !config.mesh.auto_join {
        return None;
    }

    let tier = hivebear_mesh::MeshTier::from_str_lossy(&config.mesh.tier);
    let paths = hivebear_core::config::paths::AppPaths::new();
    let identity_path = paths.data_dir.join("node_identity.key");
    let identity = hivebear_mesh::NodeIdentity::load_or_generate(&identity_path)
        .unwrap_or_else(|_| hivebear_mesh::NodeIdentity::generate());

    let security_mode = hivebear_mesh::MeshSecurityMode::default();
    let transport: Arc<dyn hivebear_mesh::MeshTransport> = Arc::new(
        hivebear_mesh::transport::quic::QuicTransport::new(
            identity.node_id.clone(),
            security_mode,
            Some(paths.data_dir.join("tofu_pins.json")),
        )
        // STUN must run on the socket we will listen on, so the transport
        // does it during listen() rather than the node doing it beforehand
        // on a throwaway socket.
        .with_stun_servers(config.mesh.stun_servers.clone()),
    );
    // /register requires a signature over "register:{node_id}:{timestamp}",
    // so the client needs the signing key, not just the url.
    let discovery: Arc<dyn hivebear_mesh::discovery::PeerDiscovery> = Arc::new(
        hivebear_mesh::discovery::server::CoordinationServerClient::with_identity(
            config.mesh.coordination_server.clone(),
            std::sync::Arc::new(identity.clone()),
        ),
    );

    let reputation_path = Some(paths.data_dir.join("reputation.json"));
    let node = Arc::new(
        hivebear_mesh::MeshNode::with_identity(
            identity,
            transport,
            discovery,
            tier,
            reputation_path,
        )
        // These were hardcoded inside MeshNode, so the configured values
        // were parsed, shown in Settings, and ignored.
        .with_nat_servers(
            config.mesh.stun_servers.clone(),
            config.mesh.relay_servers.clone(),
        )
        .with_min_reputation(config.mesh.min_reputation),
    );

    let listen_addr: std::net::SocketAddr =
        format!("0.0.0.0:{}", config.mesh.port).parse().unwrap();
    let total_vram: u64 = hw.gpus.iter().map(|g| g.vram_bytes).sum();

    let local_info = hivebear_mesh::PeerInfo {
        node_id: node.local_id.clone(),
        hardware: hw.clone(),
        available_memory_bytes: hw.memory.available_bytes,
        available_vram_bytes: total_vram,
        network_bandwidth_mbps: 100.0,
        latency_ms: None,
        tier,
        reputation_score: 1.0,
        addr: listen_addr,
        external_addr: None,
        nat_type: hivebear_mesh::NatType::Unknown,
        latency_map: std::collections::HashMap::new(),
        serving_model_id: None,
        swarm_id: None,
        draft_capability: None,
    };

    // Start in background — never blocks the CLI
    if let Err(e) = node.start_background(listen_addr, local_info) {
        tracing::warn!("Could not start the mesh in the background: {e}");
        return None;
    }

    Some(node)
}

/// Global mesh node reference, set during startup if auto-join is enabled.
/// Accessed by command functions to register the mesh backend with their Orchestrator.
static MESH_NODE: std::sync::OnceLock<std::sync::Arc<hivebear_mesh::MeshNode>> =
    std::sync::OnceLock::new();

/// Coordinator URL explicitly requested on the command line, if any.
fn command_coordinator_override(command: &Commands) -> Option<String> {
    match command {
        Commands::Share { coordinator, .. } => coordinator.clone(),
        Commands::Contribute { coordinator, .. } => coordinator.clone(),
        #[cfg(feature = "api")]
        Commands::Serve { coordinator, .. } => coordinator.clone(),
        _ => None,
    }
}

/// Create an Orchestrator with mesh backend auto-registered if a mesh node is active.
fn create_orchestrator(hw: HardwareProfile) -> Orchestrator {
    let mut orchestrator = Orchestrator::new(hw.clone());
    if let Some(node) = MESH_NODE.get() {
        // Give the mesh backend a local stage handler so it can split a
        // model rather than only replicate it. The handler wraps a *separate*
        // local-only Orchestrator on purpose: the one being built here will
        // own the MeshBackend, and handing that same orchestrator back to the
        // backend would be circular.
        let local = std::sync::Arc::new(Orchestrator::new(hw));
        let handler = std::sync::Arc::new(pipeline_handler::CliPipelineHandler::new(local));
        let mesh_backend = hivebear_mesh::MeshBackend::new(std::sync::Arc::clone(node))
            .with_pipeline_handler(handler);
        orchestrator.register_backend(Box::new(mesh_backend));
    }
    orchestrator
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();

    // Config has to be read before logging is set up, because whether crash
    // reporting is on is a config question and Sentry wants to be initialised
    // before anything that might fail.
    let mut config = hivebear_core::Config::load();

    // Held for the lifetime of the process; dropping it stops reporting.
    let _sentry = telemetry::init(&mut config);

    // Set up logging.
    //
    // Composed as a registry rather than the previous `fmt()` one-liner so the
    // Sentry layer can sit alongside the formatter. The important part is the
    // panic hook that `sentry` installs: this binary has ~45 fire-and-forget
    // `tokio::spawn` sites whose JoinHandles are dropped, so until now a panic
    // inside any of them killed the task silently, with no log line and no
    // effect on the exit code.
    let filter = if cli.verbose { "debug" } else { "warn" };
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(filter)),
        )
        .with(tracing_subscriber::fmt::layer().with_target(false))
        .with(sentry::integrations::tracing::layer())
        .init();

    // Auto-start a background mesh node for commands that merely *benefit*
    // from one.
    //
    // `Mesh` and `Contribute` are deliberately excluded: they manage a node
    // explicitly and bind a port themselves. Auto-starting here bound
    // config.mesh.port (7878) first, so `hivebear mesh start` and
    // `hivebear contribute` — whose own defaults are also 7878 — then failed
    // with "Address already in use" against a node this process had just
    // started behind the user's back.
    let needs_mesh = matches!(
        cli.command,
        Commands::Run { .. } | Commands::Quickstart { .. } | Commands::Share { .. }
    ) || {
        #[cfg(feature = "api")]
        {
            matches!(cli.command, Commands::Serve { no_mesh: false, .. })
        }
        #[cfg(not(feature = "api"))]
        {
            false
        }
    };

    // Honour --coordinator before the background node is built. `serve` in
    // particular accepted the flag and then discarded it, so the override
    // silently did nothing.
    if let Some(url) = command_coordinator_override(&cli.command) {
        config.mesh.coordination_server = url;
    }

    if needs_mesh {
        let hw = hivebear_core::profile();
        if let Some(node) = maybe_start_mesh(&config, &hw) {
            let _ = MESH_NODE.set(node);
        }
    }

    match cli.command {
        Commands::Profile => cmd_profile(),
        Commands::Recommend {
            json,
            top,
            community,
            local_only,
        } => cmd_recommend(json, top, community, local_only).await,
        Commands::Benchmark {
            duration,
            model,
            generate_tokens,
            iterations,
            share,
            no_share,
        } => {
            cmd_benchmark(
                duration,
                model,
                generate_tokens,
                iterations,
                share,
                no_share,
            )
            .await
        }
        Commands::Config { action } => cmd_config(action),
        Commands::Run {
            model,
            prompt,
            api,
            port,
            context_length,
            gpu_layers,
            temperature,
            no_auth,
            api_key,
            bind,
        } => {
            cmd_run(
                model,
                prompt,
                api,
                port,
                context_length,
                gpu_layers,
                temperature,
                no_auth,
                api_key,
                bind,
            )
            .await
        }
        Commands::Engines => cmd_engines(),
        Commands::Search { query, limit, json } => {
            registry_commands::cmd_search(query, limit, json).await
        }
        Commands::Install { model, quant, file } => {
            registry_commands::cmd_install(model, quant, file).await
        }
        Commands::List { json } => registry_commands::cmd_list(json).await,
        Commands::Remove { model, yes } => registry_commands::cmd_remove(model, yes).await,
        Commands::Convert { model, to, quant } => {
            registry_commands::cmd_convert(model, to, quant).await
        }
        Commands::Storage { cleanup } => registry_commands::cmd_storage(cleanup).await,
        Commands::ImportOllama { model } => registry_commands::cmd_import_ollama(model).await,
        Commands::Mesh { action } => cmd_mesh(action).await,
        Commands::Contribute {
            port,
            model,
            coordinator,
        } => cmd_contribute(port, model, coordinator).await,
        Commands::Quickstart {
            temperature,
            context_length,
        } => cmd_quickstart(temperature, context_length).await,
        Commands::Account { action } => account_commands::cmd_account(action).await,
        #[cfg(feature = "api")]
        Commands::Serve {
            port,
            model: models,
            no_mesh: _,
            // Applied to `config.mesh.coordination_server` above, before the
            // background mesh node is constructed.
            coordinator: _,
            bind,
            no_auth,
            api_key,
        } => cmd_serve(port, models, no_auth, api_key, bind).await,
        Commands::Share {
            title,
            model,
            max_chatters,
            expires,
            coordinator,
        } => cmd_share(title, model, max_chatters, expires, coordinator).await,
        Commands::Update { check } => cmd_update(check).await,
        Commands::Uninstall { purge, yes } => cmd_uninstall(purge, yes).await,
        Commands::SentryCheck { send } => cmd_sentry_check(send),
    }

    // Graceful mesh shutdown
    if let Some(node) = MESH_NODE.get() {
        let _ = node.stop().await;
    }

    // Most subcommands finish in well under a second — faster than the
    // background transport would otherwise get an event out.
    telemetry::flush();
}

/// `hivebear sentry-check` — report whether crash reporting is active and why.
///
/// Exists because the failure mode being fixed here is a silent one: without a
/// way to ask, "no events in Sentry" is indistinguishable between "nothing has
/// gone wrong" and "reporting was never working".
fn cmd_sentry_check(send: bool) {
    use hivebear_core::telemetry::{
        resolve, DisabledReason, TelemetryDecision, DSN_ENV, TELEMETRY_ENV,
    };

    let config = Config::load();
    let decision = resolve(&config.telemetry);

    println!("{}", "Crash reporting".bold());
    match &decision {
        TelemetryDecision::Enabled { .. } => {
            println!("  status:     {}", "enabled".green());
        }
        TelemetryDecision::Disabled(reason) => {
            println!("  status:     {}", "disabled".yellow());
            let explanation = match reason {
                DisabledReason::EnvOptOut => format!("{TELEMETRY_ENV} is set to a falsey value"),
                DisabledReason::DoNotTrack => "DO_NOT_TRACK is set".to_string(),
                DisabledReason::ConfigOptOut => {
                    "telemetry.enabled = false in the config file".to_string()
                }
                DisabledReason::NoDsn => format!(
                    "no DSN — this is a source build, or {DSN_ENV} is unset. \
                     Official release builds have one compiled in."
                ),
            };
            println!("  reason:     {explanation}");
        }
    }

    println!(
        "  config:    {}",
        hivebear_core::AppPaths::new().config_file.display()
    );
    println!(
        "  install id: {}",
        config
            .telemetry
            .install_id
            .as_deref()
            .unwrap_or("(not yet generated)")
    );
    println!("  opt out:    {TELEMETRY_ENV}=0   (or DO_NOT_TRACK=1)");

    if send {
        println!();
        if telemetry::send_test_event() {
            println!("{}", "Test event sent.".green());
        } else {
            println!(
                "{}",
                "Reporting is disabled, so no test event was sent.".yellow()
            );
        }
    }
}

fn cmd_profile() {
    println!(
        "\n{}",
        "  HiveBear Hardware Profile  ".bold().white().on_blue()
    );
    println!();

    let hw = hivebear_core::profile();
    print_profile(&hw);
}

fn print_profile(hw: &HardwareProfile) {
    // CPU
    println!("{}", "CPU".bold().cyan());
    println!("  Model:       {}", hw.cpu.model_name);
    println!(
        "  Cores:       {} physical, {} logical",
        hw.cpu.physical_cores, hw.cpu.logical_cores
    );
    if !hw.cpu.isa_extensions.is_empty() {
        println!("  Extensions:  {}", hw.cpu.isa_extensions.join(", "));
    }
    if hw.cpu.cache_size_bytes > 0 {
        println!("  Cache:       {}", format_bytes(hw.cpu.cache_size_bytes));
    }
    println!();

    // Memory
    println!("{}", "Memory".bold().cyan());
    println!("  Total:       {}", format_bytes(hw.memory.total_bytes));
    println!("  Available:   {}", format_bytes(hw.memory.available_bytes));
    println!(
        "  Bandwidth:   {:.1} GB/s (estimated)",
        hw.memory.estimated_bandwidth_gbps
    );
    println!();

    // GPUs
    if hw.gpus.is_empty() {
        println!("{}", "GPU".bold().cyan());
        println!("  {}", "No discrete GPU detected".yellow());
    } else {
        for (i, gpu) in hw.gpus.iter().enumerate() {
            println!("{}", format!("GPU {}", i).bold().cyan());
            println!("  Name:        {}", gpu.name);
            println!("  VRAM:        {}", format_bytes(gpu.vram_bytes));
            println!("  API:         {}", gpu.compute_api);
            if let Some(driver) = &gpu.driver_version {
                println!("  Driver:      {}", driver);
            }
        }
    }
    println!();

    // Storage
    println!("{}", "Storage".bold().cyan());
    println!(
        "  Available:   {}",
        format_bytes(hw.storage.available_bytes)
    );
    println!(
        "  Read speed:  {:.0} MB/s (estimated)",
        hw.storage.estimated_read_speed_mbps
    );
    println!();

    // Platform
    println!("{}", "Platform".bold().cyan());
    println!("  OS:          {}", hw.platform.os);
    println!("  Arch:        {}", hw.platform.arch);
    println!(
        "  Power:       {}",
        match &hw.platform.power_source {
            hivebear_core::types::PowerSource::Ac => "AC power".to_string(),
            hivebear_core::types::PowerSource::Battery { charge_percent } =>
                format!("Battery ({}%)", charge_percent),
            hivebear_core::types::PowerSource::Unknown => "Unknown".to_string(),
        }
    );
}

/// Fetch community benchmark data from the coordination server for this hardware.
async fn fetch_community_data(
    config: &Config,
    hw: &hivebear_core::HardwareProfile,
) -> Vec<hivebear_core::CommunityBenchmarkSummary> {
    let fp = hivebear_core::HardwareFingerprint::from_profile(hw);
    let url = format!(
        "{}/benchmarks?gpu_class={}&ram_gb_bucket={}&platform_arch={}",
        config.mesh.coordination_server, fp.gpu_class, fp.ram_gb_bucket, fp.platform_arch
    );

    let client = http_client();
    match client.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => {
            #[derive(serde::Deserialize)]
            struct QueryResponse {
                results: Vec<hivebear_core::CommunityBenchmarkSummary>,
            }
            match resp.json::<QueryResponse>().await {
                Ok(data) => data.results,
                Err(e) => {
                    tracing::debug!("Failed to parse community data: {e}");
                    vec![]
                }
            }
        }
        Ok(resp) => {
            tracing::debug!("Community data fetch returned {}", resp.status());
            vec![]
        }
        Err(e) => {
            tracing::debug!("Failed to fetch community data: {e}");
            vec![]
        }
    }
}

/// Share a real benchmark result to the community leaderboard.
///
/// Anonymous unless the user is logged in. Success and failure are both
/// printed: this used to report failures only at debug level, so a rejected
/// submission looked exactly like a successful one.
async fn share_benchmark_result(
    config: &Config,
    bench: &hivebear_inference::benchmark::ModelBenchmark,
    hw: &hivebear_core::HardwareProfile,
    model_id: &str,
) {
    use hivebear_core::benchmark::submit;

    let submission = submit::build_submission(
        &bench.result,
        hw,
        model_id,
        bench.quantization.as_deref().unwrap_or("unknown"),
        &bench.engine,
        bench.context_length,
    );

    match submit::submit_benchmark(config, &submission).await {
        Ok(()) => {
            println!(
                "  {} See it at {}",
                "Shared!".green().bold(),
                submit::LEADERBOARD_URL.underline()
            );
        }
        Err(e) => {
            eprintln!("  {}: {e}", "Could not share benchmark".red().bold());
        }
    }
}

/// Ask a yes/no question on the terminal. `default` is used for an empty
/// answer or when stdin cannot be read.
fn prompt_yes_no(question: &str, default: bool) -> bool {
    use std::io::Write;

    let hint = if default { "[Y/n]" } else { "[y/N]" };
    print!("{question} {hint} ");
    std::io::stdout().flush().ok();

    let mut answer = String::new();
    if std::io::stdin().read_line(&mut answer).is_err() {
        return default;
    }
    match answer.trim().to_ascii_lowercase().as_str() {
        "" => default,
        "y" | "yes" => true,
        _ => false,
    }
}

async fn cmd_recommend(json: bool, top: Option<usize>, community: bool, local_only: bool) {
    let hw = hivebear_core::profile();
    let mut config = Config::load();

    if let Some(n) = top {
        config.top_n_recommendations = n;
    }

    let use_community = (community || config.share_benchmarks) && !local_only;

    let recs = if use_community {
        let community_data = fetch_community_data(&config, &hw).await;
        hivebear_core::recommender::recommend_with_community(&hw, &config, &community_data)
    } else {
        hivebear_core::recommender::recommend(&hw, &config)
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&recs).unwrap());
        return;
    }

    println!(
        "\n{}",
        "  HiveBear Model Recommendations  "
            .bold()
            .white()
            .on_green()
    );
    println!();

    if recs.is_empty() {
        println!(
            "{}",
            "No models found that can run on this hardware at acceptable speed."
                .yellow()
                .bold()
        );
        println!("Try lowering the minimum tok/s threshold in your config.");
        return;
    }

    println!(
        "Based on: {} | {} RAM | {} available",
        hw.cpu.model_name.bold(),
        format_bytes(hw.memory.total_bytes),
        format_bytes(hw.memory.available_bytes)
    );

    if !hw.gpus.is_empty() {
        for gpu in &hw.gpus {
            println!(
                "          {} | {} VRAM",
                gpu.name.bold(),
                format_bytes(gpu.vram_bytes)
            );
        }
    }

    println!();
    let has_community = recs.iter().any(|r| r.community_tokens_per_sec.is_some());
    print_recommendations(&recs, has_community);
}

fn print_recommendations(recs: &[ModelRecommendation], show_community: bool) {
    // Table header
    if show_community {
        println!(
            "  {:<4} {:<25} {:<10} {:<12} {:<10} {:<12} {:<10} {:<6}",
            "#".bold(),
            "Model".bold(),
            "Quant".bold(),
            "Engine".bold(),
            "Est. tok/s".bold(),
            "Community".bold(),
            "Memory".bold(),
            "Conf.".bold()
        );
        println!("  {}", "-".repeat(92));
    } else {
        println!(
            "  {:<4} {:<25} {:<10} {:<12} {:<10} {:<10} {:<6}",
            "#".bold(),
            "Model".bold(),
            "Quant".bold(),
            "Engine".bold(),
            "Est. tok/s".bold(),
            "Memory".bold(),
            "Conf.".bold()
        );
        println!("  {}", "-".repeat(80));
    }

    for (i, rec) in recs.iter().enumerate() {
        let rank = format!("{}", i + 1);
        let tok_s = format!("{:.1}", rec.estimated_tokens_per_sec);
        let memory = format_bytes(rec.estimated_memory_usage_bytes);
        let confidence = format!("{:.0}%", rec.confidence * 100.0);

        let tok_s_colored = if rec.estimated_tokens_per_sec >= 20.0 {
            tok_s.green()
        } else if rec.estimated_tokens_per_sec >= 10.0 {
            tok_s.yellow()
        } else {
            tok_s.red()
        };

        if show_community {
            let community_str = match (rec.community_tokens_per_sec, rec.community_sample_count) {
                (Some(tok), Some(n)) => format!("{:.1} ({})", tok, n),
                _ => "--".to_string(),
            };
            println!(
                "  {:<4} {:<25} {:<10} {:<12} {:<10} {:<12} {:<10} {:<6}",
                rank,
                rec.model_name,
                rec.quantization.to_string(),
                rec.engine.to_string(),
                tok_s_colored,
                community_str,
                memory,
                confidence
            );
        } else {
            println!(
                "  {:<4} {:<25} {:<10} {:<12} {:<10} {:<10} {:<6}",
                rank,
                rec.model_name,
                rec.quantization.to_string(),
                rec.engine.to_string(),
                tok_s_colored,
                memory,
                confidence
            );
        }

        // Print warnings indented
        for warning in &rec.warnings {
            println!("       {}", format!("  {warning}").yellow());
        }
    }

    println!();
    println!(
        "{}",
        "Tip: Use 'hivebear benchmark' for more accurate performance estimates.".dimmed()
    );
}

async fn cmd_benchmark(
    duration: u32,
    model: Option<String>,
    generate_tokens: u32,
    iterations: u32,
    share: bool,
    no_share: bool,
) {
    println!("\n{}", "  HiveBear Benchmark  ".bold().white().on_magenta());
    println!();

    if let Some(model_id) = model {
        // Real inference benchmark
        use std::path::Path;

        println!(
            "Running {} real inference benchmark(s)...",
            "real".bold().green()
        );
        println!();

        let hw = hivebear_core::profile();
        let model_path_str = registry_commands::resolve_model(&model_id, &hw).await;
        let orchestrator = create_orchestrator(hw.clone());

        let bench_config = hivebear_inference::benchmark::BenchmarkConfig {
            prefill_tokens: 128,
            generate_tokens,
            warmup_runs: 1,
            iterations,
        };

        println!("Loading model: {}", model_id.bold());
        println!(
            "Config: {} prefill tokens, {} generate tokens, {} warmup, {} iteration(s)",
            bench_config.prefill_tokens,
            bench_config.generate_tokens,
            bench_config.warmup_runs,
            bench_config.iterations
        );
        println!();

        // A model given as a file path would otherwise be submitted as that
        // path, which carries the user's home directory onto a public page.
        let leaderboard_id = if Path::new(&model_id).exists() {
            Path::new(&model_id)
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| model_id.clone())
        } else {
            model_id.clone()
        };

        match hivebear_inference::benchmark::benchmark_model_file(
            &orchestrator,
            Path::new(&model_path_str),
            &leaderboard_id,
            &bench_config,
        )
        .await
        {
            Ok(bench) => {
                let result = &bench.result;
                println!("{}", "Results".bold().cyan());
                println!("  Model:            {}", result.model_used);
                println!("  Engine:           {}", bench.engine);
                println!(
                    "  Quantization:     {}",
                    bench.quantization.as_deref().unwrap_or("unknown")
                );
                println!(
                    "  Type:             {}",
                    result.benchmark_type.bold().green()
                );
                println!("  Tokens generated: {}", result.tokens_generated);
                println!("  Time to 1st tok:  {} ms", result.time_to_first_token_ms);
                println!(
                    "  Generate tok/s:   {}",
                    format!("{:.1}", result.tokens_per_sec).bold()
                );
                if let Some(prefill) = result.prompt_eval_tokens_per_sec {
                    println!("  Prefill tok/s:    {:.1}", prefill);
                }
                println!("  Total duration:   {} ms", result.total_duration_ms);
                if result.peak_memory_bytes > 0 {
                    println!(
                        "  Peak memory:      {}",
                        hivebear_core::types::format_bytes(result.peak_memory_bytes)
                    );
                }
                println!();

                // Community sharing. Consent is explicit: a flag, the config
                // setting, or a yes at the prompt. Without a terminal to ask
                // on, nothing is shared unless the user already opted in.
                let mut config = Config::load();
                let should_share = if no_share {
                    false
                } else if share || config.share_benchmarks {
                    true
                } else if std::io::IsTerminal::is_terminal(&std::io::stdin()) {
                    let yes = prompt_yes_no(
                        "Share this result anonymously to the community leaderboard at hivebear.com/benchmarks?",
                        true,
                    );
                    if yes && prompt_yes_no("Always share benchmark results?", false) {
                        config.share_benchmarks = true;
                        match config.save() {
                            Ok(()) => println!(
                                "  {}",
                                "Saved. Turn off with 'share_benchmarks = false' in config."
                                    .dimmed()
                            ),
                            Err(e) => eprintln!("  {}: {e}", "Could not save config".yellow()),
                        }
                    }
                    yes
                } else {
                    println!(
                        "  {}",
                        "Tip: add --share to put this result on hivebear.com/benchmarks.".dimmed()
                    );
                    false
                };

                if should_share {
                    share_benchmark_result(&config, &bench, &hw, &leaderboard_id).await;
                }
            }
            Err(e) => {
                eprintln!("{}: {e}", "Benchmark failed".red().bold());
                std::process::exit(1);
            }
        }
    } else {
        // Synthetic benchmark (fallback)
        println!("Running {duration}s {} benchmark...", "synthetic".yellow());
        println!(
            "{}",
            "Tip: Use 'hivebear benchmark --model <name>' for real inference benchmarks.".dimmed()
        );
        println!();

        let result =
            hivebear_core::benchmark::run_benchmark(hivebear_core::types::ProfileMode::Benchmark {
                duration_secs: duration,
            });

        match result {
            Some(result) => {
                let report = hivebear_core::benchmark::report::format_report(&result);
                println!("{report}");
            }
            None => {
                println!("{}", "Benchmark could not be completed.".red());
            }
        }
    }
}

fn cmd_config(action: ConfigAction) {
    let paths = hivebear_core::config::paths::AppPaths::new();

    match action {
        ConfigAction::Show => {
            let config = Config::load();
            println!("{}", toml::to_string_pretty(&config).unwrap());
        }
        ConfigAction::Path => {
            println!("{}", paths.config_file.display());
        }
        ConfigAction::Reset => {
            let config = Config::default();
            match config.save() {
                Ok(()) => println!("{}", "Configuration reset to defaults.".green()),
                Err(e) => eprintln!("{}: {e}", "Failed to save config".red()),
            }
        }
    }
}

fn generate_api_key() -> String {
    format!(
        "op-{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    )
}

#[allow(clippy::too_many_arguments)]
async fn cmd_run(
    model: String,
    prompt: Option<String>,
    api: bool,
    port: u16,
    context_length: u32,
    gpu_layers: Option<u32>,
    temperature: f32,
    no_auth: bool,
    cli_api_key: Option<String>,
    bind: Option<String>,
) {
    use std::io::Write;
    use std::path::Path;

    println!("\n{}", "  HiveBear Inference  ".bold().white().on_blue());
    println!();

    let hw = hivebear_core::profile();

    // Check if this is a cloud model (e.g., "openai/gpt-4o", "groq/llama-3.1-70b", etc.)
    #[cfg(feature = "cloud")]
    let is_cloud = hivebear_inference::engine::cloud::registry::is_cloud_model(&model);
    #[cfg(not(feature = "cloud"))]
    let is_cloud = false;

    let config = hivebear_core::config::Config::load();
    let orchestrator = Orchestrator::with_config(hw.clone(), &config);

    println!("Loading model: {}", model.bold());

    let handle = if is_cloud {
        #[cfg(feature = "cloud")]
        {
            match orchestrator.load_cloud(&model).await {
                Ok(h) => {
                    println!("{}", format!("  Engine: Cloud | Model: {}", model).dimmed());
                    println!();
                    h
                }
                Err(e) => {
                    eprintln!("{}: {e}", "Failed to load cloud model".red().bold());
                    return;
                }
            }
        }
        #[cfg(not(feature = "cloud"))]
        {
            eprintln!(
                "{}",
                "Cloud inference not available: build with --features cloud"
                    .red()
                    .bold()
            );
            return;
        }
    } else {
        // Resolve model ID through registry if it's not a file path
        let model = registry_commands::resolve_model(&model, &hw).await;

        let config = LoadConfig {
            context_length,
            offload: hivebear_inference::OffloadConfig {
                gpu_layers,
                auto: gpu_layers.is_none(),
                ..Default::default()
            },
            ..Default::default()
        };

        let model_path = Path::new(&model);

        match orchestrator.load(model_path, &config).await {
            Ok(h) => {
                println!(
                    "{}",
                    format!(
                        "  Engine: {} | Context: {} tokens",
                        h.engine, context_length
                    )
                    .dimmed()
                );
                if let Some(layers) = gpu_layers {
                    println!("{}", format!("  GPU layers: {layers}").dimmed());
                }
                println!();
                h
            }
            Err(e) => {
                eprintln!("{}: {e}", "Failed to load model".red().bold());
                return;
            }
        }
    };

    if api {
        #[cfg(feature = "api")]
        {
            let mut config = Config::load();

            let resolved_key = if no_auth {
                None
            } else if let Some(key) = cli_api_key {
                Some(key)
            } else if let Some(key) = config.api.api_key.clone() {
                Some(key)
            } else {
                // Auto-generate and save
                let key = generate_api_key();
                config.api.api_key = Some(key.clone());
                if let Err(e) = config.save() {
                    eprintln!("Warning: could not save generated API key: {e}");
                }
                Some(key)
            };

            let bind_addr = bind.as_deref().unwrap_or(&config.api.bind_address);

            // API server mode
            let model_name = if is_cloud {
                model.clone()
            } else {
                Path::new(&model)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown")
                    .to_string()
            };
            println!(
                "{}",
                format!("Starting API server on {bind_addr}:{port}...").green()
            );
            api::start_server_single(
                orchestrator,
                handle,
                model_name,
                port,
                resolved_key,
                bind_addr,
                &config.api.cors_origins,
            )
            .await;
            return;
        }
        #[cfg(not(feature = "api"))]
        {
            eprintln!(
                "{}",
                "API server not available: build with --features api"
                    .red()
                    .bold()
            );
            return;
        }
    }

    if let Some(prompt_text) = prompt {
        // Single prompt mode
        let req = GenerateRequest {
            messages: vec![ChatMessage::user_text(&prompt_text)],
            sampling: SamplingParams {
                temperature,
                ..Default::default()
            },
            model_name: Some(model.clone()),
            ..Default::default()
        };

        match orchestrator.stream(&handle, &req) {
            Ok(mut stream) => {
                let mut got_tokens = false;
                while let Some(result) = stream.next().await {
                    match result {
                        Ok(token) => {
                            print!("{}", token.text);
                            std::io::stdout().flush().ok();
                            got_tokens = true;
                        }
                        Err(e) => {
                            eprintln!("\n{}: {e}", "Generation error".red());
                            break;
                        }
                    }
                }
                println!();
                if got_tokens {
                    // Awaited, not spawned: the process exits right after this.
                    // Once per install, with a 3s cap, and a no-op if opted out.
                    hivebear_core::usage::send_usage_event_once(
                        hivebear_core::usage::EVENT_FIRST_INFERENCE,
                    )
                    .await;
                }
            }
            Err(e) => {
                eprintln!("{}: {e}", "Stream error".red());
            }
        }
    } else {
        // Interactive chat mode
        println!("{}", "Ready. Type your message, or /quit to exit.".green());
        println!();

        let mut history: Vec<ChatMessage> = Vec::new();
        let mut reported_first_inference = false;

        loop {
            print!("{} ", ">".bold().cyan());
            std::io::stdout().flush().ok();

            let mut input = String::new();
            if std::io::stdin().read_line(&mut input).is_err() {
                break;
            }

            let input = input.trim();
            if input.is_empty() {
                continue;
            }
            if input == "/quit" || input == "/exit" || input == "/q" {
                println!("Goodbye!");
                break;
            }

            history.push(ChatMessage::user_text(input));

            let req = GenerateRequest {
                messages: history.clone(),
                sampling: SamplingParams {
                    temperature,
                    ..Default::default()
                },
                model_name: Some(model.clone()),
                ..Default::default()
            };

            let mut response_text = String::new();
            match orchestrator.stream(&handle, &req) {
                Ok(mut stream) => {
                    while let Some(result) = stream.next().await {
                        match result {
                            Ok(token) => {
                                print!("{}", token.text);
                                std::io::stdout().flush().ok();
                                response_text.push_str(&token.text);
                            }
                            Err(e) => {
                                eprintln!("\n{}: {e}", "Generation error".red());
                                break;
                            }
                        }
                    }
                    println!("\n");
                }
                Err(e) => {
                    eprintln!("{}: {e}", "Stream error".red());
                    continue;
                }
            }

            if !reported_first_inference && !response_text.is_empty() {
                reported_first_inference = true;
                tokio::spawn(hivebear_core::usage::send_usage_event_once(
                    hivebear_core::usage::EVENT_FIRST_INFERENCE,
                ));
            }

            history.push(ChatMessage::assistant(response_text));
        }
    }

    // Cleanup
    if let Err(e) = orchestrator.unload(&handle).await {
        tracing::warn!("Failed to unload model: {e}");
    }
}

/// `hivebear serve` — persistent multi-model API server (Ollama + OpenAI compatible).
///
/// Unlike `hivebear run --api` which requires specifying a model upfront,
/// `serve` starts empty and downloads/loads models on demand when API
/// requests arrive — matching Ollama's behavior exactly.
#[cfg(feature = "api")]
async fn cmd_serve(
    port: u16,
    preload_models: Vec<String>,
    no_auth: bool,
    cli_api_key: Option<String>,
    bind: String,
) {
    use std::collections::HashMap;

    println!("\n{}", "  HiveBear Serve  ".bold().white().on_blue());
    println!();
    println!("{}", "Ollama + OpenAI compatible API server".dimmed());
    println!(
        "{}",
        format!("Listening on http://{}:{}", bind, port).green()
    );
    println!();

    let hw = hivebear_core::profile();
    let config = Config::load();
    let orchestrator = create_orchestrator(hw.clone());

    // Pre-load any specified models
    let mut models = HashMap::new();
    let mut default_model = None;

    if !preload_models.is_empty() {
        let registry_models = preload_models.clone();
        let model_path_resolver = registry_commands::resolve_model;

        for model_id in &registry_models {
            println!("Pre-loading: {}", model_id.bold());
            let resolved = model_path_resolver(model_id, &hw).await;
            let load_config = hivebear_inference::LoadConfig {
                context_length: 4096,
                offload: hivebear_inference::OffloadConfig {
                    auto: true,
                    ..Default::default()
                },
                ..Default::default()
            };
            match orchestrator
                .load(std::path::Path::new(&resolved), &load_config)
                .await
            {
                Ok(handle) => {
                    if default_model.is_none() {
                        default_model = Some(model_id.clone());
                    }
                    models.insert(model_id.clone(), handle);
                    println!("  {} {}", "✓".green(), model_id);
                }
                Err(e) => {
                    eprintln!("  {} {} — {}", "✗".red(), model_id, e);
                }
            }
        }
        println!();
    }

    // Resolve API key
    let resolved_key = if no_auth {
        None
    } else if let Some(key) = cli_api_key {
        Some(key)
    } else if let Some(key) = config.api.api_key.clone() {
        Some(key)
    } else {
        let key = generate_api_key();
        let mut save_config = config.clone();
        save_config.api.api_key = Some(key.clone());
        if let Err(e) = save_config.save() {
            eprintln!("Warning: could not save generated API key: {e}");
        }
        Some(key)
    };

    if preload_models.is_empty() {
        println!(
            "{}",
            "No models pre-loaded. Models will be downloaded on first request.".dimmed()
        );
        println!(
            "{}",
            "Tip: use --model <name> to pre-load models at startup.".dimmed()
        );
        println!();
    }

    println!(
        "{}",
        "Point your Ollama-compatible tools to this server:".dimmed()
    );
    println!(
        "  {}",
        format!("OLLAMA_HOST=http://{}:{}", bind, port).bold()
    );
    println!();

    api::start_server(api::ServerConfig {
        orchestrator,
        models,
        default_model,
        port,
        api_key: resolved_key,
        bind_address: bind,
        cors_origins: config.api.cors_origins.clone(),
        with_registry: true,
    })
    .await;
}

/// `hivebear share` — create a shareable link for your hive.
async fn cmd_share(
    title: Option<String>,
    _model: Option<String>,
    _max_chatters: u32,
    _expires: String,
    coordinator: Option<String>,
) {
    let config = Config::load();
    let coordinator_url = coordinator.unwrap_or_else(|| config.mesh.coordination_server.clone());

    println!("\n{}", "  HiveBear Share  ".bold().white().on_green());
    println!();

    // Check if mesh is running
    let Some(_node) = MESH_NODE.get() else {
        eprintln!(
            "{}",
            "Mesh is not running. Start a mesh node first with `hivebear contribute`."
                .red()
                .bold()
        );
        eprintln!(
            "{}",
            "Then run `hivebear share` to create a shareable link.".dimmed()
        );
        return;
    };

    // TODO: Implement Hive Link creation via coordination server API
    // For now, print a placeholder showing the intended flow
    let title_str = title.unwrap_or_else(|| "My Hive".to_string());
    println!("Creating Hive Link: {}", title_str.bold());
    println!("Coordinator: {}", coordinator_url.dimmed());
    println!();
    eprintln!(
        "{}",
        "Hive Links require the coordination server to support the /api/hive-links endpoint."
            .yellow()
    );
    eprintln!(
        "{}",
        "This feature will be fully functional once the coordination server is updated.".dimmed()
    );
}

fn cmd_engines() {
    println!(
        "\n{}",
        "  HiveBear Inference Engines  ".bold().white().on_cyan()
    );
    println!();

    let registry = hivebear_inference::EngineRegistry::new();

    println!(
        "  {:<15} {:<12} {:<30}",
        "Engine".bold(),
        "Available".bold(),
        "Formats".bold()
    );
    println!("  {}", "-".repeat(60));

    for backend in registry.all_backends() {
        let name = backend.name();
        if name == "Dummy" {
            continue; // Skip test-only backend
        }

        let available = if backend.is_available() {
            "yes".green().to_string()
        } else {
            "no".red().to_string()
        };

        let formats: Vec<String> = backend
            .supported_formats()
            .iter()
            .map(|f| f.to_string())
            .collect();

        println!(
            "  {:<15} {:<12} {:<30}",
            name,
            available,
            formats.join(", ")
        );

        if backend.supports_grammar() {
            println!("  {}", "  Supports grammar-constrained decoding".dimmed());
        }
    }
    println!();
}

async fn cmd_quickstart(temperature: f32, context_length: u32) {
    use std::io::Write;
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    // ── Banner ──────────────────────────────────────────────────────
    println!();
    let banner = r#"
  _   _ _          ____
 | | | (_)_   ____|  _ \ ___  __ _ _ __
 | |_| | \ \ / / _ \ |_) / _ \/ _` | '__|
 |  _  | |\ V /  __/  _ <  __/ (_| | |
 |_| |_|_| \_/ \___|_| \_\___|\__,_|_|

        ▓█▓   ▓█▓   ▓█▓   ▓█▓
       ▓███▓ ▓███▓ ▓███▓ ▓███▓
        ▓█▓   ▓█▓   ▓█▓   ▓█▓

          ▓███████████████▓
        ▓███████████████████▓
       ▓█████████████████████▓
      ▓███████████████████████▓
      ▓███████████████████████▓
      ▓███████████████████████▓
       ▓█████████████████████▓
        ▓███████████████████▓
          ▓███████████████▓
"#;
    for line in banner.lines() {
        println!("{}", line.bold().truecolor(232, 141, 42)); // #E88D2A
    }
    println!(
        "  {}",
        "AI that fits your machine.".bold().truecolor(232, 141, 42)
    );
    println!();

    // ── Step 1: Profile hardware ────────────────────────────────────
    let sp = indicatif::ProgressBar::new_spinner();
    sp.set_style(indicatif::ProgressStyle::with_template("{spinner:.green} {msg}").unwrap());
    sp.set_message(format!(
        "{} Sniffing your hardware...",
        "Step 1/4".bold().cyan()
    ));
    sp.enable_steady_tick(std::time::Duration::from_millis(80));
    let hw = hivebear_core::profile();
    sp.finish_and_clear();
    println!(
        "  {}  {} ({} cores)",
        "CPU".dimmed(),
        hw.cpu.model_name.bold(),
        hw.cpu.physical_cores
    );
    println!(
        "  {}  {} available",
        "RAM".dimmed(),
        format_bytes(hw.memory.available_bytes)
    );
    if !hw.gpus.is_empty() {
        for gpu in &hw.gpus {
            println!(
                "  {}  {} ({} VRAM)",
                "GPU".dimmed(),
                gpu.name.bold(),
                format_bytes(gpu.vram_bytes)
            );
        }
    } else {
        println!(
            "  {}  {}",
            "GPU".dimmed(),
            "None (CPU-only inference)".yellow()
        );
        println!(
            "  {}",
            "Tip: A GPU with 4+ GB VRAM would significantly speed up inference.".dimmed()
        );
    }

    // Detect Ollama models
    let ollama = hivebear_registry::registry::ollama_lib::OllamaSource::new();
    if ollama.is_available() {
        if let Ok(ollama_models) = ollama.search("", 50).await {
            if !ollama_models.is_empty() {
                println!(
                    "  {}  Found {} model(s) in your Ollama installation.",
                    "🦙".dimmed(),
                    ollama_models.len()
                );
                println!(
                    "  {}",
                    "  Import them with: hivebear import-ollama".dimmed()
                );
            }
        }
    }
    println!();

    // ── Step 2: Get recommendations ─────────────────────────────────
    let sp = indicatif::ProgressBar::new_spinner();
    sp.set_style(indicatif::ProgressStyle::with_template("{spinner:.green} {msg}").unwrap());
    sp.set_message(format!(
        "{} Finding the best model for your device...",
        "Step 2/4".bold().cyan()
    ));
    sp.enable_steady_tick(std::time::Duration::from_millis(80));
    let config = Config::load();
    let recs = hivebear_core::recommender::recommend(&hw, &config);
    sp.finish_and_clear();

    if recs.is_empty() {
        eprintln!(
            "{}",
            "No models found that can run on this hardware at acceptable speed."
                .red()
                .bold()
        );
        eprintln!(
            "{}",
            "Try lowering the minimum tok/s threshold in your config.".dimmed()
        );
        return;
    }

    let top = &recs[0];
    println!(
        "\n  {} {} ({}) via {}",
        "Beary best match!".bold().green(),
        top.model_name.bold(),
        top.quantization,
        top.engine,
    );
    println!(
        "  {} est. {:.1} tok/s, {}",
        "  ".dimmed(),
        top.estimated_tokens_per_sec,
        format_bytes(top.estimated_memory_usage_bytes)
    );
    if !top.warnings.is_empty() {
        for w in &top.warnings {
            println!("  {}", format!("  ⚠ {w}").yellow());
        }
    }
    println!();

    // ── Step 3: Install model if needed ──────────────────────────────
    println!("{} Preparing model...", "Step 3/4".bold().cyan());

    let paths = hivebear_core::config::paths::AppPaths::new();
    let registry = match hivebear_registry::Registry::new(&config, &paths).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{}: {e}", "Failed to initialize registry".red().bold());
            return;
        }
    };

    // Check if already installed — skip download entirely
    let already_installed = if let Ok(Some(meta)) = registry.get(&top.model_id).await {
        meta.installed.is_some()
    } else {
        false
    };

    if already_installed {
        println!("  {}", "Already installed — skipping download.".green());
    } else {
        println!("  Downloading {}...", top.model_name.bold());

        let pb = Arc::new(Mutex::new(indicatif::ProgressBar::new(0)));
        pb.lock().unwrap().set_style(
            indicatif::ProgressStyle::default_bar()
                .template("{spinner:.green} [{bar:40.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, {eta})")
                .unwrap()
                .progress_chars("=>-"),
        );

        let pb_clone = Arc::clone(&pb);
        let progress_cb = move |progress: hivebear_registry::download::DownloadProgress| {
            let bar = pb_clone.lock().unwrap();
            if let Some(total) = progress.total_bytes {
                bar.set_length(total);
            }
            bar.set_position(progress.bytes_downloaded);
        };

        match registry
            .install(&top.model_id, None, None, Some(&progress_cb))
            .await
        {
            Ok(installed) => {
                pb.lock().unwrap().finish_and_clear();
                println!(
                    "  {} {} ({})",
                    "Installed!".green(),
                    installed.filename,
                    format_bytes(installed.size_bytes)
                );
            }
            Err(hivebear_registry::RegistryError::AlreadyInstalled(_)) => {
                pb.lock().unwrap().finish_and_clear();
                println!("  {}", "Already installed.".green());
            }
            Err(e) => {
                pb.lock().unwrap().finish_and_clear();
                eprintln!("{}: {e}", "Installation failed".red().bold());
                std::process::exit(1);
            }
        }
    }

    let model_path = registry_commands::resolve_model(&top.model_id, &hw).await;
    println!();

    // ── Step 4: Load and chat ────────────────────────────────────────
    let sp = indicatif::ProgressBar::new_spinner();
    sp.set_style(indicatif::ProgressStyle::with_template("{spinner:.green} {msg}").unwrap());
    sp.set_message(format!("{} Loading model...", "Step 4/4".bold().cyan()));
    sp.enable_steady_tick(std::time::Duration::from_millis(80));

    let orchestrator = create_orchestrator(hw.clone());
    let load_config = LoadConfig {
        context_length,
        offload: hivebear_inference::OffloadConfig {
            auto: true,
            ..Default::default()
        },
        ..Default::default()
    };

    let handle = match orchestrator
        .load(Path::new(&model_path), &load_config)
        .await
    {
        Ok(h) => {
            sp.finish_and_clear();
            println!(
                "{}",
                format!(
                    "  Engine: {} | Context: {} tokens",
                    h.engine, context_length
                )
                .dimmed()
            );
            h
        }
        Err(e) => {
            sp.finish_and_clear();
            eprintln!("{}: {e}", "Failed to load model".red().bold());
            return;
        }
    };

    println!();
    println!("  {}", "Your hive is ready!".bold().green());
    println!("  {}", "Type your message, or /quit to exit.".dimmed());
    println!();

    let mut history: Vec<ChatMessage> = Vec::new();
    let mut first_reply = true;

    loop {
        print!("{} ", "🐻>".bold().truecolor(232, 141, 42));
        std::io::stdout().flush().ok();

        let mut input = String::new();
        if std::io::stdin().read_line(&mut input).is_err() {
            break;
        }

        let input = input.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/quit" || input == "/exit" || input == "/q" {
            println!("Goodbye!");
            break;
        }

        history.push(ChatMessage::user_text(input));

        let req = GenerateRequest {
            messages: history.clone(),
            sampling: SamplingParams {
                temperature,
                ..Default::default()
            },
            model_name: Some(top.model_id.clone()),
            ..Default::default()
        };

        let mut response_text = String::new();
        match orchestrator.stream(&handle, &req) {
            Ok(mut stream) => {
                while let Some(result) = stream.next().await {
                    match result {
                        Ok(token) => {
                            print!("{}", token.text);
                            std::io::stdout().flush().ok();
                            response_text.push_str(&token.text);
                        }
                        Err(e) => {
                            eprintln!("\n{}: {e}", "Generation error".red());
                            break;
                        }
                    }
                }
                println!("\n");
            }
            Err(e) => {
                eprintln!("{}: {e}", "Stream error".red());
                continue;
            }
        }

        history.push(ChatMessage::assistant(response_text));

        if first_reply {
            first_reply = false;
            println!(
                "  {}",
                "Tip: Run `hivebear contribute` to share your idle compute with the hive.".dimmed()
            );
            println!();
        }
    }

    if let Err(e) = orchestrator.unload(&handle).await {
        tracing::warn!("Failed to unload model: {e}");
    }
}

async fn cmd_mesh(action: MeshAction) {
    use std::sync::Arc;

    println!("\n{}", "  HiveBear P2P Mesh  ".bold().white().on_magenta());
    println!();

    let config = hivebear_core::Config::load();
    let hw = hivebear_core::profile();

    match action {
        MeshAction::Start { port } => {
            let tier = hivebear_mesh::MeshTier::from_str_lossy(&config.mesh.tier);

            // Load or generate persistent identity
            let paths = hivebear_core::config::paths::AppPaths::new();
            let identity_path = paths.data_dir.join("node_identity.key");
            let identity = match hivebear_mesh::NodeIdentity::load_or_generate(&identity_path) {
                Ok(id) => id,
                Err(e) => {
                    eprintln!("{}: {e}", "Failed to load node identity".red().bold());
                    return;
                }
            };

            let security_mode = hivebear_mesh::MeshSecurityMode::default();
            let transport = Arc::new(hivebear_mesh::transport::quic::QuicTransport::new(
                identity.node_id.clone(),
                security_mode,
                None,
            ));
            let discovery = Arc::new(
                hivebear_mesh::discovery::server::CoordinationServerClient::with_identity(
                    config.mesh.coordination_server.clone(),
                    std::sync::Arc::new(identity.clone()),
                ),
            );

            let reputation_path = Some(paths.data_dir.join("reputation.json"));
            let node = Arc::new(hivebear_mesh::MeshNode::with_identity(
                identity,
                transport.clone(),
                discovery,
                tier,
                reputation_path,
            ));

            let listen_addr: std::net::SocketAddr = format!("0.0.0.0:{port}").parse().unwrap();

            let local_info = hivebear_mesh::PeerInfo {
                node_id: node.local_id.clone(),
                hardware: hw.clone(),
                available_memory_bytes: hw.memory.available_bytes,
                available_vram_bytes: hw.gpus.iter().map(|g| g.vram_bytes).sum(),
                network_bandwidth_mbps: 100.0, // Default estimate
                latency_ms: None,
                tier,
                reputation_score: 1.0,
                addr: listen_addr,
                external_addr: None,
                nat_type: hivebear_mesh::nat::NatType::Unknown,
                latency_map: std::collections::HashMap::new(),
                serving_model_id: None,
                swarm_id: None,
                draft_capability: None,
            };

            match node.start(listen_addr, local_info).await {
                Ok(()) => {
                    // Start background maintenance (heartbeat, discovery, health checks)
                    node.start_maintenance();

                    println!(
                        "{}",
                        format!(
                            "Mesh node started. Peer ID: {} | Listening on port {}",
                            node.local_id, port
                        )
                        .green()
                    );

                    // Listening locally and being reachable by other peers are
                    // different things. Saying "started" for both is how users
                    // ended up believing they had joined a hive they could not
                    // reach.
                    if node.is_registered() {
                        println!("{}", "Registered with the coordination server.".green());
                    } else {
                        println!(
                            "{}",
                            "Not registered with the coordination server — other peers \
                             cannot discover this node yet. Retrying in the background."
                                .yellow()
                        );
                    }
                    println!(
                        "{}",
                        format!(
                            "Tier: {} | Hardware: {} RAM",
                            tier,
                            hivebear_core::types::format_bytes(hw.memory.total_bytes)
                        )
                        .dimmed()
                    );
                    println!(
                        "{}",
                        format!("Coordination server: {}", config.mesh.coordination_server)
                            .dimmed()
                    );
                    println!();
                    println!("Press Ctrl+C to stop.");

                    // Keep running until interrupted
                    tokio::signal::ctrl_c().await.ok();
                    println!("\nShutting down...");
                    if let Err(e) = node.stop().await {
                        eprintln!("{}: {e}", "Failed to stop cleanly".red());
                    }
                    println!("{}", "Mesh node stopped.".green());
                }
                Err(e) => {
                    eprintln!("{}: {e}", "Failed to start mesh node".red().bold());
                }
            }
        }
        MeshAction::Status => {
            // Show mesh configuration
            println!("{}", "Mesh Configuration".bold().cyan());
            println!(
                "  Enabled:      {}",
                if config.mesh.enabled {
                    "yes".green()
                } else {
                    "no".yellow()
                }
            );
            println!("  Port:         {}", config.mesh.port);
            println!("  Tier:         {}", config.mesh.tier);
            println!(
                "  Contribution: {:.0}% of resources",
                config.mesh.max_contribution_percent * 100.0
            );
            println!(
                "  Verification: {:.0}% of tokens",
                config.mesh.verification_rate * 100.0
            );
            println!();

            // Show local hardware summary
            println!("{}", "Local Hardware".bold().cyan());
            println!(
                "  CPU:    {} ({} cores)",
                hw.cpu.model_name, hw.cpu.physical_cores
            );
            println!(
                "  RAM:    {} available",
                hivebear_core::types::format_bytes(hw.memory.available_bytes)
            );
            if !hw.gpus.is_empty() {
                for gpu in &hw.gpus {
                    println!(
                        "  GPU:    {} ({} VRAM)",
                        gpu.name,
                        hivebear_core::types::format_bytes(gpu.vram_bytes)
                    );
                }
            } else {
                println!("  GPU:    {}", "None detected".yellow());
            }
            println!();

            println!(
                "{}",
                "Tip: Run 'hivebear mesh start' to join the mesh network.".dimmed()
            );
        }
        MeshAction::Run {
            model,
            prompt,
            context_length,
            temperature,
        } => {
            cmd_mesh_run(model, prompt, context_length, temperature, hw).await;
        }
        MeshAction::Stop => {
            println!("Sending stop signal to running mesh node...");
            println!();
            println!(
                "{}",
                "Note: The mesh node must be running in another terminal.\n\
                 Use Ctrl+C in that terminal, or implement the daemon + signal \n\
                 protocol for remote stop."
                    .dimmed()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Mesh inference handler: bridges mesh protocol to local Orchestrator
// ---------------------------------------------------------------------------

/// Implementation of `MeshInferenceHandler` that uses the local
/// `Orchestrator` to run inference. This is what a worker node uses
/// to actually generate tokens when a peer sends an inference request.
struct CliInferenceHandler {
    orchestrator: std::sync::Arc<Orchestrator>,
    handle: std::sync::Arc<hivebear_inference::ModelHandle>,
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait::async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait::async_trait(?Send))]
impl hivebear_mesh::MeshInferenceHandler for CliInferenceHandler {
    async fn handle_inference(
        &self,
        model_id: &str,
        messages_json: &str,
        max_tokens: u32,
        temperature: f32,
    ) -> std::result::Result<
        std::pin::Pin<Box<dyn futures::Stream<Item = std::result::Result<String, String>> + Send>>,
        String,
    > {
        let messages: Vec<ChatMessage> =
            serde_json::from_str(messages_json).map_err(|e| format!("Bad messages JSON: {e}"))?;

        let req = GenerateRequest {
            messages,
            max_tokens,
            sampling: SamplingParams {
                temperature,
                ..Default::default()
            },
            model_name: Some(model_id.to_string()),
            ..Default::default()
        };

        let stream = self
            .orchestrator
            .stream(&self.handle, &req)
            .map_err(|e| format!("Stream error: {e}"))?;

        // Map Token stream -> String stream
        let string_stream = stream.map(|result| match result {
            Ok(token) => Ok(token.text),
            Err(e) => Err(format!("Generation error: {e}")),
        });

        Ok(Box::pin(string_stream))
    }
}

// ---------------------------------------------------------------------------
// `hivebear mesh run` implementation
// ---------------------------------------------------------------------------

async fn cmd_mesh_run(
    model: String,
    prompt: Option<String>,
    context_length: u32,
    temperature: f32,
    hw: hivebear_core::HardwareProfile,
) {
    use std::io::Write;
    use std::path::Path;
    use std::sync::Arc;

    // Resolve the model (file path or registry ID)
    let model_path_str = registry_commands::resolve_model(&model, &hw).await;
    let model_path = Path::new(&model_path_str);

    if !model_path.exists() {
        eprintln!(
            "{}: Model not found at '{}'",
            "Error".red().bold(),
            model_path_str
        );
        eprintln!(
            "{}",
            "Install a model first with 'hivebear install <model>'".dimmed()
        );
        return;
    }

    // ── Attempt peer discovery ──────────────────────────────────────

    let config = hivebear_core::Config::load();
    let discovery = Arc::new(
        hivebear_mesh::discovery::server::CoordinationServerClient::new(
            config.mesh.coordination_server.clone(),
        ),
    );
    let peers = discovery.find_peers("", 0).await.unwrap_or_default();

    if !peers.is_empty() {
        println!(
            "{} {} peer(s) available — routing inference to best peer",
            "Mesh:".bold().magenta(),
            peers.len()
        );

        // Pick the best peer (first available with the model)
        let best_peer = &peers[0];
        let peer_addr = best_peer.addr;

        // Create identity and QUIC transport for the client side
        let paths = hivebear_core::config::paths::AppPaths::new();
        let identity_path = paths.data_dir.join("node_identity.key");
        let identity = hivebear_mesh::NodeIdentity::load_or_generate(&identity_path)
            .unwrap_or_else(|_| hivebear_mesh::NodeIdentity::generate());
        let security_mode = hivebear_mesh::MeshSecurityMode::default();
        let tofu_pins = Some(paths.data_dir.join("tofu_pins.json"));
        let transport: Arc<dyn hivebear_mesh::transport::MeshTransport> =
            Arc::new(hivebear_mesh::transport::quic::QuicTransport::new(
                identity.node_id.clone(),
                security_mode,
                tofu_pins,
            ));

        // QuicTransport::connect requires an endpoint, and only listen()
        // creates one — without this, connect() returned "Not listening"
        // 100% of the time, so `hivebear mesh run` always fell back to local
        // inference, which is the exact opposite of what the command is for.
        // Bind an ephemeral port: we are dialling out, so the number does not
        // matter and must not collide with a node that may already own 7878.
        let client_addr: std::net::SocketAddr = "0.0.0.0:0".parse().expect("valid bind address");
        let connect_result = match transport.listen(client_addr).await {
            Ok(()) => transport.connect(peer_addr).await,
            Err(e) => Err(hivebear_mesh::MeshError::Transport(format!(
                "could not open a local mesh endpoint: {e}"
            ))),
        };

        // Connect to the peer
        match connect_result {
            Ok(peer_id) => {
                println!(
                    "{} Connected to peer {} at {}",
                    "Mesh:".bold().magenta(),
                    &peer_id.to_hex()[..12],
                    peer_addr
                );

                // Build messages JSON
                let messages = if let Some(ref prompt_text) = prompt {
                    vec![ChatMessage::user_text(prompt_text)]
                } else {
                    println!(
                        "{}",
                        "Mesh interactive mode: type your message, or /quit to exit.".green()
                    );
                    println!();

                    // Interactive loop over the mesh
                    let mut history: Vec<ChatMessage> = Vec::new();
                    loop {
                        print!("{} ", "mesh>".bold().magenta());
                        std::io::stdout().flush().ok();

                        let mut input = String::new();
                        if std::io::stdin().read_line(&mut input).is_err() {
                            break;
                        }
                        let input = input.trim();
                        if input.is_empty() {
                            continue;
                        }
                        if input == "/quit" || input == "/exit" || input == "/q" {
                            println!("Goodbye!");
                            break;
                        }

                        history.push(ChatMessage::user_text(input));

                        let session_id = uuid::Uuid::new_v4();
                        let messages_json = serde_json::to_string(&history).unwrap_or_default();
                        let req_msg =
                            hivebear_mesh::transport::protocol::MeshMessage::InferenceRequest {
                                session_id,
                                model_id: model.clone(),
                                messages_json,
                                max_tokens: 2048,
                                temperature,
                                top_p: 0.9,
                            };

                        if let Err(e) = transport.send(&peer_id, req_msg).await {
                            eprintln!("{}: {e}", "Failed to send request".red());
                            continue;
                        }

                        // Stream tokens back
                        let mut response_text = String::new();
                        loop {
                            match transport.recv().await {
                                Ok((_from, hivebear_mesh::transport::protocol::MeshMessage::InferenceToken {
                                    text, is_done, ..
                                })) => {
                                    if is_done { break; }
                                    print!("{}", text);
                                    std::io::stdout().flush().ok();
                                    response_text.push_str(&text);
                                }
                                Ok((_from, hivebear_mesh::transport::protocol::MeshMessage::InferenceComplete {
                                    error, ..
                                })) => {
                                    if let Some(err) = error {
                                        eprintln!("\n{}: {err}", "Remote error".red());
                                    }
                                    break;
                                }
                                Ok((_from, hivebear_mesh::transport::protocol::MeshMessage::Error {
                                    message, ..
                                })) => {
                                    eprintln!("\n{}: {message}", "Peer error".red());
                                    break;
                                }
                                Ok(_) => continue, // Ignore other messages
                                Err(e) => {
                                    eprintln!("\n{}: {e}", "Transport error".red());
                                    break;
                                }
                            }
                        }
                        println!();
                        println!();

                        if !response_text.is_empty() {
                            history.push(ChatMessage::assistant(response_text));
                        }
                    }
                    return;
                };

                // Single prompt mode over mesh
                let session_id = uuid::Uuid::new_v4();
                let messages_json = serde_json::to_string(&messages).unwrap_or_default();
                let req_msg = hivebear_mesh::transport::protocol::MeshMessage::InferenceRequest {
                    session_id,
                    model_id: model.clone(),
                    messages_json,
                    max_tokens: 2048,
                    temperature,
                    top_p: 0.9,
                };

                if let Err(e) = transport.send(&peer_id, req_msg).await {
                    eprintln!("{}: {e}", "Failed to send request".red());
                } else {
                    // Stream tokens
                    loop {
                        match transport.recv().await {
                            Ok((_from, hivebear_mesh::transport::protocol::MeshMessage::InferenceToken {
                                text, is_done, ..
                            })) => {
                                if is_done { break; }
                                print!("{}", text);
                                std::io::stdout().flush().ok();
                            }
                            Ok((_from, hivebear_mesh::transport::protocol::MeshMessage::InferenceComplete {
                                error, ..
                            })) => {
                                if let Some(err) = error {
                                    eprintln!("\n{}: {err}", "Remote error".red());
                                }
                                break;
                            }
                            Ok(_) => continue,
                            Err(e) => {
                                eprintln!("\n{}: {e}", "Transport error".red());
                                break;
                            }
                        }
                    }
                    println!();
                }

                return;
            }
            Err(e) => {
                println!(
                    "{} Failed to connect to peer: {e}. Falling back to local inference.",
                    "Mesh:".yellow()
                );
            }
        }
    }

    // ── Fall back to local inference ────────────────────────────────

    println!("{}", "Running locally (no mesh peers available).".yellow());
    println!();

    let orchestrator = create_orchestrator(hw.clone());

    let load_config = LoadConfig {
        context_length,
        offload: hivebear_inference::OffloadConfig {
            auto: true,
            ..Default::default()
        },
        ..Default::default()
    };

    println!("Loading model: {}", model.bold());
    let handle = match orchestrator.load(model_path, &load_config).await {
        Ok(h) => {
            println!(
                "{}",
                format!(
                    "  Engine: {} | Context: {} tokens",
                    h.engine, context_length
                )
                .dimmed()
            );
            println!();
            h
        }
        Err(e) => {
            eprintln!("{}: {e}", "Failed to load model".red().bold());
            return;
        }
    };

    // Build the inference handler (same one the daemon would use)
    let _handler = Arc::new(CliInferenceHandler {
        orchestrator: Arc::new(create_orchestrator(hw)),
        handle: Arc::new(handle.clone()),
    });

    if let Some(prompt_text) = prompt {
        // Single prompt mode
        let req = GenerateRequest {
            messages: vec![ChatMessage::user_text(&prompt_text)],
            sampling: SamplingParams {
                temperature,
                ..Default::default()
            },
            model_name: Some(model.clone()),
            ..Default::default()
        };

        match orchestrator.stream(&handle, &req) {
            Ok(mut stream) => {
                while let Some(result) = stream.next().await {
                    match result {
                        Ok(token) => {
                            print!("{}", token.text);
                            std::io::stdout().flush().ok();
                        }
                        Err(e) => {
                            eprintln!("\n{}: {e}", "Generation error".red());
                            break;
                        }
                    }
                }
                println!();
            }
            Err(e) => {
                eprintln!("{}: {e}", "Stream error".red());
            }
        }
    } else {
        // Interactive chat mode
        println!("{}", "Ready. Type your message, or /quit to exit.".green());
        println!(
            "{}",
            "(Running in mesh local-fallback mode — connect peers with 'hivebear mesh start')"
                .dimmed()
        );
        println!();

        let mut history: Vec<ChatMessage> = Vec::new();

        loop {
            print!("{} ", "mesh>".bold().magenta());
            std::io::stdout().flush().ok();

            let mut input = String::new();
            if std::io::stdin().read_line(&mut input).is_err() {
                break;
            }

            let input = input.trim();
            if input.is_empty() {
                continue;
            }
            if input == "/quit" || input == "/exit" || input == "/q" {
                println!("Goodbye!");
                break;
            }

            history.push(ChatMessage::user_text(input));

            let req = GenerateRequest {
                messages: history.clone(),
                sampling: SamplingParams {
                    temperature,
                    ..Default::default()
                },
                model_name: Some(model.clone()),
                ..Default::default()
            };

            let mut response_text = String::new();
            match orchestrator.stream(&handle, &req) {
                Ok(mut stream) => {
                    while let Some(result) = stream.next().await {
                        match result {
                            Ok(token) => {
                                print!("{}", token.text);
                                std::io::stdout().flush().ok();
                                response_text.push_str(&token.text);
                            }
                            Err(e) => {
                                eprintln!("\n{}: {e}", "Generation error".red());
                                break;
                            }
                        }
                    }
                    println!();
                    println!();

                    if !response_text.is_empty() {
                        history.push(ChatMessage::assistant(response_text));
                    }
                }
                Err(e) => {
                    eprintln!("{}: {e}", "Stream error".red());
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Contribute command: one-click swarm join + contribution dashboard
// ---------------------------------------------------------------------------

async fn cmd_contribute(port: u16, model_override: Option<String>, coordinator: Option<String>) {
    // Fall back to the configured coordinator rather than localhost. The flag
    // used to default to http://localhost:7879 while every other code path
    // used config.mesh.coordination_server (https://mesh.hivebear.com), so a
    // fresh user running `hivebear contribute` tried to register against their
    // own machine and silently never joined the mesh.
    let coordinator_url = coordinator.unwrap_or_else(|| {
        hivebear_core::Config::load()
            .mesh
            .coordination_server
            .clone()
    });
    use hivebear_core::contribution::{determine_tier, plan_contribution};

    println!("\n{}", "  HiveBear Contributor  ".bold().white().on_green());
    println!();

    // Step 1: Profile hardware
    println!("{}", "Step 1/4: Profiling hardware...".cyan());
    let hw = hivebear_core::profile();
    let tier = determine_tier(&hw);
    let plan = plan_contribution(&hw);
    let total_vram: u64 = hw.gpus.iter().map(|g| g.vram_bytes).sum();

    println!(
        "  {} {} | {} RAM | {} VRAM",
        "Hardware:".bold(),
        hw.cpu.model_name,
        format_bytes(hw.memory.total_bytes),
        if total_vram > 0 {
            format_bytes(total_vram)
        } else {
            "none".to_string()
        }
    );
    println!("  {} {}", "Tier:".bold(), tier.description());
    println!(
        "  {} ~{:.1} TFLOPS",
        "Estimated compute:".bold(),
        plan.estimated_tflops
    );
    println!();

    // Step 2: Determine model
    // With --model, the plan's name and size describe a different model, so
    // they were printed next to the override's id ("Llama 3.2 3B
    // (llama-3.2-1b)"). Show only what we actually know.
    let overridden = model_override.is_some();
    let model_id = model_override.unwrap_or_else(|| plan.recommended_model.clone());
    let model_name = if overridden {
        model_id.clone()
    } else {
        plan.recommended_model_name.clone()
    };
    println!("{}", "Step 2/4: Selecting model...".cyan());
    if overridden {
        println!("  {} {}", "Model:".bold(), model_id);
    } else {
        println!("  {} {} ({})", "Model:".bold(), model_name, model_id);
        println!(
            "  {} {} | {} layers serviceable locally",
            "Size:".bold(),
            format_bytes(plan.model_size_bytes),
            plan.max_layers_serviceable
        );
    }
    println!();

    // Step 3: Connect to coordinator and matchmake
    println!("{}", "Step 3/4: Connecting to network...".cyan());
    let identity_path = hivebear_core::AppPaths::new()
        .data_dir
        .join("node_identity.key");
    let identity = hivebear_mesh::NodeIdentity::load_or_generate(&identity_path)
        .unwrap_or_else(|_| hivebear_mesh::NodeIdentity::generate());

    // Built after the identity exists: registering without a signature is
    // rejected, and this is the contributor path — if it cannot register,
    // nobody can join the mesh.
    let coordinator = std::sync::Arc::new(
        hivebear_mesh::discovery::server::CoordinationServerClient::with_identity(
            coordinator_url.clone(),
            std::sync::Arc::new(identity.clone()),
        ),
    );
    let node_id_hex = identity.node_id.to_hex();
    let listen_addr: std::net::SocketAddr = format!("0.0.0.0:{port}").parse().unwrap();
    let local_info = hivebear_mesh::PeerInfo {
        node_id: identity.node_id.clone(),
        hardware: hw.clone(),
        available_memory_bytes: hw.memory.available_bytes,
        available_vram_bytes: total_vram,
        network_bandwidth_mbps: 100.0,
        latency_ms: None,
        tier: hivebear_mesh::MeshTier::Free,
        reputation_score: 1.0,
        addr: listen_addr,
        external_addr: None,
        nat_type: hivebear_mesh::NatType::Unknown,
        latency_map: std::collections::HashMap::new(),
        serving_model_id: Some(model_id.clone()),
        swarm_id: None,
        draft_capability: None,
    };

    hivebear_core::usage::send_usage_event_once(hivebear_core::usage::EVENT_MESH_JOIN_ATTEMPTED)
        .await;
    let registered = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    match coordinator.register(&local_info).await {
        Ok(()) => {
            registered.store(true, std::sync::atomic::Ordering::Relaxed);
            tokio::spawn(hivebear_core::usage::send_usage_event_once(
                hivebear_core::usage::EVENT_MESH_REGISTERED,
            ));
        }
        Err(e) => {
            eprintln!(
                "{}: {e}",
                "Warning: Could not register with coordinator".yellow()
            );
            eprintln!("{}", "Will keep retrying every minute.".dimmed());
        }
    }

    // Keep the registration alive. This used to register once and never
    // heartbeat, so the coordinator evicted every contributor after five
    // minutes while this screen kept saying "Contributing (active)".
    let heartbeat_task = {
        let coordinator = coordinator.clone();
        let registered = registered.clone();
        let local_info = local_info.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_secs(60));
            interval.tick().await; // the first tick fires immediately
            loop {
                interval.tick().await;
                let ok = match coordinator.heartbeat().await {
                    Ok(()) => true,
                    // Unknown to the coordinator (restart, eviction, or the
                    // first register failed): register again.
                    Err(_) => coordinator.register(&local_info).await.is_ok(),
                };
                let was = registered.swap(ok, std::sync::atomic::Ordering::Relaxed);
                if ok && !was {
                    println!("  {} registered with the coordinator", "Network:".bold());
                    tokio::spawn(hivebear_core::usage::send_usage_event_once(
                        hivebear_core::usage::EVENT_MESH_REGISTERED,
                    ));
                } else if !ok && was {
                    eprintln!(
                        "  {} lost contact with the coordinator; retrying every minute",
                        "Network:".yellow().bold()
                    );
                }
            }
        })
    };

    // Try matchmaking
    let matchmake_result = coordinator
        .matchmake(
            &node_id_hex,
            total_vram as i64,
            hw.memory.available_bytes as i64,
            Some(&model_id),
        )
        .await;

    match &matchmake_result {
        Ok(result) => {
            let swarm_id = result
                .get("swarm_id")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let role = result
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("worker");
            let existing = result
                .get("existing_members")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let layers_from = result
                .get("layers_from")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let layers_to = result
                .get("layers_to")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);

            println!(
                "  {} {} ({})",
                "Swarm:".bold(),
                &swarm_id[..8.min(swarm_id.len())],
                role
            );
            println!("  {} {} existing members", "Network:".bold(), existing);
            println!(
                "  {} layers {}..{}",
                "Assignment:".bold(),
                layers_from,
                layers_to
            );

            // Join the swarm
            if let Err(e) = coordinator
                .join_swarm(
                    swarm_id,
                    &node_id_hex,
                    role,
                    Some(layers_from),
                    Some(layers_to),
                )
                .await
            {
                eprintln!("{}: {e}", "Warning: Could not join swarm".yellow());
            }
        }
        Err(e) => {
            eprintln!("{}: {e}", "Warning: Matchmaking failed".yellow());
            eprintln!("{}", "Will retry when peers are available.".dimmed());
        }
    }

    println!();

    // Step 4: Load model and start serving
    println!(
        "{}",
        "Step 4/4: Loading model and starting inference daemon...".cyan()
    );

    // Resolve and load the model locally
    let model_path_str = registry_commands::resolve_model(&model_id, &hw).await;
    let model_path = std::path::Path::new(&model_path_str);

    if !model_path.exists() {
        eprintln!(
            "{}: Model not found at '{}'. Install it first with 'hivebear install {}'",
            "Error".red().bold(),
            model_path_str,
            model_id,
        );
        return;
    }

    let orchestrator = std::sync::Arc::new(create_orchestrator(hw.clone()));
    let load_config = LoadConfig {
        context_length: 4096,
        offload: hivebear_inference::OffloadConfig {
            auto: true,
            ..Default::default()
        },
        ..Default::default()
    };

    let handle = match orchestrator.load(model_path, &load_config).await {
        Ok(h) => std::sync::Arc::new(h),
        Err(e) => {
            eprintln!("{}: {e}", "Failed to load model".red().bold());
            return;
        }
    };

    // Create inference handler
    let handler = std::sync::Arc::new(CliInferenceHandler {
        orchestrator: orchestrator.clone(),
        handle: handle.clone(),
    });

    // Create QUIC transport and start listening
    let security_mode = hivebear_mesh::MeshSecurityMode::default();
    let transport: std::sync::Arc<dyn hivebear_mesh::transport::MeshTransport> =
        std::sync::Arc::new(hivebear_mesh::transport::quic::QuicTransport::new(
            identity.node_id.clone(),
            security_mode,
            None,
        ));

    if let Err(e) = transport.listen(listen_addr).await {
        eprintln!("{}: {e}", "Failed to start QUIC listener".red().bold());
        return;
    }

    // Create pipeline handler for distributed layer serving
    let pipeline_h = std::sync::Arc::new(pipeline_handler::CliPipelineHandler::new(
        orchestrator.clone(),
    ));

    // Start the worker daemon with pipeline support
    let daemon = hivebear_mesh::pipeline::daemon::MeshWorkerDaemon::with_pipeline(
        handler,
        transport.clone(),
        pipeline_h,
    );
    tokio::spawn(async move {
        daemon.run().await;
    });

    println!(
        "  {} Listening for inference requests on port {}",
        "Serving:".bold(),
        port
    );
    println!();

    // Print the live dashboard
    println!("{}", "━".repeat(52).dimmed());
    println!("{}", "  HiveBear Contributor Dashboard".bold().green());
    println!("{}", "━".repeat(52).dimmed());
    println!();
    println!("  {} {}", "Node:".bold(), &node_id_hex[..16]);
    if registered.load(std::sync::atomic::Ordering::Relaxed) {
        println!("  {} {} (active)", "Status:".bold(), "Contributing".green());
    } else {
        println!(
            "  {} {} (not registered yet; peers cannot find this node)",
            "Status:".bold(),
            "Serving locally".yellow()
        );
    }
    println!("  {} {}", "Model:".bold(), model_name);
    println!(
        "  {} {:.1} TFLOPS",
        "Contributing:".bold(),
        plan.estimated_tflops
    );
    println!();
    println!(
        "  {}",
        "You're contributing — you can use any model on the network.".green()
    );
    println!();
    println!("  {}", "Press Ctrl+C to stop contributing.".dimmed());
    println!("{}", "━".repeat(52).dimmed());

    // Keep running until Ctrl+C
    tokio::signal::ctrl_c()
        .await
        .expect("Failed to listen for ctrl+c");

    println!();
    println!("{}", "Stopping contribution...".yellow());
    heartbeat_task.abort();

    // Leave swarm and deregister
    if let Ok(result) = &matchmake_result {
        if let Some(swarm_id) = result.get("swarm_id").and_then(|v| v.as_str()) {
            let _ = coordinator.leave_swarm(swarm_id, &node_id_hex).await;
        }
    }
    let _ = coordinator.deregister().await;
    println!("{}", "Contribution stopped. Thank you!".green());
}

async fn cmd_update(check_only: bool) {
    // self_update's GitHub client is blocking (reqwest::blocking), which panics
    // when driven from inside the tokio runtime, so run it on a blocking thread.
    if let Err(e) = tokio::task::spawn_blocking(move || cmd_update_blocking(check_only)).await {
        eprintln!("{} Update task failed: {}", "Error:".red().bold(), e);
        std::process::exit(1);
    }
}

fn cmd_update_blocking(check_only: bool) {
    use self_update::backends::github::Update;

    let current_version = env!("CARGO_PKG_VERSION");

    println!("\n{}", "  HiveBear Update  ".bold().white().on_blue());
    println!();
    println!("Current version: {}", current_version.bold());
    println!("Checking for updates...");

    let target = self_update::get_target();
    let ext = if cfg!(target_os = "windows") {
        "zip"
    } else {
        "tar.gz"
    };
    let asset_name = format!("hivebear-{}.{}", target, ext);

    let updater = match Update::configure()
        .repo_owner("BeckhamLabsLLC")
        .repo_name("HiveBear")
        .bin_name("hivebear")
        .target(&asset_name)
        .current_version(current_version)
        .build()
    {
        Ok(u) => u,
        Err(e) => {
            eprintln!(
                "{} Failed to check for updates: {}",
                "Error:".red().bold(),
                e
            );
            std::process::exit(1);
        }
    };

    let releases = match updater.get_latest_release() {
        Ok(r) => r,
        Err(e) => {
            eprintln!(
                "{} Failed to fetch latest release: {}",
                "Error:".red().bold(),
                e
            );
            std::process::exit(1);
        }
    };

    let Some(latest) = releases.latest() else {
        eprintln!("{} No published releases found.", "Error:".red().bold());
        std::process::exit(1);
    };
    let latest_version = latest.version().trim_start_matches('v').to_string();

    if latest_version == current_version {
        println!(
            "\n{} You are already on the latest version ({}).",
            "✓".green().bold(),
            current_version
        );
        return;
    }

    println!(
        "\n{} New version available: {} → {}",
        "→".cyan().bold(),
        current_version,
        latest_version.green().bold()
    );

    if check_only {
        println!("\nRun {} to install the update.", "hivebear update".bold());
        return;
    }

    println!("Downloading and installing {}...", latest_version);
    match updater.update() {
        Ok(status) => {
            println!(
                "\n{} Updated to version {}!",
                "✓".green().bold(),
                status.version()
            );
        }
        Err(e) => {
            eprintln!("{} Update failed: {}", "Error:".red().bold(), e);
            eprintln!("\nYou can manually download the latest version from:");
            eprintln!("  https://github.com/BeckhamLabsLLC/HiveBear/releases/latest");
            std::process::exit(1);
        }
    }
}

async fn cmd_uninstall(purge: bool, yes: bool) {
    println!("\n{}", "  HiveBear Uninstall  ".bold().white().on_red());
    println!();

    let paths = hivebear_core::config::paths::AppPaths::new();
    let binary_path = std::env::current_exe().unwrap_or_default();

    println!("This will remove:");
    println!("  Binary:  {}", binary_path.display());
    if purge {
        println!("  Config:  {}", paths.config_dir.display());
        println!(
            "  Data:    {} (including downloaded models)",
            paths.data_dir.display()
        );
    }

    if !yes {
        println!();
        print!("Are you sure? [y/N] ");
        use std::io::Write;
        std::io::stdout().flush().unwrap();
        let mut input = String::new();
        std::io::stdin().read_line(&mut input).unwrap();
        if !input.trim().eq_ignore_ascii_case("y") {
            println!("Uninstall cancelled.");
            return;
        }
    }

    if purge {
        // Remove config directory
        if paths.config_dir.exists() {
            match std::fs::remove_dir_all(&paths.config_dir) {
                Ok(_) => println!(
                    "{} Removed config: {}",
                    "✓".green(),
                    paths.config_dir.display()
                ),
                Err(e) => eprintln!("{} Failed to remove config: {}", "✗".red(), e),
            }
        }

        // Remove data directory (models, etc.)
        if paths.data_dir.exists() {
            match std::fs::remove_dir_all(&paths.data_dir) {
                Ok(_) => println!("{} Removed data: {}", "✓".green(), paths.data_dir.display()),
                Err(e) => eprintln!("{} Failed to remove data: {}", "✗".red(), e),
            }
        }
    }

    // Remove the binary itself (on Unix, a running binary can delete itself)
    #[cfg(unix)]
    {
        match std::fs::remove_file(&binary_path) {
            Ok(_) => println!("{} Removed binary: {}", "✓".green(), binary_path.display()),
            Err(e) => {
                eprintln!("{} Failed to remove binary: {}", "✗".red(), e);
                eprintln!("  You can manually delete it: rm {}", binary_path.display());
            }
        }
    }

    // On Windows, rename the binary so it's cleaned up on next reboot
    #[cfg(windows)]
    {
        let trash_path = binary_path.with_extension("old");
        match std::fs::rename(&binary_path, &trash_path) {
            Ok(_) => {
                println!(
                    "{} Marked binary for removal: {}",
                    "✓".green(),
                    binary_path.display()
                );
                println!("  The file will be fully removed on next reboot.");
            }
            Err(e) => {
                eprintln!("{} Failed to remove binary: {}", "✗".red(), e);
                eprintln!("  You can manually delete it after closing this terminal.");
            }
        }
    }

    println!();
    println!("{}", "HiveBear has been uninstalled.".bold());
    if !purge {
        println!(
            "Your config and models are still at {}",
            paths.data_dir.display()
        );
        println!("Run with {} to remove everything.", "--purge".bold());
    }
}
