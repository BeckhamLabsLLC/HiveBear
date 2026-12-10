use async_trait::async_trait;
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;

use crate::chat_template;
use crate::error::{InferenceError, Result};
use crate::types::*;
use hivebear_core::types::{InferenceEngine, ModelFormat};

use super::{InferenceBackend, TokenStream};

/// Internal state for a loaded llama.cpp model + context.
struct LoadedModel {
    model: LlamaModel,
    backend: &'static LlamaBackend,
    /// The config the model was loaded with. Generation used to rebuild
    /// `LoadConfig::default()`, silently dropping the caller's context length.
    config: LoadConfig,
}

// SAFETY: LlamaModel and LlamaBackend are thread-safe in practice —
// llama.cpp uses internal locks. We wrap in Arc<Mutex<>> for Rust's Send/Sync.
unsafe impl Send for LoadedModel {}
unsafe impl Sync for LoadedModel {}

/// The process-wide llama.cpp backend.
///
/// llama-cpp-2 allows a single live `LlamaBackend` per process: a second
/// `init()` fails with `BackendAlreadyInitialized`, and dropping one frees the
/// backend for every model still loaded. So it is created once, on first use,
/// and never dropped. `get_or_init` makes concurrent first loads wait rather
/// than race.
fn llama_backend() -> Result<&'static LlamaBackend> {
    static BACKEND: OnceLock<std::result::Result<LlamaBackend, String>> = OnceLock::new();
    BACKEND
        .get_or_init(|| {
            let backend = LlamaBackend::init().map_err(|e| e.to_string())?;
            // Redirect llama.cpp logs to tracing
            llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default());
            Ok(backend)
        })
        .as_ref()
        .map_err(|e| InferenceError::LoadError(format!("Failed to init llama backend: {e}")))
}

/// llama.cpp inference backend via the `llama-cpp-2` crate.
///
/// Supports GGUF models with GPU offloading, grammar-constrained decoding,
/// and streaming token generation.
pub struct LlamaCppBackend {
    loaded_models: Arc<Mutex<HashMap<u64, Arc<LoadedModel>>>>,
}

impl LlamaCppBackend {
    pub fn new() -> Self {
        Self {
            loaded_models: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

impl Default for LlamaCppBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl InferenceBackend for LlamaCppBackend {
    fn engine_id(&self) -> InferenceEngine {
        InferenceEngine::LlamaCpp
    }

    fn name(&self) -> &str {
        "llama.cpp"
    }

    fn supported_formats(&self) -> &[ModelFormat] {
        &[ModelFormat::Gguf]
    }

    fn is_available(&self) -> bool {
        true
    }

    fn supports_grammar(&self) -> bool {
        true
    }

    async fn load_model(&self, path: &Path, config: &LoadConfig) -> Result<ModelHandle> {
        let path = path.to_path_buf();
        let config = config.clone();
        let loaded_models = self.loaded_models.clone();

        // Model loading is blocking — run on a blocking thread
        tokio::task::spawn_blocking(move || {
            if !path.exists() {
                return Err(InferenceError::ModelNotFound(path.display().to_string()));
            }

            let backend = llama_backend()?;

            // Set up model params
            let mut model_params = LlamaModelParams::default();
            if config.use_mmap {
                model_params = model_params.with_use_mmap(true);
            }
            if config.use_mlock {
                model_params = model_params.with_use_mlock(true);
            }

            // GPU layer offloading
            let gpu_layers = config.offload.gpu_layers.unwrap_or(if config.offload.auto {
                // Auto: offload as many layers as possible (use 999 to signal "all")
                999
            } else {
                0
            });
            model_params = model_params.with_n_gpu_layers(gpu_layers);

            let model = LlamaModel::load_from_file(backend, &path, &model_params)
                .map_err(|e| load_error(&path, &e.to_string()))?;

            tracing::info!(
                path = %path.display(),
                gpu_layers = gpu_layers,
                "Model loaded via llama.cpp"
            );

            let handle = ModelHandle::new(path, InferenceEngine::LlamaCpp);
            let loaded = Arc::new(LoadedModel {
                model,
                backend,
                config,
            });

            loaded_models
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(handle.id, loaded);

            Ok(handle)
        })
        .await
        .map_err(|e| InferenceError::LoadError(format!("Task join error: {e}")))?
    }

    async fn generate(
        &self,
        handle: &ModelHandle,
        req: &GenerateRequest,
    ) -> Result<GenerateResponse> {
        let loaded = self.get_loaded(handle.id)?;
        let req = req.clone();

        tokio::task::spawn_blocking(move || {
            let text = generate_blocking(&loaded, &loaded.config, &req)?;
            Ok(GenerateResponse::Text(text))
        })
        .await
        .map_err(|e| InferenceError::GenerationError(format!("Task join error: {e}")))?
    }

    fn stream(&self, handle: &ModelHandle, req: &GenerateRequest) -> TokenStream {
        let loaded = match self.get_loaded(handle.id) {
            Ok(l) => l,
            Err(e) => {
                let (tx, rx) = tokio::sync::mpsc::channel(1);
                tokio::spawn(async move {
                    let _ = tx.send(Err(e)).await;
                });
                return Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx));
            }
        };

        let req = req.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(64);

        tokio::task::spawn_blocking(move || {
            if let Err(e) = stream_blocking(&loaded, &loaded.config, &req, &tx) {
                let _ = tx.blocking_send(Err(e));
            }
        });

        Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx))
    }

    async fn unload(&self, handle: &ModelHandle) -> Result<()> {
        self.loaded_models
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&handle.id);
        Ok(())
    }
}

impl LlamaCppBackend {
    fn get_loaded(&self, id: u64) -> Result<Arc<LoadedModel>> {
        self.loaded_models
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .cloned()
            .ok_or(InferenceError::InvalidHandle)
    }
}

/// Build the prompt string from chat messages using the correct per-model chat template.
fn build_prompt(req: &GenerateRequest) -> String {
    let model_name = req.model_name.as_deref().unwrap_or("");
    let format = chat_template::detect_template(model_name);
    chat_template::render(format, &req.messages, &req.tools)
}

/// Build the sampler chain from the request's sampling params.
fn build_sampler(model: &LlamaModel, req: &GenerateRequest, seed: u32) -> LlamaSampler {
    let s = &req.sampling;

    let mut samplers: Vec<LlamaSampler> = Vec::new();

    // Penalties (repeat, frequency, presence)
    if s.repeat_penalty != 1.0 || s.frequency_penalty != 0.0 || s.presence_penalty != 0.0 {
        samplers.push(LlamaSampler::penalties(
            model.n_vocab(),
            64, // look-back window
            s.repeat_penalty,
            s.frequency_penalty,
            s.presence_penalty,
        ));
    }

    // Top-K
    if s.top_k > 0 {
        samplers.push(LlamaSampler::top_k(s.top_k as i32));
    }

    // Top-P (nucleus)
    if s.top_p < 1.0 {
        samplers.push(LlamaSampler::top_p(s.top_p, 1));
    }

    // Temperature
    if s.temperature > 0.0 {
        samplers.push(LlamaSampler::temp(s.temperature));
        samplers.push(LlamaSampler::dist(seed));
    } else {
        samplers.push(LlamaSampler::greedy());
    }

    // Grammar constraint (if provided)
    if let Some(grammar_str) = &req.grammar {
        if let Ok(grammar_sampler) = LlamaSampler::grammar(model, grammar_str, "root") {
            // Insert grammar before the final selection sampler
            samplers.insert(samplers.len().saturating_sub(1), grammar_sampler);
        } else {
            tracing::warn!("Failed to parse GBNF grammar; ignoring grammar constraint");
        }
    }

    LlamaSampler::chain_simple(samplers)
}

/// Blocking generation — runs the full decode loop and returns the complete text.
fn generate_blocking(
    loaded: &LoadedModel,
    config: &LoadConfig,
    req: &GenerateRequest,
) -> Result<String> {
    let prompt = build_prompt(req);
    let tokens = tokenize_prompt(&loaded.model, &prompt)?;

    let n_ctx = config.context_length;
    let n_threads = config.threads.unwrap_or(num_cpus() as u32);

    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(n_ctx))
        .with_n_batch(config.batch_size)
        .with_n_threads(n_threads as i32)
        .with_n_threads_batch(n_threads as i32);

    let mut ctx = loaded
        .model
        .new_context(loaded.backend, ctx_params)
        .map_err(|e| InferenceError::GenerationError(format!("Context creation failed: {e}")))?;

    let seed = config.seed.unwrap_or(42) as u32;
    let mut sampler = build_sampler(&loaded.model, req, seed);

    let max_new = generation_budget(tokens.len(), n_ctx, req.max_tokens)?;
    decode_prompt(&mut ctx, &tokens, config.batch_size)?;
    // One token per decode from here on.
    let mut batch = LlamaBatch::new(1, 1);
    let mut pending_utf8 = Vec::new();

    let mut output = String::new();
    let vocab = loaded.model.vocab();

    // n_decoded is the absolute context position: prompt length plus however
    // many tokens have been emitted so far.
    for n_decoded in (tokens.len() as i32..).take(max_new) {
        let token = sampler.sample(&ctx, -1);
        sampler.accept(token);

        if token == vocab.eos() || vocab.is_eog(token) {
            break;
        }

        let piece = token_to_string(&loaded.model, token, &mut pending_utf8);
        output.push_str(&piece);

        // Check stop sequences
        if req.stop_sequences.iter().any(|stop| output.ends_with(stop)) {
            for stop in &req.stop_sequences {
                if output.ends_with(stop) {
                    output.truncate(output.len() - stop.len());
                    break;
                }
            }
            break;
        }

        // Prepare next token for decoding
        batch.clear();
        batch
            .add(token, n_decoded, &[0], true)
            .map_err(|e| InferenceError::GenerationError(format!("Batch add failed: {e}")))?;

        ctx.decode(&mut batch)
            .map_err(|e| InferenceError::GenerationError(format!("Decode failed: {e}")))?;
    }

    Ok(output)
}

/// Blocking streaming generation — sends tokens through a channel as they're generated.
fn stream_blocking(
    loaded: &LoadedModel,
    config: &LoadConfig,
    req: &GenerateRequest,
    tx: &tokio::sync::mpsc::Sender<Result<Token>>,
) -> Result<()> {
    let prompt = build_prompt(req);
    let tokens = tokenize_prompt(&loaded.model, &prompt)?;

    let n_ctx = config.context_length;
    let n_threads = config.threads.unwrap_or(num_cpus() as u32);

    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(n_ctx))
        .with_n_batch(config.batch_size)
        .with_n_threads(n_threads as i32)
        .with_n_threads_batch(n_threads as i32);

    let mut ctx = loaded
        .model
        .new_context(loaded.backend, ctx_params)
        .map_err(|e| InferenceError::GenerationError(format!("Context creation failed: {e}")))?;

    let seed = config.seed.unwrap_or(42) as u32;
    let mut sampler = build_sampler(&loaded.model, req, seed);

    let max_new = generation_budget(tokens.len(), n_ctx, req.max_tokens)?;
    decode_prompt(&mut ctx, &tokens, config.batch_size)?;
    // One token per decode from here on.
    let mut batch = LlamaBatch::new(1, 1);
    let mut pending_utf8 = Vec::new();

    let vocab = loaded.model.vocab();
    let mut accumulated = String::new();

    for n_decoded in (tokens.len() as i32..).take(max_new) {
        let token = sampler.sample(&ctx, -1);
        sampler.accept(token);

        if token == vocab.eos() || vocab.is_eog(token) {
            break;
        }

        let piece = token_to_string(&loaded.model, token, &mut pending_utf8);

        accumulated.push_str(&piece);

        // Check stop sequences
        let should_stop = req
            .stop_sequences
            .iter()
            .any(|stop| accumulated.ends_with(stop));

        if should_stop {
            break;
        }

        let tok = Token {
            text: piece,
            id: token.0 as u32,
            logprob: None,
            is_special: false,
        };

        if tx.blocking_send(Ok(tok)).is_err() {
            break; // Receiver dropped
        }

        // Prepare next token
        batch.clear();
        batch
            .add(token, n_decoded, &[0], true)
            .map_err(|e| InferenceError::GenerationError(format!("Batch add failed: {e}")))?;

        ctx.decode(&mut batch)
            .map_err(|e| InferenceError::GenerationError(format!("Decode failed: {e}")))?;
    }

    Ok(())
}

/// Tokenize the full prompt, parsing the special tokens the chat template
/// emits, and add BOS only if the model wants one and the template has not
/// already written it.
///
/// Letting llama.cpp add special tokens as well gave Llama 3 prompts two BOS
/// tokens (its template starts with `{{- bos_token }}`), which llama.cpp
/// warns about on every request and which degrades output.
fn tokenize_prompt(
    model: &LlamaModel,
    prompt: &str,
) -> Result<Vec<llama_cpp_2::token::LlamaToken>> {
    let vocab = model.vocab();
    let mut tokens = vocab.tokenize(prompt.as_bytes(), false, true);
    if vocab.should_add_bos() && tokens.first() != Some(&vocab.bos()) {
        tokens.insert(0, vocab.bos());
    }
    if tokens.is_empty() {
        return Err(InferenceError::GenerationError(
            "Tokenization produced no tokens".into(),
        ));
    }
    Ok(tokens)
}

/// Convert a token to text, carrying incomplete UTF-8 across calls.
///
/// `pending` must live for the whole generation: an emoji or CJK character
/// is often split across two tokens, and decoding each token on its own
/// turned those halves into U+FFFD or dropped them.
fn token_to_string(
    model: &LlamaModel,
    token: llama_cpp_2::token::LlamaToken,
    pending: &mut Vec<u8>,
) -> String {
    pending.extend(model.vocab().token_to_piece(token, true, None));
    take_complete_utf8(pending)
}

/// Remove and return the longest valid UTF-8 prefix of `pending`, leaving an
/// incomplete trailing sequence for the next token. Bytes that can never
/// become valid are replaced with U+FFFD so they cannot block output forever.
fn take_complete_utf8(pending: &mut Vec<u8>) -> String {
    match std::str::from_utf8(pending) {
        Ok(s) => {
            let out = s.to_owned();
            pending.clear();
            out
        }
        Err(e) if e.error_len().is_none() => {
            let valid = e.valid_up_to();
            let out = String::from_utf8_lossy(&pending[..valid]).into_owned();
            pending.drain(..valid);
            out
        }
        Err(_) => {
            let out = String::from_utf8_lossy(pending).into_owned();
            pending.clear();
            out
        }
    }
}

/// How many new tokens fit after the prompt. llama.cpp fails (or with some
/// builds aborts) once the KV cache is full, and that failure reached API
/// clients as a normal "stop", so refuse prompts that leave no room and cap
/// generation at the context window.
fn generation_budget(prompt_tokens: usize, n_ctx: u32, max_tokens: u32) -> Result<usize> {
    let n_ctx = n_ctx as usize;
    if prompt_tokens >= n_ctx {
        return Err(InferenceError::GenerationError(format!(
            "Prompt is {prompt_tokens} tokens but the context window is {n_ctx}. \
             Shorten the conversation or load the model with a larger context length."
        )));
    }
    Ok((max_tokens as usize).min(n_ctx - prompt_tokens))
}

/// Feed the prompt in chunks of at most `n_batch` tokens, requesting logits
/// only for the very last token.
///
/// llama.cpp asserts `n_tokens <= n_batch` inside `llama_decode`. That is a C
/// `abort()`: one decode call with a prompt longer than the batch size (512 by
/// default, i.e. any real coding-assistant request) killed the whole process,
/// with nothing reaching Sentry. Asking for logits on every prompt token also
/// allocated n_tokens x n_vocab floats for no reason.
///
fn decode_prompt(
    ctx: &mut llama_cpp_2::context::LlamaContext,
    tokens: &[llama_cpp_2::token::LlamaToken],
    n_batch: u32,
) -> Result<()> {
    let chunk = (n_batch as usize).max(1);
    let mut batch = LlamaBatch::new(chunk, 1);
    let last = tokens.len().saturating_sub(1);
    for (chunk_idx, piece) in tokens.chunks(chunk).enumerate() {
        batch.clear();
        for (i, &tok) in piece.iter().enumerate() {
            let pos = chunk_idx * chunk + i;
            batch
                .add(tok, pos as i32, &[0], pos == last)
                .map_err(|e| InferenceError::GenerationError(format!("Batch add failed: {e}")))?;
        }
        ctx.decode(&mut batch)
            .map_err(|e| InferenceError::GenerationError(format!("Prompt decode failed: {e}")))?;
    }
    Ok(())
}

/// Turn llama.cpp's opaque load failure into something a user can act on.
///
/// `load_from_file` only reports "null result from llama cpp"; the real reason
/// goes to llama.cpp's log. The most common cause in the field
/// (HIVEBEAR-CLIENT-4) is a model architecture newer than the bundled
/// llama.cpp, which the GGUF header tells us directly.
fn load_error(path: &Path, raw: &str) -> InferenceError {
    match hivebear_core::gguf::read_metadata(path) {
        Ok(meta) if !meta.architecture.is_empty() => InferenceError::LoadError(format!(
            "Could not load this model (architecture '{}'). It may be newer than this \
             version of HiveBear supports; update HiveBear or choose another model. ({raw})",
            meta.architecture
        )),
        Ok(_) | Err(_) => InferenceError::LoadError(format!(
            "Failed to load model: the file may be incomplete, corrupted, or not a GGUF model. ({raw})"
        )),
    }
}

fn num_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_split_across_tokens_is_carried_over() {
        // "🐝" is F0 9F 90 9D; models often emit it as two tokens.
        let mut pending = vec![0xF0, 0x9F];
        assert_eq!(take_complete_utf8(&mut pending), "");
        assert_eq!(pending, vec![0xF0, 0x9F]);
        pending.extend([0x90, 0x9D, b'!']);
        assert_eq!(take_complete_utf8(&mut pending), "🐝!");
        assert!(pending.is_empty());
    }

    #[test]
    fn utf8_valid_prefix_emitted_before_partial_char() {
        let mut pending = b"hi ".to_vec();
        pending.extend([0xE4, 0xB8]); // first two bytes of "中"
        assert_eq!(take_complete_utf8(&mut pending), "hi ");
        pending.push(0xAD);
        assert_eq!(take_complete_utf8(&mut pending), "中");
    }

    #[test]
    fn utf8_invalid_bytes_do_not_block_output() {
        let mut pending = vec![b'a', 0xFF, b'b'];
        assert_eq!(take_complete_utf8(&mut pending), "a\u{FFFD}b");
        assert!(pending.is_empty());
    }

    #[test]
    fn test_llamacpp_backend_metadata() {
        let backend = LlamaCppBackend::new();
        assert_eq!(backend.engine_id(), InferenceEngine::LlamaCpp);
        assert_eq!(backend.name(), "llama.cpp");
        assert!(backend.is_available());
        assert!(backend.supports_grammar());
        assert!(backend.supported_formats().contains(&ModelFormat::Gguf));
    }

    #[test]
    fn generation_budget_caps_at_context_window() {
        assert_eq!(generation_budget(100, 4096, 2048).unwrap(), 2048);
        // 3,000-token prompt in a 4,096 window leaves 1,096, not 2,048.
        assert_eq!(generation_budget(3000, 4096, 2048).unwrap(), 1096);
        assert!(generation_budget(4096, 4096, 10).is_err());
        assert!(generation_budget(5000, 4096, 10).is_err());
    }

    #[test]
    fn test_llama_backend_is_shared_across_loads() {
        // Regression for HIVEBEAR-CLIENT-1: every model load used to call
        // LlamaBackend::init(), so the second one failed.
        let first = llama_backend().expect("first init");
        let second = llama_backend().expect("second init");
        assert!(std::ptr::eq(first, second));
    }

    #[test]
    fn test_build_prompt_default_chatml() {
        let req = GenerateRequest {
            messages: vec![
                ChatMessage::System("You are helpful.".into()),
                ChatMessage::user_text("Hi"),
            ],
            ..Default::default()
        };
        let prompt = build_prompt(&req);
        assert!(prompt.contains("You are helpful."));
        assert!(prompt.contains("Hi"));
        // Default (no model_name) uses ChatML format
        assert!(prompt.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_build_prompt_llama3() {
        let req = GenerateRequest {
            messages: vec![
                ChatMessage::System("You are helpful.".into()),
                ChatMessage::user_text("Hi"),
            ],
            model_name: Some("llama-3.1-8b".into()),
            ..Default::default()
        };
        let prompt = build_prompt(&req);
        assert!(prompt.contains("<|begin_of_text|>"));
        assert!(prompt.contains("You are helpful."));
        assert!(prompt.ends_with("assistant<|end_header_id|>\n\n"));
    }

    #[tokio::test]
    async fn test_load_nonexistent_model() {
        let backend = LlamaCppBackend::new();
        let result = backend
            .load_model(Path::new("/nonexistent/model.gguf"), &LoadConfig::default())
            .await;
        assert!(result.is_err());
        match result.unwrap_err() {
            InferenceError::ModelNotFound(path) => {
                assert!(path.contains("nonexistent"));
            }
            other => panic!("Expected ModelNotFound, got: {other}"),
        }
    }
}
