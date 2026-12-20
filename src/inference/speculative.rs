//! Speculative Decoding — accelerate inference using a small draft model
//!
//! Algorithm (Leviathan et al., 2023; Chen et al., 2023):
//! 1. Draft model generates K candidate tokens autoregressively (cheap)
//! 2. Target model verifies all K tokens in a single batched forward pass
//! 3. Accept tokens left-to-right until first rejection
//! 4. On rejection, resample from adjusted distribution: max(0, p_target - p_draft)
//! 5. Accepted tokens = "free" — they cost only the draft model's compute
//!
//! For ssd-llm this is especially powerful: the draft model (e.g. 1B) fits in RAM
//! while the target model (e.g. 70B) streams from SSD. Speculative decoding reduces
//! the number of expensive SSD-streaming forward passes.

use crate::inference::kv_cache::KvCache;

/// Adaptive draft length controller
/// Adjusts K based on rolling acceptance rate to optimize throughput.
/// High acceptance → increase K (more tokens per speculation round)
/// Low acceptance → decrease K (avoid wasted draft compute)
pub struct AdaptiveDrafter {
    /// Current draft length
    current_k: usize,
    /// Minimum draft length
    min_k: usize,
    /// Maximum draft length
    max_k: usize,
    /// Exponential moving average of acceptance rate
    ema_acceptance: f64,
    /// EMA smoothing factor (higher = more responsive)
    alpha: f64,
    /// Number of rounds observed
    rounds: usize,
}

impl AdaptiveDrafter {
    pub fn new(initial_k: usize, min_k: usize, max_k: usize) -> Self {
        Self {
            current_k: initial_k,
            min_k: min_k.max(1),
            max_k,
            ema_acceptance: 0.5, // start neutral
            alpha: 0.3,
            rounds: 0,
        }
    }

    /// Report the result of a speculation round
    pub fn update(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        let rate = accepted as f64 / proposed as f64;
        self.ema_acceptance = self.alpha * rate + (1.0 - self.alpha) * self.ema_acceptance;
        self.rounds += 1;

        // Adjust K based on acceptance rate
        // High acceptance (>70%) → try more tokens
        // Low acceptance (<40%) → draft fewer tokens
        if self.rounds >= 2 {
            if self.ema_acceptance > 0.7 && self.current_k < self.max_k {
                self.current_k += 1;
            } else if self.ema_acceptance < 0.4 && self.current_k > self.min_k {
                self.current_k -= 1;
            }
        }
    }

    /// Get current draft length
    pub fn k(&self) -> usize {
        self.current_k
    }

    /// Get current EMA acceptance rate
    pub fn acceptance_rate(&self) -> f64 {
        self.ema_acceptance
    }
}

use crate::inference::tokenizer::SimpleTokenizer;
use crate::model::cache::LayerCache;
use crate::model::gguf::GgufFile;
use crate::ssd::prefetch::{PrefetchStrategy, Prefetcher};
use crate::ssd::streamer::SsdStreamer;
use anyhow::{bail, Result};
use std::time::Instant;
use tracing::{debug, info};

/// Configuration for speculative decoding
pub struct SpeculativeConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub max_tokens: usize,
    /// Number of tokens to draft per speculation step (K), or initial K if adaptive
    pub draft_ahead: usize,
    /// Enable adaptive draft length (adjusts K based on acceptance rate)
    pub adaptive: bool,
}

impl SpeculativeConfig {
    fn filter(&self) -> ProbFilter {
        ProbFilter {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
        }
    }
}

/// How logits become the probabilities both models sample from: the
/// temperature, top-k and top-p of [`crate::inference::sampler::Sampler`]
/// (0 or 1 turns a filter off). Applying the same filter to the draft and
/// the target keeps the output distributed as the filtered target.
#[derive(Clone, Copy)]
struct ProbFilter {
    temperature: f32,
    top_k: usize,
    top_p: f32,
}

/// Result of speculative decoding
pub struct SpeculativeResult {
    pub text: String,
    pub token_count: usize,
    pub tokens_per_sec: f64,
    pub prompt_tokens: usize,
    pub kv_cache_bytes: usize,
    /// Total draft tokens proposed
    pub draft_tokens_total: usize,
    /// Total draft tokens accepted
    pub draft_tokens_accepted: usize,
    /// Acceptance rate as fraction
    pub acceptance_rate: f64,
    /// Number of target model forward passes (= speculation rounds + resamples)
    pub target_forward_passes: usize,
}

/// Single forward pass through a model, returning logits
fn forward_single(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    token_id: u32,
    position: usize,
    prefetcher: &Prefetcher,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let n_embd = gguf.n_embd() as usize;
    let vocab_size = gguf.vocab_size() as usize;

    // Embed token
    let mut hidden_state =
        crate::inference::transformer::embed_token(gguf, streamer, token_id, n_embd);

    // Run through all layers; the GPU may have applied the head too.
    let ready = crate::inference::transformer::forward_pass_pub(
        gguf,
        streamer,
        layer_cache,
        kv_cache,
        &mut hidden_state,
        position,
        prefetcher,
    )?;

    // Project to logits (weights in VRAM or read from the mmap; no per-token copy)
    let logits = ready.unwrap_or_else(|| {
        crate::inference::output_head::OutputHead::streaming(gguf, streamer, vocab_size, n_embd)
            .logits(&hidden_state, crate::metal::compute::MetalCompute::shared())
    });

    Ok((logits, hidden_state))
}

/// Run `tokens` through a model in one batch at positions `position..`, and
/// return each one's logits: one pass for the target to check every draft
/// token, instead of one pass per token. They are computed as decoding the
/// tokens one at a time computes them (`transformer::decode_on_gpus`), in
/// passes of at most `GPU_BATCH_MAX` tokens: a longer batch would take the
/// prefill path, whose numbers differ slightly.
fn forward_batch(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    tokens: &[u32],
    position: usize,
    prefetcher: &Prefetcher,
) -> Result<Vec<Vec<f32>>> {
    use crate::inference::transformer::{batch_forward_logits, embed_token, GPU_BATCH_MAX};
    let n_embd = gguf.n_embd() as usize;
    let mut out = Vec::with_capacity(tokens.len());
    for (i, chunk) in tokens.chunks(GPU_BATCH_MAX).enumerate() {
        let embeddings: Vec<Vec<f32>> = chunk
            .iter()
            .map(|&t| embed_token(gguf, streamer, t, n_embd))
            .collect();
        let at = position + i * GPU_BATCH_MAX;
        let (hidden, ready) = batch_forward_logits(
            gguf,
            streamer,
            layer_cache,
            kv_cache,
            &embeddings,
            at,
            prefetcher,
        )?;
        if let Some(logits) = ready {
            out.extend(logits);
            continue;
        }
        let head = crate::inference::output_head::OutputHead::streaming(
            gguf,
            streamer,
            gguf.vocab_size() as usize,
            n_embd,
        );
        let compute = crate::metal::compute::MetalCompute::shared();
        out.extend(hidden.iter().map(|h| head.logits(h, compute)));
    }
    Ok(out)
}

/// Run `tokens` through a model in one batch at positions `position..`,
/// adding them to its KV cache; returns their final hidden states.
fn prefill(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    tokens: &[u32],
    position: usize,
    prefetcher: &Prefetcher,
) -> Result<Vec<Vec<f32>>> {
    let n_embd = gguf.n_embd() as usize;
    let embeddings: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&t| crate::inference::transformer::embed_token(gguf, streamer, t, n_embd))
        .collect();
    crate::inference::transformer::batch_forward(
        gguf,
        streamer,
        layer_cache,
        kv_cache,
        &embeddings,
        position,
        prefetcher,
    )
}

/// Prefill a model with the whole prompt, as decoding without a draft model
/// does (`transformer::batch_prefill`), and return the logits after it.
/// With the same prefill, the first token and the cache every later token
/// attends to are the same as without a draft model.
fn prefill_prompt(
    gguf: &GgufFile,
    streamer: &SsdStreamer,
    layer_cache: &mut LayerCache,
    kv_cache: &mut KvCache,
    tokens: &[u32],
    prefetcher: &Prefetcher,
) -> Result<Vec<f32>> {
    let n_embd = gguf.n_embd() as usize;
    let embeddings: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&t| crate::inference::transformer::embed_token(gguf, streamer, t, n_embd))
        .collect();
    let hidden = crate::inference::transformer::batch_prefill(
        gguf,
        streamer,
        layer_cache,
        kv_cache,
        &embeddings,
        0,
        prefetcher,
    )?;
    Ok(crate::inference::output_head::OutputHead::streaming(
        gguf,
        streamer,
        gguf.vocab_size() as usize,
        n_embd,
    )
    .logits(&hidden, crate::metal::compute::MetalCompute::shared()))
}

/// The distribution to sample the next token from, with `f`'s temperature,
/// top-k and top-p; filtered-out tokens get 0. At temperature 0 all of it is
/// on the most likely token, so sampling is greedy and a draft token is
/// accepted exactly when the target would pick it.
fn logits_to_probs(logits: &[f32], f: &ProbFilter) -> Vec<f32> {
    if logits.is_empty() {
        return vec![];
    }
    let mut probs = vec![0.0; logits.len()];
    if f.temperature < 1e-6 {
        // The same choice between equal logits as `Sampler`'s greedy path.
        let best = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map_or(0, |(i, _)| i);
        probs[best] = 1.0;
        return probs;
    }
    let by_logit = |a: &usize, b: &usize| {
        logits[*b]
            .partial_cmp(&logits[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    };
    // Top-k on the logits, then softmax over what is left, as `Sampler` does.
    let mut kept: Vec<usize> = (0..logits.len()).collect();
    if f.top_k > 0 && f.top_k < kept.len() {
        kept.select_nth_unstable_by(f.top_k - 1, by_logit);
        kept.truncate(f.top_k);
    }
    kept.sort_unstable_by(by_logit);
    let max_val = logits[kept[0]] / f.temperature;
    let mut sum = 0.0f32;
    for &i in &kept {
        let p = (logits[i] / f.temperature - max_val).exp();
        probs[i] = p;
        sum += p;
    }
    // Top-p: the most likely tokens until their share reaches `top_p`.
    let mut nucleus = kept.len();
    if f.top_p < 1.0 && sum > 0.0 {
        let mut cumulative = 0.0f32;
        for (n, &i) in kept.iter().enumerate() {
            cumulative += probs[i] / sum;
            if cumulative >= f.top_p {
                nucleus = n + 1;
                break;
            }
        }
    }
    let total: f32 = kept[..nucleus].iter().map(|&i| probs[i]).sum();
    for &i in &kept[nucleus..] {
        probs[i] = 0.0;
    }
    if total > 0.0 {
        for &i in &kept[..nucleus] {
            probs[i] /= total;
        }
    }
    probs
}

/// Refuse a draft model whose vocabulary differs from the target's: only
/// the tokens both have could be produced, so the text would not be the
/// target's.
pub fn check_vocab(target: &GgufFile, draft: &GgufFile) -> Result<()> {
    let (t, d) = (target.vocab_size(), draft.vocab_size());
    if t != d {
        bail!(
            "the draft model's vocabulary ({d} tokens) differs from the model's ({t}); \
             speculative decoding needs a draft model with the same tokenizer"
        );
    }
    Ok(())
}

/// Sample from a probability distribution
fn sample_from_probs(probs: &[f32], rng: &mut XorShift64) -> u32 {
    let r = rng.next_f32();
    let mut cumulative = 0.0f32;
    // Rounding can leave r above the sum: fall back to the last token that
    // has any probability, not to one that top-k or top-p removed.
    let mut last = probs.len().saturating_sub(1);
    for (i, &p) in probs.iter().enumerate() {
        if p <= 0.0 {
            continue;
        }
        cumulative += p;
        last = i;
        if r <= cumulative {
            return i as u32;
        }
    }
    last as u32
}

/// Simple RNG for speculative decoding acceptance checks
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new() -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        Self {
            state: seed ^ 0x517cc1b727220a95,
        }
    }

    fn next_f32(&mut self) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        ((self.state >> 11) as f64 / (1u64 << 53) as f64) as f32
    }
}

/// Run speculative decoding with a draft model
///
/// The draft model runs autoregressively to propose K tokens.
/// The target model then verifies them, accepting a prefix and
/// resampling the first rejected position.
pub fn generate_speculative(
    // Target (large) model
    target_gguf: &GgufFile,
    target_streamer: &SsdStreamer,
    target_cache: &mut LayerCache,
    // Draft (small) model
    draft_gguf: &GgufFile,
    draft_streamer: &SsdStreamer,
    draft_cache: &mut LayerCache,
    // Shared
    prompt: &str,
    config: &SpeculativeConfig,
) -> Result<SpeculativeResult> {
    let t_n_embd = target_gguf.n_embd() as usize;
    let t_n_layers = target_gguf.n_layers();
    let t_n_head = target_gguf.n_head() as usize;
    let t_n_head_kv = target_gguf.n_head_kv() as usize;
    let t_head_dim = t_n_embd / t_n_head;
    let t_vocab_size = target_gguf.vocab_size() as usize;
    let t_n_ctx = target_gguf.n_ctx() as usize;

    let d_n_embd = draft_gguf.n_embd() as usize;
    let d_n_layers = draft_gguf.n_layers();
    let d_n_head = draft_gguf.n_head() as usize;
    let d_n_head_kv = draft_gguf.n_head_kv() as usize;
    let d_head_dim = d_n_embd / d_n_head;
    let d_vocab_size = draft_gguf.vocab_size() as usize;
    let d_n_ctx = draft_gguf.n_ctx() as usize;

    if t_n_embd == 0 || d_n_embd == 0 {
        bail!("Invalid model dimensions");
    }

    check_vocab(target_gguf, draft_gguf)?;
    let vocab_size = t_vocab_size.min(d_vocab_size);

    info!(
        "Speculative decoding: target={}L/{}d, draft={}L/{}d, K={}",
        t_n_layers, t_n_embd, d_n_layers, d_n_embd, config.draft_ahead
    );

    let target_prefetcher = Prefetcher::new(PrefetchStrategy::LookAhead(2));
    let draft_prefetcher = Prefetcher::new(PrefetchStrategy::LookAhead(2));

    // Initialize KV caches
    let mut target_kv = KvCache::new(t_n_layers as usize, t_n_head_kv, t_head_dim, t_n_ctx);
    let mut draft_kv = KvCache::new(d_n_layers as usize, d_n_head_kv, d_head_dim, d_n_ctx);

    // Use target model's tokenizer
    let tokenizer = SimpleTokenizer::from_gguf(target_gguf);
    let tokens = tokenizer.encode(prompt);
    let prompt_len = tokens.len();
    info!("Prompt tokens: {}", prompt_len);
    if tokens.is_empty() {
        bail!("empty prompt");
    }

    let start = Instant::now();

    // Prefill both models with the prompt; the first token comes from the
    // target's logits after it. Then every round feeds the last token so
    // far, which neither cache holds yet.
    let first_logits = prefill_prompt(
        target_gguf,
        target_streamer,
        target_cache,
        &mut target_kv,
        &tokens,
        &target_prefetcher,
    )?;
    prefill(
        draft_gguf,
        draft_streamer,
        draft_cache,
        &mut draft_kv,
        &tokens,
        0,
        &draft_prefetcher,
    )?;

    let prefill_time = start.elapsed();
    info!(
        "Prefill (batch): {} tokens in {:.2}ms",
        prompt_len,
        prefill_time.as_millis()
    );

    let decode_start = Instant::now();
    let mut generated_tokens: Vec<u32> = Vec::new();
    let mut rng = XorShift64::new();
    let first = sample_from_probs(
        &logits_to_probs(&first_logits[..vocab_size], &config.filter()),
        &mut rng,
    );
    if first != tokenizer.eos_id && first != 0 && config.max_tokens > 0 {
        generated_tokens.push(first);
    }
    // The cache holds the prompt; the first round feeds `first` here.
    let mut pos = prompt_len;
    let mut draft_total = 0usize;
    let mut draft_accepted = 0usize;
    let mut target_passes = 0usize;

    // Adaptive draft length controller
    let mut drafter = AdaptiveDrafter::new(
        config.draft_ahead,
        1,
        config.draft_ahead * 3, // allow up to 3x initial K
    );

    while !generated_tokens.is_empty() && generated_tokens.len() < config.max_tokens {
        if target_kv.is_full() || draft_kv.is_full() {
            info!("KV cache full, stopping");
            break;
        }

        // === DRAFT PHASE ===
        // Draft model generates K candidate tokens (K is adaptive or fixed)
        let current_k = if config.adaptive {
            drafter.k()
        } else {
            config.draft_ahead
        };
        let _draft_start_pos = pos;
        let draft_kv_start = draft_kv.seq_len();
        let _target_kv_start = target_kv.seq_len();
        let mut draft_tokens: Vec<u32> = Vec::with_capacity(current_k);
        let mut draft_logits_list: Vec<Vec<f32>> = Vec::with_capacity(current_k);

        // The last token so far, which neither cache holds yet.
        let start_token = *generated_tokens.last().expect("checked by the loop");
        let mut current_token = start_token;

        for k in 0..current_k {
            if draft_kv.is_full() {
                break;
            }

            let (logits, _) = forward_single(
                draft_gguf,
                draft_streamer,
                draft_cache,
                &mut draft_kv,
                current_token,
                pos + k,
                &draft_prefetcher,
            )?;

            let probs = logits_to_probs(&logits[..vocab_size], &config.filter());
            let token_id = sample_from_probs(&probs, &mut rng);

            if token_id == tokenizer.eos_id || token_id == 0 {
                break;
            }

            draft_tokens.push(token_id);
            draft_logits_list.push(logits);
            current_token = token_id;
        }

        draft_total += draft_tokens.len();

        if draft_tokens.is_empty() {
            // Draft produced nothing (EOS), do one target pass to confirm
            let (target_logits, _) = forward_single(
                target_gguf,
                target_streamer,
                target_cache,
                &mut target_kv,
                current_token,
                pos,
                &target_prefetcher,
            )?;
            target_passes += 1;

            let target_probs = logits_to_probs(&target_logits[..vocab_size], &config.filter());
            let final_token = sample_from_probs(&target_probs, &mut rng);

            // Also advance draft KV to stay in sync, unless drafting already
            // fed it this token before it proposed the end.
            if draft_kv.seq_len() == draft_kv_start {
                let _ = forward_single(
                    draft_gguf,
                    draft_streamer,
                    draft_cache,
                    &mut draft_kv,
                    current_token,
                    pos,
                    &draft_prefetcher,
                );
            }

            if final_token == tokenizer.eos_id || final_token == 0 {
                break;
            }
            generated_tokens.push(final_token);
            pos += 1;
            continue;
        }

        // === VERIFY PHASE ===
        // Target model processes the original token + all K draft tokens
        // We run target forward pass for each draft token position to get logits
        // Target logits at the start and after each draft token, in one pass.
        let mut batch = vec![start_token];
        batch.extend_from_slice(&draft_tokens);
        let target_logits_list = forward_batch(
            target_gguf,
            target_streamer,
            target_cache,
            &mut target_kv,
            &batch,
            pos,
            &target_prefetcher,
        )?;
        target_passes += 1;

        // === ACCEPTANCE PHASE ===
        // For each draft token k, compare p_target(x_k) vs p_draft(x_k)
        // Accept with probability min(1, p_target / p_draft)
        let mut n_accepted = 0usize;
        // The target chose to end the text here.
        let mut ended = false;

        for k in 0..draft_tokens.len() {
            let draft_probs =
                logits_to_probs(&draft_logits_list[k][..vocab_size], &config.filter());
            let target_probs =
                logits_to_probs(&target_logits_list[k][..vocab_size], &config.filter());

            let token = draft_tokens[k] as usize;
            let p_draft = if token < draft_probs.len() {
                draft_probs[token]
            } else {
                0.0
            };
            let p_target = if token < target_probs.len() {
                target_probs[token]
            } else {
                0.0
            };

            // Accept with probability min(1, p_target / p_draft)
            let accept_prob = if p_draft > 0.0 {
                (p_target / p_draft).min(1.0)
            } else {
                0.0
            };
            let r = rng.next_f32();

            if r < accept_prob {
                // Accept this draft token
                generated_tokens.push(draft_tokens[k]);
                n_accepted += 1;
                debug!(
                    "Accept draft token {} (p_t={:.4}, p_d={:.4}, ratio={:.4})",
                    draft_tokens[k], p_target, p_draft, accept_prob
                );
            } else {
                // Reject — resample from adjusted distribution: max(0, p_target - p_draft)
                debug!(
                    "Reject draft token {} at position {} (p_t={:.4}, p_d={:.4})",
                    draft_tokens[k], k, p_target, p_draft
                );

                let mut adjusted: Vec<f32> = target_probs
                    .iter()
                    .zip(draft_probs.iter())
                    .map(|(&pt, &pd)| (pt - pd).max(0.0))
                    .collect();
                let adj_sum: f32 = adjusted.iter().sum();
                if adj_sum > 0.0 {
                    for p in adjusted.iter_mut() {
                        *p /= adj_sum;
                    }
                } else {
                    // Fallback to target distribution
                    adjusted = target_probs.clone();
                }
                let resampled = sample_from_probs(&adjusted, &mut rng);
                if resampled != tokenizer.eos_id && resampled != 0 {
                    generated_tokens.push(resampled);
                } else {
                    ended = true;
                }
                break;
            }
        }

        // If all K tokens were accepted, sample one bonus token from the last target logits
        if n_accepted == draft_tokens.len() {
            let last_target_probs = logits_to_probs(
                &target_logits_list[draft_tokens.len()][..vocab_size],
                &config.filter(),
            );
            let bonus_token = sample_from_probs(&last_target_probs, &mut rng);
            if bonus_token != tokenizer.eos_id && bonus_token != 0 {
                generated_tokens.push(bonus_token);
                n_accepted += 1; // count the bonus
            } else {
                ended = true;
            }
        }

        draft_accepted += n_accepted.min(draft_tokens.len());

        // Without a new token the next round would be this one again.
        if ended {
            break;
        }

        // Update adaptive drafter with this round's results
        if config.adaptive {
            drafter.update(draft_tokens.len(), n_accepted.min(draft_tokens.len()));
            debug!(
                "Adaptive K: {} (acceptance EMA: {:.2})",
                drafter.k(),
                drafter.acceptance_rate()
            );
        }

        // Rollback KV caches to only include accepted positions
        // (the last token is fed in the next round).
        let new_total_pos = prompt_len + generated_tokens.len() - 1;
        // Rollback both KV caches to match actual accepted length
        target_kv.rollback(new_total_pos);
        // The draft's cache holds the round's first token and the drafts it
        // fed, in order, so it is right up to the accepted ones; only what it
        // never fed (the last draft, when all were accepted) is replayed.
        draft_kv.rollback(draft_kv.seq_len().min(new_total_pos));

        // Re-sync draft KV cache by replaying accepted tokens it lacks
        let draft_replay_start = draft_kv.seq_len();
        for i in draft_replay_start..new_total_pos {
            let tok = if i < prompt_len {
                tokens[i]
            } else {
                generated_tokens[i - prompt_len]
            };
            let _ = forward_single(
                draft_gguf,
                draft_streamer,
                draft_cache,
                &mut draft_kv,
                tok,
                i,
                &draft_prefetcher,
            );
        }

        pos = new_total_pos;

        // Check for EOS in generated tokens
        if let Some(&last) = generated_tokens.last() {
            if last == tokenizer.eos_id || last == 0 {
                generated_tokens.pop(); // remove EOS from output
                break;
            }
        }
    }

    // The last round may add a few more than asked for.
    generated_tokens.truncate(config.max_tokens);
    let decode_time = decode_start.elapsed();
    let token_count = generated_tokens.len();
    let tokens_per_sec = if decode_time.as_secs_f64() > 0.0 {
        token_count as f64 / decode_time.as_secs_f64()
    } else {
        0.0
    };

    let acceptance_rate = if draft_total > 0 {
        draft_accepted as f64 / draft_total as f64
    } else {
        0.0
    };

    info!(
        "Speculative decode: {} tokens in {:.2}ms ({:.1} tok/s)",
        token_count,
        decode_time.as_millis(),
        tokens_per_sec
    );
    info!(
        "Draft: {}/{} accepted ({:.1}%), target passes: {} (vs {} without speculation)",
        draft_accepted,
        draft_total,
        acceptance_rate * 100.0,
        target_passes,
        token_count
    );
    if config.adaptive {
        info!(
            "Adaptive draft length: final K={}, EMA acceptance={:.2}",
            drafter.k(),
            drafter.acceptance_rate()
        );
    }

    let text = tokenizer.decode(&generated_tokens);

    Ok(SpeculativeResult {
        text,
        token_count,
        tokens_per_sec,
        prompt_tokens: prompt_len,
        kv_cache_bytes: target_kv.size_bytes() + draft_kv.size_bytes(),
        draft_tokens_total: draft_total,
        draft_tokens_accepted: draft_accepted,
        acceptance_rate,
        target_forward_passes: target_passes,
    })
}

/// Streaming speculative generator
pub struct SpeculativeStreamingGenerator<'a> {
    // Target model
    target_gguf: &'a GgufFile,
    target_streamer: &'a SsdStreamer,
    target_cache: &'a mut LayerCache,
    target_kv: KvCache,
    target_prefetcher: Prefetcher,
    // Draft model
    draft_gguf: &'a GgufFile,
    draft_streamer: &'a SsdStreamer,
    draft_cache: &'a mut LayerCache,
    draft_kv: KvCache,
    draft_prefetcher: Prefetcher,
    // State
    tokenizer: SimpleTokenizer,
    rng: XorShift64,
    filter: ProbFilter,
    vocab_size: usize,
    draft_ahead: usize,
    adaptive: bool,
    drafter: AdaptiveDrafter,
    position: usize,
    /// How many prompt tokens were prefilled: all of them.
    prefill_len: usize,
    remaining: usize,
    done: bool,
    /// The target chose to end the text: hand out what is buffered, then stop.
    ended: bool,
    // Buffer for tokens accepted in a single speculation round
    pending_tokens: Vec<u32>,
    pending_idx: usize,
    last_token: u32,
    /// Every generated token: the tokens at positions `prefill_len..`.
    tail: Vec<u32>,
    // Stats
    pub draft_total: usize,
    pub draft_accepted: usize,
    pub target_passes: usize,
}

impl<'a> SpeculativeStreamingGenerator<'a> {
    /// Get the next token string, or None if done
    pub fn next_token(&mut self) -> Result<Option<String>> {
        if self.done {
            return Ok(None);
        }

        // Return buffered tokens first
        if self.pending_idx < self.pending_tokens.len() {
            let token_id = self.pending_tokens[self.pending_idx];
            self.pending_idx += 1;
            return Ok(Some(self.tokenizer.decode_token(token_id)));
        }

        if self.remaining == 0 || self.ended {
            self.done = true;
            return Ok(None);
        }

        // Run one speculation round
        self.pending_tokens.clear();
        self.pending_idx = 0;

        self.speculate_round()?;

        if self.pending_tokens.is_empty() {
            self.done = true;
            return Ok(None);
        }

        // The last round may add a few more than asked for.
        self.pending_tokens.truncate(self.remaining);
        let token_id = self.pending_tokens[0];
        self.pending_idx = 1;
        self.remaining = self.remaining.saturating_sub(self.pending_tokens.len());
        Ok(Some(self.tokenizer.decode_token(token_id)))
    }

    fn speculate_round(&mut self) -> Result<()> {
        if self.target_kv.is_full() || self.draft_kv.is_full() {
            return Ok(());
        }

        let draft_kv_start = self.draft_kv.seq_len();

        // Draft K tokens (adaptive or fixed)
        let current_k = if self.adaptive {
            self.drafter.k()
        } else {
            self.draft_ahead
        };
        let mut draft_tokens = Vec::with_capacity(current_k);
        let mut draft_logits_list = Vec::with_capacity(current_k);
        let mut current_token = self.last_token;

        for k in 0..current_k {
            if self.draft_kv.is_full() {
                break;
            }
            let (logits, _) = forward_single(
                self.draft_gguf,
                self.draft_streamer,
                self.draft_cache,
                &mut self.draft_kv,
                current_token,
                self.position + k,
                &self.draft_prefetcher,
            )?;
            let probs = logits_to_probs(&logits[..self.vocab_size], &self.filter);
            let token_id = sample_from_probs(&probs, &mut self.rng);
            if token_id == self.tokenizer.eos_id || token_id == 0 {
                break;
            }
            draft_tokens.push(token_id);
            draft_logits_list.push(logits);
            current_token = token_id;
        }

        self.draft_total += draft_tokens.len();

        if draft_tokens.is_empty() {
            // No draft tokens — do single target pass
            let (target_logits, _) = forward_single(
                self.target_gguf,
                self.target_streamer,
                self.target_cache,
                &mut self.target_kv,
                self.last_token,
                self.position,
                &self.target_prefetcher,
            )?;
            self.target_passes += 1;
            // Unless drafting already fed it this token.
            if self.draft_kv.seq_len() == draft_kv_start {
                let _ = forward_single(
                    self.draft_gguf,
                    self.draft_streamer,
                    self.draft_cache,
                    &mut self.draft_kv,
                    self.last_token,
                    self.position,
                    &self.draft_prefetcher,
                );
            }
            let probs = logits_to_probs(&target_logits[..self.vocab_size], &self.filter);
            let token_id = sample_from_probs(&probs, &mut self.rng);
            if token_id != self.tokenizer.eos_id && token_id != 0 {
                self.pending_tokens.push(token_id);
                self.last_token = token_id;
                self.tail.push(token_id);
                self.position += 1;
            }
            return Ok(());
        }

        // Verify with target model: its logits at the start and after each
        // draft token, in one pass.
        let mut batch = vec![self.last_token];
        batch.extend_from_slice(&draft_tokens);
        let target_logits_list = forward_batch(
            self.target_gguf,
            self.target_streamer,
            self.target_cache,
            &mut self.target_kv,
            &batch,
            self.position,
            &self.target_prefetcher,
        )?;
        self.target_passes += 1;

        // Accept/reject
        let mut n_accepted = 0usize;
        for k in 0..draft_tokens.len() {
            let draft_probs =
                logits_to_probs(&draft_logits_list[k][..self.vocab_size], &self.filter);
            let target_probs =
                logits_to_probs(&target_logits_list[k][..self.vocab_size], &self.filter);
            let token = draft_tokens[k] as usize;
            let p_d = if token < draft_probs.len() {
                draft_probs[token]
            } else {
                0.0
            };
            let p_t = if token < target_probs.len() {
                target_probs[token]
            } else {
                0.0
            };
            let accept_prob = if p_d > 0.0 { (p_t / p_d).min(1.0) } else { 0.0 };

            if self.rng.next_f32() < accept_prob {
                self.pending_tokens.push(draft_tokens[k]);
                n_accepted += 1;
            } else {
                // Reject and resample
                let mut adjusted: Vec<f32> = target_probs
                    .iter()
                    .zip(draft_probs.iter())
                    .map(|(&pt, &pd)| (pt - pd).max(0.0))
                    .collect();
                let s: f32 = adjusted.iter().sum();
                if s > 0.0 {
                    for p in adjusted.iter_mut() {
                        *p /= s;
                    }
                } else {
                    adjusted = target_probs;
                }
                let resampled = sample_from_probs(&adjusted, &mut self.rng);
                if resampled != self.tokenizer.eos_id && resampled != 0 {
                    self.pending_tokens.push(resampled);
                } else {
                    self.ended = true;
                }
                break;
            }
        }

        // Bonus token if all accepted
        if n_accepted == draft_tokens.len() {
            let last_probs = logits_to_probs(
                &target_logits_list[draft_tokens.len()][..self.vocab_size],
                &self.filter,
            );
            let bonus = sample_from_probs(&last_probs, &mut self.rng);
            if bonus != self.tokenizer.eos_id && bonus != 0 {
                self.pending_tokens.push(bonus);
            } else {
                self.ended = true;
            }
        }

        self.draft_accepted += n_accepted.min(draft_tokens.len());

        // Update adaptive drafter
        if self.adaptive {
            self.drafter
                .update(draft_tokens.len(), n_accepted.min(draft_tokens.len()));
        }

        // Update state
        for &tok in &self.pending_tokens {
            self.tail.push(tok);
        }
        if let Some(&last) = self.pending_tokens.last() {
            self.last_token = last;
        }

        // Rollback and re-sync KV caches
        // (the last token is fed in the next round).
        let new_total = self.prefill_len + self.tail.len() - 1;
        self.target_kv.rollback(new_total);
        // Right up to the accepted drafts (see generate_speculative).
        self.draft_kv
            .rollback(self.draft_kv.seq_len().min(new_total));

        // Re-sync draft
        let replay_from = self.draft_kv.seq_len();
        for i in replay_from..new_total {
            let tok = self.tail[i - self.prefill_len];
            let _ = forward_single(
                self.draft_gguf,
                self.draft_streamer,
                self.draft_cache,
                &mut self.draft_kv,
                tok,
                i,
                &self.draft_prefetcher,
            );
        }

        self.position = new_total;
        Ok(())
    }
}

/// Create a speculative streaming generator
pub fn generate_speculative_streaming<'a>(
    target_gguf: &'a GgufFile,
    target_streamer: &'a SsdStreamer,
    target_cache: &'a mut LayerCache,
    draft_gguf: &'a GgufFile,
    draft_streamer: &'a SsdStreamer,
    draft_cache: &'a mut LayerCache,
    prompt: &str,
    config: &SpeculativeConfig,
) -> Result<SpeculativeStreamingGenerator<'a>> {
    let t_n_embd = target_gguf.n_embd() as usize;
    let t_n_layers = target_gguf.n_layers();
    let t_n_head = target_gguf.n_head() as usize;
    let t_n_head_kv = target_gguf.n_head_kv() as usize;
    let t_head_dim = t_n_embd / t_n_head;
    let t_n_ctx = target_gguf.n_ctx() as usize;

    let d_n_embd = draft_gguf.n_embd() as usize;
    let d_n_layers = draft_gguf.n_layers();
    let d_n_head = draft_gguf.n_head() as usize;
    let d_n_head_kv = draft_gguf.n_head_kv() as usize;
    let d_head_dim = d_n_embd / d_n_head;
    let d_n_ctx = draft_gguf.n_ctx() as usize;

    check_vocab(target_gguf, draft_gguf)?;
    let vocab_size = target_gguf.vocab_size() as usize;

    let target_prefetcher = Prefetcher::new(PrefetchStrategy::LookAhead(2));
    let draft_prefetcher = Prefetcher::new(PrefetchStrategy::LookAhead(2));

    let mut target_kv = KvCache::new(t_n_layers as usize, t_n_head_kv, t_head_dim, t_n_ctx);
    let mut draft_kv = KvCache::new(d_n_layers as usize, d_n_head_kv, d_head_dim, d_n_ctx);

    let tokenizer = SimpleTokenizer::from_gguf(target_gguf);
    let tokens = tokenizer.encode(prompt);
    if tokens.is_empty() {
        bail!("empty prompt");
    }
    let prefill_len = tokens.len();

    // As in generate_speculative: the whole prompt, and the first token from
    // the target's logits after it.
    let first_logits = prefill_prompt(
        target_gguf,
        target_streamer,
        target_cache,
        &mut target_kv,
        &tokens,
        &target_prefetcher,
    )?;
    prefill(
        draft_gguf,
        draft_streamer,
        draft_cache,
        &mut draft_kv,
        &tokens,
        0,
        &draft_prefetcher,
    )?;
    let filter = config.filter();
    let mut rng = XorShift64::new();
    let first = sample_from_probs(
        &logits_to_probs(&first_logits[..vocab_size], &filter),
        &mut rng,
    );
    let done = first == tokenizer.eos_id || first == 0 || config.max_tokens == 0;

    Ok(SpeculativeStreamingGenerator {
        target_gguf,
        target_streamer,
        target_cache,
        target_kv,
        target_prefetcher,
        draft_gguf,
        draft_streamer,
        draft_cache,
        draft_kv,
        draft_prefetcher,
        tokenizer,
        rng,
        filter,
        vocab_size,
        draft_ahead: config.draft_ahead,
        adaptive: config.adaptive,
        drafter: AdaptiveDrafter::new(config.draft_ahead, 1, config.draft_ahead * 3),
        position: prefill_len,
        prefill_len,
        // `first` is handed out before any round.
        remaining: config.max_tokens.saturating_sub(1),
        done,
        ended: false,
        pending_tokens: vec![first],
        pending_idx: 0,
        last_token: first,
        tail: vec![first],
        draft_total: 0,
        draft_accepted: 0,
        target_passes: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Temperature only, no top-k or top-p.
    fn temp(temperature: f32) -> ProbFilter {
        ProbFilter {
            temperature,
            top_k: 0,
            top_p: 1.0,
        }
    }

    #[test]
    fn test_logits_to_probs_top_k_top_p() {
        let logits = [1.0, 4.0, 3.0, 2.0, 0.0];
        let sampler_like = |top_k, top_p| {
            logits_to_probs(
                &logits,
                &ProbFilter {
                    temperature: 1.0,
                    top_k,
                    top_p,
                },
            )
        };
        // Top-2: softmax over logits 4 and 3 only.
        let p = sampler_like(2, 1.0);
        let e = 1.0f32.exp();
        assert!((p[1] - e / (e + 1.0)).abs() < 1e-6, "{p:?}");
        assert!((p[2] - 1.0 / (e + 1.0)).abs() < 1e-6, "{p:?}");
        assert_eq!((p[0], p[3], p[4]), (0.0, 0.0, 0.0));
        // Top-p 0.9 over all five: 4, 3 and 2 make up 0.94 of the mass.
        let p = sampler_like(0, 0.9);
        assert!(p[1] > p[2] && p[2] > p[3] && p[3] > 0.0, "{p:?}");
        assert_eq!((p[0], p[4]), (0.0, 0.0));
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        // Top-p small enough leaves only the best token.
        assert_eq!(sampler_like(3, 0.1), [0.0, 1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_logits_to_probs_sums_to_one() {
        let logits = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let probs = logits_to_probs(&logits, &temp(1.0));
        let sum: f32 = probs.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "Probs should sum to 1.0, got {}",
            sum
        );
    }

    #[test]
    fn test_logits_to_probs_temperature_sharpening() {
        let logits = vec![1.0, 2.0, 3.0];
        let probs_hot = logits_to_probs(&logits, &temp(2.0));
        let probs_cold = logits_to_probs(&logits, &temp(0.1));
        // Cold temperature should make distribution sharper (max prob higher)
        let max_hot = probs_hot.iter().cloned().fold(0.0f32, f32::max);
        let max_cold = probs_cold.iter().cloned().fold(0.0f32, f32::max);
        assert!(max_cold > max_hot, "Cold temp should be sharper");
    }

    #[test]
    fn test_temperature_zero_is_greedy() {
        let probs = logits_to_probs(&[1.0, 2.9, 3.0, -4.0], &temp(0.0));
        assert_eq!(probs, [0.0, 0.0, 1.0, 0.0]);
        let mut rng = XorShift64::new();
        for _ in 0..100 {
            assert_eq!(sample_from_probs(&probs, &mut rng), 2);
        }
    }

    #[test]
    fn test_xorshift_range() {
        let mut rng = XorShift64::new();
        for _ in 0..1000 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v), "RNG value {} out of range", v);
        }
    }

    #[test]
    fn test_sample_from_probs_deterministic() {
        let probs = vec![0.0, 0.0, 1.0, 0.0];
        let mut rng = XorShift64::new();
        // With prob=1.0 at index 2, should always return 2
        for _ in 0..100 {
            assert_eq!(sample_from_probs(&probs, &mut rng), 2);
        }
    }

    #[test]
    fn test_sample_from_probs_never_picks_filtered_token() {
        // Sums to 0.6, so r is above the sum about 40% of the time.
        let probs = vec![0.3, 0.0, 0.3, 0.0, 0.0];
        let mut rng = XorShift64::new();
        for _ in 0..10_000 {
            let t = sample_from_probs(&probs, &mut rng);
            assert!(t == 0 || t == 2, "picked token {t} with probability 0");
        }
    }

    #[test]
    fn test_adaptive_drafter_increases_k() {
        let mut drafter = AdaptiveDrafter::new(5, 1, 15);
        assert_eq!(drafter.k(), 5);
        // Simulate high acceptance rate
        for _ in 0..5 {
            drafter.update(5, 5); // 100% acceptance
        }
        assert!(
            drafter.k() > 5,
            "K should increase with high acceptance, got {}",
            drafter.k()
        );
    }

    #[test]
    fn test_adaptive_drafter_decreases_k() {
        let mut drafter = AdaptiveDrafter::new(5, 1, 15);
        // Simulate low acceptance rate
        for _ in 0..5 {
            drafter.update(5, 1); // 20% acceptance
        }
        assert!(
            drafter.k() < 5,
            "K should decrease with low acceptance, got {}",
            drafter.k()
        );
    }

    #[test]
    fn test_adaptive_drafter_respects_bounds() {
        let mut drafter = AdaptiveDrafter::new(3, 2, 4);
        // Drive acceptance very low
        for _ in 0..20 {
            drafter.update(5, 0); // 0% acceptance
        }
        assert!(drafter.k() >= 2, "K should not go below min_k");
        // Drive acceptance very high
        let mut drafter2 = AdaptiveDrafter::new(3, 2, 4);
        for _ in 0..20 {
            drafter2.update(5, 5); // 100% acceptance
        }
        assert!(drafter2.k() <= 4, "K should not exceed max_k");
    }

    #[test]
    fn test_kv_cache_rollback() {
        let mut cache = KvCache::new(2, 4, 64, 2048);
        // Add 5 positions
        for _ in 0..5 {
            let k = vec![1.0f32; 4 * 64];
            let v = vec![2.0f32; 4 * 64];
            cache.layer_mut(0).append(k.clone(), v.clone());
            cache.layer_mut(1).append(k, v);
        }
        assert_eq!(cache.seq_len(), 5);

        // Rollback to 3
        cache.rollback(3);
        assert_eq!(cache.seq_len(), 3);
        assert_eq!(cache.layer(0).seq_len(), 3);
        assert_eq!(cache.layer(1).seq_len(), 3);
    }
}
