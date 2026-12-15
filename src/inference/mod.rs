pub mod attention;
pub mod awq;
pub mod batch_scheduler;
pub mod bpe_gpt2;
pub mod chat;
pub mod chat_template;
pub mod deepseek2;
pub mod experts;
pub mod feed_forward;
pub mod flash_attention;
pub mod gemma4;
pub mod glm4;
pub mod gqa;
pub mod grammar;
pub mod h2o_cache;
pub mod hot_experts;
pub mod json_mode;
pub mod kv_cache;
pub mod lora;
pub mod mmap_kv_cache;
pub mod moe;
pub mod output_head;
pub mod paged_attention;
pub mod perplexity;
pub mod prompt_cache;
pub mod qmatmul;
pub mod quantized_kv_cache;
pub mod qwen3next;
pub mod qwen4exp;
pub mod rope_scaling;
pub mod sampler;
pub mod sliding_window;
pub mod speculative;
pub mod tensor_parallel;
pub mod tokenizer;
pub mod tool_use;
pub mod transformer;
#[allow(clippy::needless_range_loop, clippy::excessive_precision)]
pub mod vision;
pub mod weights;

/// Architectures the general transformer (`transformer.rs`) runs. Models
/// built on Llama's layers, such as Mistral, Mixtral and TinyLlama, declare
/// `llama` in their GGUF files.
pub const TRANSFORMER_ARCHS: [&str; 1] = ["llama"];

/// Fail unless ssd-llm can run a model of architecture `arch`. With
/// `qwen3next` false, only the general transformer's architectures count
/// (for commands that don't support the Qwen3-Next family).
///
/// Without this check, an unknown architecture would run through the Llama
/// code and produce nonsense instead of an error.
pub fn check_arch(arch: &str, qwen3next: bool) -> anyhow::Result<()> {
    if TRANSFORMER_ARCHS.contains(&arch) || (qwen3next && qwen3next::supports_arch(arch)) {
        return Ok(());
    }
    let mut supported: Vec<&str> = TRANSFORMER_ARCHS.to_vec();
    if qwen3next {
        supported.extend(qwen3next::ARCHS);
    }
    let elsewhere = if !qwen3next && qwen3next::supports_arch(arch) {
        "; run it with `run`, `chat` or `serve` instead"
    } else {
        ""
    };
    anyhow::bail!(
        "the model's architecture `{arch}` is not supported{} (supported: {}){elsewhere}",
        if qwen3next { "" } else { " by this command" },
        supported.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_check_arch_accepts_supported_architectures() {
        for arch in [
            "llama",
            "qwen3next",
            "qwen35",
            "qwen35moe",
            "qwen4exp",
            "gemma4",
            "glm4",
            "glm4moe",
            "deepseek2",
        ] {
            check_arch(arch, true).unwrap();
        }
        check_arch("llama", false).unwrap();
    }

    #[test]
    fn test_check_arch_names_the_problem() {
        let err = check_arch("nemotron_h", true).unwrap_err().to_string();
        assert!(err.contains("`nemotron_h`"), "{err}");
        assert!(err.contains("llama, qwen3next, qwen35"), "{err}");

        let err = check_arch("qwen35", false).unwrap_err().to_string();
        assert!(err.contains("by this command"), "{err}");
        assert!(err.contains("`run`, `chat` or `serve`"), "{err}");

        let err = check_arch("unknown", false).unwrap_err().to_string();
        assert!(!err.contains("qwen35") && !err.contains("instead"), "{err}");
    }
}
