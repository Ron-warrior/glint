//! glint — a from-scratch Rust inference engine for Meta's Muse Glimmer 1.5
//! 30B, built to run the exact quantization-aware-trained INT4 weights on a
//! 12 GB Android phone (Xiaomi Poco F6 / Redmi Turbo 3, Snapdragon 8s Gen 3).

pub mod chat;
pub mod config;
pub mod cpu;
pub mod diag;
pub mod gpu;
pub mod draft;
pub mod engine;
pub mod format;
pub mod mmap;
pub mod model;
pub mod npu;
pub mod num;
pub mod pool;
pub mod q4;
pub mod safetensors;
pub mod sampler;
pub mod store;
pub mod tokenizer;
