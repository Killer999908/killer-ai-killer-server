//! MemoryBackend trait for all storage backends.

use killer_core::{KillerError, RetrievalResult};
use serde_json::Value;

pub trait MemoryBackend: Send + Sync {
    fn backend_id(&self) -> &str;
    fn store(
        &self,
        content: &str,
        source: &str,
        metadata: Option<&Value>,
    ) -> Result<String, KillerError>;
    fn retrieve(
        &self,
        query: &str,
        top_k: usize,
    ) -> Result<Vec<RetrievalResult>, KillerError>;
    fn delete(&self, doc_id: &str) -> Result<bool, KillerError>;
    fn clear(&self) -> Result<(), KillerError>;
    fn count(&self) -> Result<usize, KillerError>;
}
