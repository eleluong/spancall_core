use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ahash::AHasher;

use crate::schema::{ParameterSchema, ToolDefinition};

#[derive(Debug, Clone)]
pub struct CachedToolEntry {
    pub tool: ToolDefinition,
    pub parsed_params: Vec<ParameterSchema>,
    pub is_complex: bool,
}

#[derive(Debug, Clone)]
pub struct CachedToolCatalog {
    pub digest: u64,
    pub entries: Vec<CachedToolEntry>,
}

impl CachedToolCatalog {
    pub fn from_tools(digest: u64, tools: Vec<ToolDefinition>) -> Self {
        let entries = tools
            .into_iter()
            .map(|t| {
                let is_complex = t.is_complex_schema();
                let parsed_params = t.parsed_params();
                CachedToolEntry {
                    tool: t,
                    parsed_params,
                    is_complex,
                }
            })
            .collect();
        Self { digest, entries }
    }

    pub fn tools(&self) -> Vec<ToolDefinition> {
        self.entries.iter().map(|e| e.tool.clone()).collect()
    }
}

/// Hash a slice of `ToolDefinition`s canonically using `ahash` (fast non-cryptographic 64-bit hash).
pub fn hash_tool_catalog(tools: &[ToolDefinition]) -> u64 {
    let mut h = AHasher::default();
    tools.len().hash(&mut h);
    for t in tools {
        t.name.hash(&mut h);
        t.description.hash(&mut h);
        t.risk_tier.hash(&mut h);
        t.parameters.len().hash(&mut h);
        for p in &t.parameters {
            p.name.hash(&mut h);
            p.param_type.hash(&mut h);
            p.required.hash(&mut h);
            p.description.hash(&mut h);
            if let Some(ref en) = p.enum_vals {
                en.len().hash(&mut h);
                for v in en {
                    v.to_string().hash(&mut h);
                }
            }
        }
        if let Some(ref obj) = t.object_paths {
            let mut keys: Vec<&String> = obj.keys().collect();
            keys.sort();
            for k in keys {
                k.hash(&mut h);
                obj[k].hash(&mut h);
            }
        }
    }
    h.finish()
}

/// Hash raw JSON bytes (e.g. OpenAI `tools` array) for fast pre-coercion lookup.
pub fn hash_raw_tools_json(raw_tools_json: &str) -> u64 {
    let mut h = AHasher::default();
    raw_tools_json.len().hash(&mut h);
    raw_tools_json.hash(&mut h);
    h.finish()
}

struct CacheInner {
    map: HashMap<u64, Arc<CachedToolCatalog>>,
    order: VecDeque<u64>,
}

/// Thread-safe bounded LRU cache for parsed tool catalogs & schema flags.
pub struct SchemaCache {
    capacity: usize,
    inner: Mutex<CacheInner>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl SchemaCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            inner: Mutex::new(CacheInner {
                map: HashMap::new(),
                order: VecDeque::new(),
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    pub fn get_by_key(&self, key: u64) -> Option<Arc<CachedToolCatalog>> {
        let mut guard = self.inner.lock().ok()?;
        if let Some(entry) = guard.map.get(&key).cloned() {
            guard.order.retain(|&k| k != key);
            guard.order.push_back(key);
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Some(entry);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    pub fn insert(&self, key: u64, catalog: Arc<CachedToolCatalog>) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        if guard.map.contains_key(&key) {
            guard.order.retain(|&k| k != key);
            guard.order.push_back(key);
            guard.map.insert(key, catalog);
            return;
        }
        while guard.map.len() >= self.capacity {
            if let Some(oldest) = guard.order.pop_front() {
                guard.map.remove(&oldest);
            } else {
                break;
            }
        }
        guard.map.insert(key, catalog);
        guard.order.push_back(key);
    }

    pub fn get_or_insert_tools(&self, tools: &[ToolDefinition]) -> Arc<CachedToolCatalog> {
        let key = hash_tool_catalog(tools);
        if let Some(hit) = self.get_by_key(key) {
            // Guard against 64-bit hash collision by checking tool names & counts.
            if hit.entries.len() == tools.len()
                && hit
                    .entries
                    .iter()
                    .zip(tools.iter())
                    .all(|(e, t)| e.tool.name == t.name && e.tool.parameters.len() == t.parameters.len())
            {
                return hit;
            }
        }
        let cat = Arc::new(CachedToolCatalog::from_tools(key, tools.to_vec()));
        self.insert(key, cat.clone());
        cat
    }

    pub fn stats(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    pub fn len(&self) -> usize {
        self.inner.lock().map(|g| g.map.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::ParameterSchemaWire;

    fn sample_tool(name: &str, complex: bool) -> ToolDefinition {
        ToolDefinition {
            name: name.to_string(),
            description: "desc".to_string(),
            parameters: vec![ParameterSchemaWire {
                name: "x".to_string(),
                description: "param".to_string(),
                param_type: if complex { "array".into() } else { "string".into() },
                required: true,
                enum_vals: None,
                default: None,
                items_type: None,
                entity_class: None,
            }],
            risk_tier: "read_only".to_string(),
            object_paths: None,
        }
    }

    #[test]
    fn test_schema_cache_hit_miss_and_lru_eviction() {
        let cache = SchemaCache::new(2);
        let t1 = vec![sample_tool("get_order", false)];
        let t2 = vec![sample_tool("batch_update", true)];
        let t3 = vec![sample_tool("cancel_order", false)];

        let c1 = cache.get_or_insert_tools(&t1);
        assert!(!c1.entries[0].is_complex);
        assert_eq!(cache.stats(), (0, 1));

        // Repeat -> hit
        let c1_hit = cache.get_or_insert_tools(&t1);
        assert_eq!(c1_hit.digest, c1.digest);
        assert_eq!(cache.stats(), (1, 1));

        // Insert t2, then touch t1 again so t2 becomes LRU, then insert t3 -> t2 evicted.
        let _ = cache.get_or_insert_tools(&t2);
        let _ = cache.get_or_insert_tools(&t1);
        let c3 = cache.get_or_insert_tools(&t3);
        assert_eq!(cache.len(), 2);
        assert!(cache.get_by_key(c1.digest).is_some());
        assert!(cache.get_by_key(c3.digest).is_some());
        assert!(cache.get_by_key(hash_tool_catalog(&t2)).is_none());
    }
}
