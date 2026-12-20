use std::sync::{Arc, Mutex};

use rustc_hash::FxHashMap;

// Small chunks are cheap to minify. This also bounds the number of entries without
// a separate eviction policy. The limit applies to one generation of one watch task.
pub(super) const MIN_CHUNK_SIZE: usize = 4 * 1024;
const MAX_BYTES: usize = 64 * 1024 * 1024;

struct MinifiedChunk {
  input: String,
  output: Box<str>,
  keep_imports: bool,
}

#[derive(Default)]
pub struct MinifiedChunks {
  by_filename: FxHashMap<String, Arc<MinifiedChunk>>,
  bytes: usize,
}

/// Rayon jobs read the previous build without a lock. Only publishing an entry
/// needs the lock. Removed chunks disappear when the new set replaces the old one.
/// See internal-docs/watch-mode/implementation.md.
pub(super) struct WatchMinifyCache {
  previous: MinifiedChunks,
  next: Mutex<MinifiedChunks>,
}

impl WatchMinifyCache {
  pub fn new(previous: &mut MinifiedChunks) -> Self {
    Self { previous: std::mem::take(previous), next: Mutex::default() }
  }

  pub fn reuse(&self, filename: &str, input: &str, keep_imports: bool) -> Option<String> {
    let chunk = self.previous.by_filename.get(filename)?;
    // Compare the actual code after renderChunk, including hash placeholders.
    if chunk.keep_imports != keep_imports || chunk.input != input {
      return None;
    }
    self.record(filename, Arc::clone(chunk));
    Some(chunk.output.to_string())
  }

  pub fn store(&self, filename: &str, input: String, output: &str, keep_imports: bool) {
    if input.capacity() + output.len() + filename.len() <= MAX_BYTES {
      self.record(filename, Arc::new(MinifiedChunk { input, output: output.into(), keep_imports }));
    }
  }

  fn record(&self, filename: &str, chunk: Arc<MinifiedChunk>) {
    let size = filename.len() + chunk.input.capacity() + chunk.output.len();
    let mut next = self.next.lock().expect("minify cache lock poisoned");
    if next.bytes + size <= MAX_BYTES {
      next.bytes += size;
      next.by_filename.insert(filename.to_owned(), chunk);
    }
  }

  pub fn finish(self) -> MinifiedChunks {
    self.next.into_inner().expect("minify cache lock poisoned")
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::stages::generate_stage::minify_chunks::ChunkMinifier;
  use crate::type_alias::IndexInstantiatedChunks;
  use rolldown_common::{MinifyOptions, NormalizedBundlerOptions, RawMinifyOptions};
  use rolldown_error::Diagnostics;
  use rolldown_sourcemap::SourceMap;

  fn options() -> NormalizedBundlerOptions {
    let defaults = NormalizedBundlerOptions::default();
    NormalizedBundlerOptions {
      minify: RawMinifyOptions::Bool(true).normalize(&defaults),
      ..defaults
    }
  }

  fn minifier(options: &NormalizedBundlerOptions, previous: &mut MinifiedChunks) -> ChunkMinifier {
    ChunkMinifier::new(
      options,
      &IndexInstantiatedChunks::default(),
      &mut Diagnostics::default(),
      Some(previous),
    )
    .unwrap()
    .unwrap()
  }

  #[test]
  fn only_identical_post_hook_code_survives_the_next_build() {
    check_reuse(&options());
  }

  #[test]
  fn dce_only_reuses_identical_post_hook_code() {
    let mut options = options();
    options.minify = RawMinifyOptions::DeadCodeEliminationOnly.normalize(&options);
    check_reuse(&options);
  }

  fn check_reuse(options: &NormalizedBundlerOptions) {
    let mut chunks = MinifiedChunks::default();
    let code = format!("console.log('{}');", "a".repeat(MIN_CHUNK_SIZE));
    let first = minifier(options, &mut chunks);
    let run = |m: &ChunkMinifier, name: &str, code: &str, keep| {
      m.minify(code.to_owned(), None, name, keep).unwrap().0
    };
    let result = run(&first, "same.js", &code, false);
    for name in ["changed.js", "keep.js", "removed.js"] {
      run(&first, name, &code, false);
    }
    first.finish(Some(&mut chunks));
    let saved = chunks.by_filename.clone();

    let second = minifier(options, &mut chunks);
    assert_eq!(run(&second, "same.js", &code, false), result);
    assert_ne!(run(&second, "changed.js", &code.replace('a', "b"), false), result);
    run(&second, "keep.js", &code, true);
    run(&second, "new.js", &code, false);
    second.finish(Some(&mut chunks));

    // A hit carries the same allocation forward. Equal output alone would also pass
    // if every build minified the chunk again.
    let current = &chunks.by_filename;
    assert!(Arc::ptr_eq(&saved["same.js"], &current["same.js"]));
    assert!(!Arc::ptr_eq(&saved["changed.js"], &current["changed.js"]));
    assert!(!Arc::ptr_eq(&saved["keep.js"], &current["keep.js"]));
    assert!(!Arc::ptr_eq(&saved["same.js"], &current["new.js"]));
    assert!(!current.contains_key("removed.js"));

    // Removed inputs can be freed after one rebuild. Reused inputs live only
    // as long as the watch task that owns the current set.
    let removed = Arc::downgrade(&saved["removed.js"]);
    let reused = Arc::downgrade(&saved["same.js"]);
    drop(saved);
    assert!(removed.upgrade().is_none());
    assert!(reused.upgrade().is_some());
    drop(chunks);
    assert!(reused.upgrade().is_none());
  }

  #[test]
  fn errors_small_chunks_and_source_maps_are_not_cached() {
    let mut chunks = MinifiedChunks::default();
    let options = options();
    let code = format!("console.log('{}');", "a".repeat(MIN_CHUNK_SIZE));
    let first = minifier(&options, &mut chunks);
    first.minify(code.clone(), None, "entry.js", false).unwrap();
    first.finish(Some(&mut chunks));
    let second = minifier(&options, &mut chunks);
    let (_, map) = second.minify(code, Some(SourceMap::default()), "entry.js", false).unwrap();
    assert!(map.is_some());
    second.minify("x()".into(), None, "small.js", false).unwrap();
    let invalid = format!("const = 1; // {}", "x".repeat(MIN_CHUNK_SIZE));
    second.minify(invalid, None, "bad.js", false).expect_err("invalid code must fail");
    second.finish(Some(&mut chunks));
    assert!(chunks.by_filename.is_empty());
  }

  #[test]
  fn property_mangling_returns_its_own_cache_every_time() {
    let mut options = options();
    let MinifyOptions::Enabled(enabled) = &mut options.minify else { unreachable!() };
    enabled.options.mangle_properties =
      Some(oxc::minifier::ManglePropertiesOptions::from_pattern("^_").unwrap());
    let mut chunks = MinifiedChunks::default();
    let code = format!("console.log(globalThis._test, '{}');", "a".repeat(MIN_CHUNK_SIZE));
    for _ in 0..2 {
      let m = minifier(&options, &mut chunks);
      m.minify(code.clone(), None, "entry.js", false).unwrap();
      assert!(m.finish(Some(&mut chunks)).unwrap().contains_key("_test"));
      assert!(chunks.by_filename.is_empty());
    }
  }

  #[test]
  fn retained_strings_stay_within_budget() {
    let cache = WatchMinifyCache::new(&mut MinifiedChunks::default());
    let chunk = Arc::new(MinifiedChunk {
      input: "x".repeat(1024 * 1024),
      output: "x".into(),
      keep_imports: false,
    });
    for index in 0..100 {
      cache.record(&format!("{index}.js"), Arc::clone(&chunk));
    }
    let saved = cache.finish();
    assert!(saved.bytes <= MAX_BYTES);
    assert!(saved.bytes > MAX_BYTES - 2 * 1024 * 1024);
    assert!(saved.by_filename.len() < 100);
  }
}
