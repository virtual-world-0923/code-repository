# Embedding Fixtures

`embeddings.json` contains small, fixed 32-dimensional vectors used by the offline demo.

- Exact normalized text matches use the stored vector.
- Inputs not listed in the fixture use a deterministic SHA-256-derived fallback vector.
- The fallback exists only to exercise cosine-similarity code; it is **not** a semantic embedding model.

To add a fixture, add a text key and a numeric vector of exactly 32 dimensions to `embeddings.json`.
