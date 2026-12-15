# Mutant log

One row per mutant you found and fixed (see README, "Mutant hunt"). Each explanation is graded:
say what the code did, why that is wrong for this model, and how you caught it (ideally a test
you wrote in `student/my_tests/`).

| # | File : function | What the mutant did | Why it is wrong (the concept) | How you caught it (test name) |
|---|---|---|---|---|
| 1 | kv_cache.py : KVCache.append | Drops the last newly appended token | Attention must see the new token | test_append_returns_all_cached_tokens |
| 2 | kv_cache.py : cached_attention | Applies a top-left lower triangular mask | Should be a lower-right causal mask | test_single_token_step_matches_full_forward |
| 3 | kv_cache.py : cached_attention | Views memory as [B, T, C] | Skipping the transpose mixes head outputs into the wrong positions | test_single_token_step_matches_full_forward |
| 4 | kv_cache.py : forward_with_cache | Indexes by slot index | Indexing by slot index assigns the wrong position embedding after an eviction. | Should use cache.pos instead for absolute position | |
| 5 | kv_cache.py : forward_with_cache | Returns state | State returned is an unormalized hidden state that should be normalized | Normalize using tr.ln_f(x) | |
| 6 | kv_cache.py : _next_token | Multiplies the logits by the temperature | Multiplying here inverts the entropy control | Should be logits / temperature | Caught observationally |
| 7 | kv_cache.py : _next_token | topk returns the descending values which are then masked | v[:, [0]] masks everything except the largest logit | Change the threshold to the k-th largest | |
| 8 | policy.py : topk_keep | Newest is set to slot count as a mask | newest using pos.shape[-1] - 1 protects far too many slots | Reduce over the slot dimension to produce a one per row maximum for each [B, H]| |
| 9 | | | | |