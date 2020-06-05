I sometimes stumble upon features in TensorFlow which look potentially powerful or interesting, which I did not know about before.
This wiki page is supposed to be a collection of such features.
(Once some of them becomes more central to RETURNN, we might want to have a separate wiki page for it.
E.g. [[Distributed TensorFlow]].
To find them, it is interesting to just browse through [`tf.raw_ops`](https://www.tensorflow.org/api_docs/python/tf/raw_ops).

Also note that it is actually quite simple to write native simple ops to return custom information (e.g. [like the OS pid](https://github.com/albertz/playground/blob/9c41948521791748a7c52c8a6d08d04842fb3d79/tf-distributed.py#L133)).


# Operations / functions

* [`tf.math.divide_no_nan`/`tf.div_no_nan`](https://www.tensorflow.org/api_docs/python/tf/math/divide_no_nan).
  Computes x/y and return 0 if y==0 (no nan).
* [`tf.math.xdivy`](https://www.tensorflow.org/api_docs/python/tf/math/xdivy).
  Computes x/y and return 0 if x==0.
* [`tf.math.reciprocal_no_nan`](https://www.tensorflow.org/api_docs/python/tf/math/reciprocal_no_nan).
  Computes 1/x and return 0 if x==0 (no nan).
* [`tf.math.reduce_euclidean_norm`](https://www.tensorflow.org/api_docs/python/tf/math/reduce_euclidean_norm).
  Also `reduce_variance`, `reduce_std`, `cumulative_logsumexp`.
* [`tf.switch_case`](https://www.tensorflow.org/api_docs/python/tf/switch_case)
  and [`tf.case`](https://www.tensorflow.org/api_docs/python/tf/case)
* [`tf.strings.to_hash_bucket`](https://www.tensorflow.org/api_docs/python/tf/strings/to_hash_bucket)
* [`tf.strings.ngrams`](https://www.tensorflow.org/api_docs/python/tf/strings/ngrams)
* [`tf.compat.v1.get_session_handle`](https://www.tensorflow.org/api_docs/python/tf/compat/v1/get_session_handle).
  Keep tensor alive in the session, and access it in future calls via [`get_session_tensor`](https://www.tensorflow.org/api_docs/python/tf/compat/v1/get_session_tensor), or use it for `feed_dict`.
* [`tf.searchsorted`](https://www.tensorflow.org/api_docs/python/tf/searchsorted), also `lower_bound` or [`LowerBound`](https://www.tensorflow.org/api_docs/python/tf/raw_ops/LowerBound)
* [`tf.timestamp`](https://www.tensorflow.org/api_docs/python/tf/timestamp). Provides the time since epoch in seconds.
* [`tf.raw_ops.NonDeterministicInts` / `non_deterministic_ints`](https://www.tensorflow.org/api_docs/python/tf/raw_ops/NonDeterministicInts).
  Uses OS-provided source of non-determinism (e.g. an RNG) to return random int.


# Resources

* [`DenseHashTable`](https://www.tensorflow.org/api_docs/python/tf/lookup/experimental/DenseHashTable) and other (hash) tables, `LookupTable`, [`MutableHashTable`](https://www.tensorflow.org/api_docs/python/tf/raw_ops/MutableHashTable), ...
* `MapStagingArea`
* `TensorList`. List of tensors.
* `Stack`. Stack of tensors.
* `TensorArray` (probably more well known). Array of tensors.
* `BoostedTrees`
* [`ConditionalAccumulator`](https://www.tensorflow.org/api_docs/python/tf/compat/v1/ConditionalAccumulator).
  Accumulate / aggregate gradients.
* [`TemporaryVariable`](https://www.tensorflow.org/api_docs/python/tf/raw_ops/TemporaryVariable).
  Variable which only lives within a single step.
* `Barrier` / `Mutex`
* [`Optional`](https://www.tensorflow.org/api_docs/python/tf/data/experimental/Optional).
  Wraps a value (tensor) that may/may not be present at runtime.
  Wrapped in a [`tf.variant` tensor](https://www.tensorflow.org/api_docs/python/tf/dtypes/DType).
* [`RaggedTensor`](https://www.tensorflow.org/api_docs/python/tf/RaggedTensor).
  Tensor with one or more ragged dimensions, which are dimensions whose slices may have different lengths.
