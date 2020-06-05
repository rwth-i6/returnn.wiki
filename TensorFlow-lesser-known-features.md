I sometimes stumble upon features in TensorFlow which look potentially powerful or interesting, which I did not know about before.
This wiki page is supposed to be a collection of such features.
(Once some of them becomes more central to RETURNN, we might want to have a separate wiki page for it.
E.g. [[Distributed TensorFlow]].
To find them, it is interesting to just browse through [`tf.raw_ops`](https://www.tensorflow.org/api_docs/python/tf/raw_ops).


# Operations / functions

* [`tf.math.divide_no_nan`/`tf.div_no_nan`](https://www.tensorflow.org/api_docs/python/tf/math/divide_no_nan).
  Computes x/y and return 0 if y==0 (no nan).
* [`tf.math.reduce_euclidean_norm`](https://www.tensorflow.org/api_docs/python/tf/math/reduce_euclidean_norm)
* [`tf.switch_case`](https://www.tensorflow.org/api_docs/python/tf/switch_case)
  and [`tf.case`](https://www.tensorflow.org/api_docs/python/tf/case)
* [`tf.strings.to_hash_bucket`](https://www.tensorflow.org/api_docs/python/tf/strings/to_hash_bucket)
* [`tf.strings.ngrams`](https://www.tensorflow.org/api_docs/python/tf/strings/ngrams)
* [`tf.compat.v1.get_session_handle`](https://www.tensorflow.org/api_docs/python/tf/compat/v1/get_session_handle).
  keep tensor alive in the session, and access it in future calls via [`get_session_tensor`](https://www.tensorflow.org/api_docs/python/tf/compat/v1/get_session_tensor), or use it for `feed_dict`


# Resources

* [`DenseHashTable`](https://www.tensorflow.org/api_docs/python/tf/lookup/experimental/DenseHashTable) and other (hash) tables, `LookupTable`, ...
* `TensorList`. list of tensors.
* `Stack`. stack of tensors.
* `TensorArray` (probably more well known). array of tensors.
* `BoostedTrees`
* [`ConditionalAccumulator`](https://www.tensorflow.org/api_docs/python/tf/compat/v1/ConditionalAccumulator).
  accumulate / aggregate gradients
* `TemporaryVariable`. variable which only lives within a single step.
* `Barrier` / `Mutex`
