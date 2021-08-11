This is a list of layers with special behavior on dynamic spatial axes, i.e. axes with dynamic sequence lengths because considering the padding or sequence lengths is important for correct behavior.

- `SoftmaxOverSpatialLayer`, will make sure that the padded frames are masked away.
- `ReduceLayer`. `sum`, `max` etc will ignore the padded frames.
