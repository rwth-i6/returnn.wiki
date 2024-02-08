# Refs

* [[Analysing neural networks]]
* [RETURNN Debugging doc](https://returnn.readthedocs.io/en/latest/advanced/debugging.html)
* [Stas Bekman - ML debugging](https://github.com/stas00/ml-engineering/tree/master/debug)
  - [Understanding Training Loss Patterns](https://github.com/stas00/ml-engineering/blob/master/instabilities/training-loss-patterns.md)
* [Stas Bekman - The Art of Debugging](https://github.com/stas00/the-art-of-debugging/)
* [Albert Zeyer - debugging wiki](https://github.com/albertz/wiki/blob/master/debugging.md)
* [Albert Zeyer - profiling wiki](https://github.com/albertz/wiki/blob/master/profiling.md)

# Examples

## Using dummy dataset

For a Sisyphus ReturnnTrainingJob, go into the `work` dir, run:
```
python3 .../returnn/rnn.py ../output/returnn.config \
  ++dry_run 1 ++use_dummy_datasets 1 ++batching default ++num_epochs 1000 \
  ++use_train_proc_manager 0 ++watch_memory 1 ++torch_distributed None ++use_horovod 0
```
