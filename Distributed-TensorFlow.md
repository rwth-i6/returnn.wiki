Related is [multi GPU training in RETURNN via Horovod](https://returnn.readthedocs.io/en/latest/advanced/multi_gpu.html), but this is an orthogonal implementation to what TF itself provides.
This wiki page here is fully about the TF builtin features. This is less about RETURNN, but mostly an extension for the official TF documentation, or an overview.

## Resources

* [RETURNN: New dataset pipeline: draft](https://github.com/rwth-i6/returnn/issues/292) (mostly about the dataset logic, but is related to distributed training, and also partly covers that)
* [TensorFlow examples: deploy: distributed TensorFlow](https://github.com/tensorflow/examples/blob/master/community/en/docs/deploy/distributed.md)
* [Google Cloud doc: `TF_CONFIG` for distributed training](https://cloud.google.com/ai-platform/training/docs/distributed-training-details)
* [Tensor2Tensor: distributed training](https://github.com/tensorflow/tensor2tensor/blob/master/docs/distributed_training.md)
* [TensorFlow ecosystem: distributed TensorFlow](https://github.com/tensorflow/ecosystem#distributed-tensorflow)
* [`tf.distribute.Server`](https://www.tensorflow.org/api_docs/python/tf/distribute/Server)
* [`MultiWorkerMirroredStrategy`](https://www.tensorflow.org/api_docs/python/tf/distribute/experimental/MultiWorkerMirroredStrategy#__init__)
* [Multi-worker training with Keras](https://www.tensorflow.org/tutorials/distribute/multi_worker_with_keras)
* `MultiDeviceIterator` (see code for insights)
* `remote_call`
* [DeepMind: TF-Replicator: Distributed Machine Learning for Researchers](https://deepmind.com/blog/article/tf-replicator-distributed-machine-learning) ([paper](https://arxiv.org/pdf/1902.00465.pdf))

## `TF_CONFIG`

Environment variable, used by TensorFlow (always? or in what cases?) to setup distributed sessions (?).

Example ([via](https://www.tensorflow.org/tutorials/distribute/multi_worker_with_keras)):
```
os.environ['TF_CONFIG'] = json.dumps({
    'cluster': {
        'worker': ["localhost:12345", "localhost:23456"]
    },
    'task': {'type': 'worker', 'index': 0}
})
```

This is a dict, having these entries:

### `cluster`

This is a [`tf.train.ClusterSpec`](https://www.tensorflow.org/api_docs/python/tf/train/ClusterSpec).

Dict containing:

* `worker`: list of strings (host:port)
But what port?

I think this `cluster` definition would be shared for all nodes?

### `task`

Dict containing:

* `type`: `'worker'`, `'ps'` (parameter server), `'evaluator'`, `'chief'` or `'master'`.
Usually it will be a worker.
A chief is a worker which does a bit more, like saving the checkpoint (like rank 0 in MPI).
* `index`: int.
This task index corresponds to the *rank* in [MPI terminology](https://github.com/horovod/horovod/blob/master/docs/concepts.rst).
Although it is counted per-type. I.e. there is both a chief with index 0 and a worker with index 0.

## Server

[via](https://github.com/tensorflow/examples/blob/master/community/en/docs/deploy/distributed.md):
```
server = tf.train.Server.create_local_server()
sess = tf.Session(server.target)
```

## `shared_name`

(on many operations/tensors, e.g. `initializable_iterator`)

[Example SO question](https://stackoverflow.com/questions/55612210/how-to-use-shared-name-on-initializable-iterator)

## `remote_call`

Not sure...
(Used by `MultiDeviceIterator`.)
