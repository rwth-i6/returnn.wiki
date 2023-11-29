This is supposed to provide an overview over different techniques. Some of them already supported, or partially supported, or not yet implemented (but all could be done).

- [[Distributed PyTorch]]
- [RETURNN multi-GPU training (using Horovod)](https://returnn.readthedocs.io/en/latest/advanced/multi_gpu.html)
- [[Distributed TensorFlow]]
- GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding: [paper](https://arxiv.org/abs/2006.16668)
- GSPMD: General and Scalable Parallelization for Neural Networks: [blog](http://ai.googleblog.com/2021/12/general-and-scalable-parallelization.html), [paper](https://arxiv.org/abs/2105.04663).
  - GSPMD is generalized from the backend of GShard; extension to XLA
  - used by [GLaM](https://ai.googleblog.com/2021/12/more-efficient-in-context-learning-with.html), [LaMDA](https://arxiv.org/pdf/2201.08239.pdf), some others.
- [Mesh TensorFlow](https://github.com/tensorflow/mesh)
- [TensorFlow DTensor](https://www.tensorflow.org/guide/dtensor_overview)
- Pathways: Asynchronous Distributed Dataflow for ML: [blog](https://blog.google/technology/ai/introducing-pathways-next-generation-ai-architecture/), [paper](https://arxiv.org/abs/2203.12533). used by [PaLM](https://ai.googleblog.com/2022/04/pathways-language-model-palm-scaling-to.html). **closed source**
