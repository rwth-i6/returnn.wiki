This is just an overview and collection of references.

Potential optimizations (speed and/or memory):

* [Distributed / Multi GPU training](https://returnn.readthedocs.io/en/latest/advanced/multi_gpu.html). RETURNN config: check `torch_distributed`
* Automatic mixed precision (AMP), e.g. to use float16 (fp16). RETURNN config: `torch_amp = "float16"`
* PyTorch scripting and tracing (https://github.com/rwth-i6/returnn/issues/1436)
* `torch.compile`
* TorchDynamo
* `torch.optim._multi_tensor.AdamW`
* `apex.optimizers.FusedAdam` (might be integrated into PyTorch? https://github.com/pytorch/pytorch/issues/71274)
* Asynchronous data loading and augmentation. RETURNN config: `torch_dataloader_opts = {"num_workers": 1}`, maybe use together with `MultiProcDataset` if more workers are needed, see [here](https://github.com/rwth-i6/returnn/issues/1383)

To find potential bottlenecks in the code:

* [Profiling](https://returnn.readthedocs.io/en/latest/advanced/profiling.html)
* [`torch.cuda.set_sync_debug_mode`](https://pytorch.org/docs/stable/generated/torch.cuda.set_sync_debug_mode.html)

References:

* [PyTorch Tutorials > PyTorch Recipes > Performance Tuning Guide](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
* [Hugging Face: Efficient Training on a Single GPU](https://huggingface.co/docs/transformers/v4.25.1/en/perf_train_gpu_one) (all the mentioned things should be applicable to vanilla PyTorch as well)
* [[Benchmark] HF Trainer on RTX-3090](https://github.com/huggingface/transformers/issues/14608), many interesting benchmarks: fp16, bf16, tf32, grad accum, grad checkpointing, batch size, adamw apex fused

