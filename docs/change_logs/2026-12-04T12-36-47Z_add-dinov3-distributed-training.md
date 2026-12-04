# Add DINOv3 distributed training

`distributed: true` enables `torchrun` for DINOv3. CUDA workers select the GPU specified by `LOCAL_RANK` and use NCCL. CPU workers use Gloo. Each worker holds the frozen encoder and receives a disjoint slice of each shuffled global microbatch. The full-batch rule gives all workers equal update counts. The trainable head synchronizes accumulated gradients at the final microbatch of each update.

Rank zero combines chart transforms, runs final validation, writes the standard head and run record, and logs to MLflow. The English experiment guide describes the launch and the effective batch size.

The three distributed tests passed with localhost access. Two real CPU workers matched single-device losses and head weights, published one checkpoint and one MLflow run, and produced a head that the regular prediction entry point loaded. A mock verified CUDA selection by local rank. The regular offline experiment check reported 55 passed and one skip for the sandboxed loopback listener. Focused Ruff lint and whitespace checks passed. The two-GPU NCCL smoke awaits a CUDA allocation.
