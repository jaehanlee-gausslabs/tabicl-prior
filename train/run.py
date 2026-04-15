from __future__ import annotations

import os
import timeit
import warnings
import functools
from contextlib import nullcontext

import math
import numpy as np

import torch
from torch import nn
from torch import optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.multiprocessing import set_start_method
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group, all_gather_object

from tqdm import tqdm
import wandb

from tabicl import TabICL
from tabicl.prior.dataset import PriorDataset
from tabicl.prior.genload import LoadPriorDataset
from tabicl.train.optim import get_scheduler
from tabicl.train.train_config import build_parser

warnings.filterwarnings(
    "ignore", message=".*The PyTorch API of nested tensors is in prototype stage.*", category=UserWarning
)


class Timer:
    """Context manager for timing code execution."""

    def __enter__(self):
        self.start_time = timeit.default_timer()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed = timeit.default_timer() - self.start_time
        return False  # Don't suppress exceptions


def ddp_cleanup(func):
    """Decorator to clean up DDP process group after method execution.

    Ensures that destroy_process_group() is called if DDP is enabled,
    even if an exception occurs during method execution.
    """

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        try:
            return func(self, *args, **kwargs)
        finally:
            if self.ddp:
                destroy_process_group()

    return wrapper

class NonFiniteLossError(RuntimeError):
    """Raised when pred/loss becomes non-finite (NaN/Inf) during training."""

class Trainer:
    """This class handles the complete training lifecycle for TabICL, including:

    - Environment setup and distributed training configuration
    - Model building and initialization
    - Optimizer, scheduler, and dataloader configuration
    - Checkpoint management and recovery
    - Training loop execution with gradient accumulation
    - Metrics tracking and logging using wandb

    Parameters
    ----------
    config : argparse.Namespace
        Training configuration parameters containing all settings for model,
        optimizer, distributed training, and data generation.
    """

    def __init__(self, config):
        self.config = config
        self.configure_ddp()
        self.configure_wandb()
        self.build_model()
        self.configure_prior()
        self.configure_optimizer()
        self.configure_amp()

        # v010: difficulty percentile weighting state를 먼저 초기화한다.
        # checkpoint가 없으면 이 기본값으로 시작하고,
        # checkpoint가 있으면 load_checkpoint()에서 history를 덮어쓴다.
        self.configure_difficulty_weighting()

        self.load_checkpoint()

    def configure_ddp(self):
        """Set up distributed training and system configuration.

        This method:
        1. Configures distributed data parallel (DDP) if enabled
        2. Sets up device and process information
        3. Adjusts batch size for multi-GPU training
        4. Sets random seeds for reproducibility
        """
        # Setup distributed training
        self.ddp = int(os.environ.get("RANK", -1)) != -1

        if self.ddp:
            init_process_group(backend="nccl")
            self.ddp_rank = int(os.environ["RANK"])
            self.ddp_local_rank = int(os.environ["LOCAL_RANK"])
            self.ddp_world_size = int(os.environ["WORLD_SIZE"])
            self.master_process = self.ddp_rank == 0
            self.config.device = f"cuda:{self.ddp_local_rank}"
            torch.cuda.set_device(self.config.device)

            # Adjust batch size for distributed training
            original_batch_size = self.config.batch_size
            self.config.batch_size = math.ceil(original_batch_size / self.ddp_world_size)

            if self.master_process:
                print(f"DDP training with {self.ddp_world_size} processes")
                if original_batch_size % self.ddp_world_size == 0:
                    print(f"Per-GPU batch size: {self.config.batch_size}")
                else:
                    print(
                        f"Original batch size ({original_batch_size}) cannot be divided by world size ({self.ddp_world_size}).\n"
                        f"Use ceiling division for equal per-GPU batch size: {self.config.batch_size}.\n"
                        f"Effective batch size is {self.config.batch_size * self.ddp_world_size}.\n"
                    )
        else:
            self.master_process = True
            self.ddp_rank = 0
            self.ddp_world_size = 1
            self.ddp_local_rank = 0
            print("No DDP training")

        self.curr_step = 0  # Initialize current step for training

        # Set random seeds
        seed_offset = self.ddp_rank if self.ddp else 0
        np.random.seed(self.config.np_seed + seed_offset)
        torch.manual_seed(self.config.torch_seed + seed_offset)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def configure_wandb(self):
        """Set up Weights & Biases logging."""

        if self.config.wandb_log and self.master_process:
            id_path = os.path.join(self.config.checkpoint_dir, "wand_id.txt")
            if self.config.wandb_id is None:
                if os.path.exists(id_path):
                    with open(id_path, "r") as f:
                        self.config.wandb_id = f.read().strip()

            self.wandb_run = wandb.init(
                dir=self.config.wandb_dir,
                project=self.config.wandb_project,
                name=self.config.wandb_name,
                id=self.config.wandb_id,
                config=self.config,
                resume="allow",
                mode=self.config.wandb_mode,
            )

            with open(id_path, "w") as f:
                f.write(self.wandb_run.id)
        else:
            self.wandb_run = None

    def build_model(self):
        """Build and initialize the TabICL model."""

        self.model_config = {
            "max_classes": self.config.max_classes,
            "embed_dim": self.config.embed_dim,
            "col_num_blocks": self.config.col_num_blocks,
            "col_nhead": self.config.col_nhead,
            "col_num_inds": self.config.col_num_inds,
            "row_num_blocks": self.config.row_num_blocks,
            "row_nhead": self.config.row_nhead,
            "row_num_cls": self.config.row_num_cls,
            "row_rope_base": self.config.row_rope_base,
            "icl_num_blocks": self.config.icl_num_blocks,
            "icl_nhead": self.config.icl_nhead,
            "ff_factor": self.config.ff_factor,
            "dropout": self.config.dropout,
            "activation": self.config.activation,
            "norm_first": self.config.norm_first,
        }

        model = TabICL(**self.model_config)
        model.to(device=self.config.device)

        if self.master_process:
            num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Model has {num_params} parameters.")

        # Freeze model components if requested
        if self.config.freeze_col:
            model.col_embedder.eval()
            for param in model.col_embedder.parameters():
                param.requires_grad = False

        if self.config.freeze_row:
            model.row_interactor.eval()
            for param in model.row_interactor.parameters():
                param.requires_grad = False

        if self.config.freeze_icl:
            model.icl_predictor.eval()
            for param in model.icl_predictor.parameters():
                param.requires_grad = False

        # Compile model if requested
        if self.config.model_compile:
            model = torch.compile(model, dynamic=True)
            if self.master_process:
                print("Model compiled successfully.")

        # Wrap model into DDP container if using distributed training
        if self.ddp:
            self.model = DDP(model, device_ids=[self.ddp_local_rank], broadcast_buffers=False)
            self.raw_model = self.model.module
        else:
            self.model = model
            self.raw_model = model

    def configure_prior(self):
        """
        Sets up a tabular dataset generator that creates synthetic datasets
        during training with controllable properties and data distributions.
        """

        if self.config.prior_dir is None:
            # Generate prior data on the fly
            dataset = PriorDataset(
                batch_size=self.config.batch_size,
                batch_size_per_gp=self.config.batch_size_per_gp,
                min_features=self.config.min_features,
                max_features=self.config.max_features,
                max_classes=self.config.max_classes,
                min_seq_len=self.config.min_seq_len,
                max_seq_len=self.config.max_seq_len,
                log_seq_len=self.config.log_seq_len,
                seq_len_per_gp=self.config.seq_len_per_gp,
                min_train_size=self.config.min_train_size,
                max_train_size=self.config.max_train_size,
                replay_small=self.config.replay_small,
                prior_type=self.config.prior_type,
                device=self.config.prior_device,
                n_jobs=1,  # Set to 1 to avoid nested parallelism during DDP
            )
        else:
            # Load pre-generated prior data from disk
            dataset = LoadPriorDataset(
                data_dir=self.config.prior_dir,
                batch_size=self.config.batch_size,
                ddp_world_size=self.ddp_world_size,
                ddp_rank=self.ddp_rank,
                start_from=self.config.load_prior_start,
                delete_after_load=self.config.delete_after_load,
                device=self.config.prior_device,
            )

        if self.master_process:
            print(dataset)

        # Create dataloader for efficient loading and prefetching
        self.dataloader = DataLoader(
            dataset,
            batch_size=None,  # No additional batching since PriorDataset handles batching internally
            shuffle=False,
            num_workers=1,
            prefetch_factor=4,
            pin_memory=True if self.config.prior_device == "cpu" else False,
            pin_memory_device=self.config.device if self.config.prior_device == "cpu" else "",
        )

    def configure_optimizer(self):
        """Configure optimizer and scheduler."""

        self.optimizer = optim.AdamW(
            params=self.raw_model.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay
        )
        self.scheduler = get_scheduler(config=self.config, optimizer=self.optimizer)

    def configure_amp(self):
        """Configure automatic mixed precision (AMP) for training."""

        self.amp = self.config.amp and "cuda" in self.config.device
        #self.scaler = torch.GradScaler("cuda", enabled=self.amp)
        self.scaler = torch.cuda.amp.GradScaler()
        if self.amp:
            if self.master_process:
                print(f"Automatic Mixed Precision is enabled.")
            self.amp_ctx = torch.autocast(
                device_type="cuda", dtype=torch.float16 if self.config.dtype == "float16" else torch.float32
            )
        else:
            self.amp_ctx = nullcontext()

    def configure_difficulty_weighting(self):
        """Configure v010 difficulty percentile weighting state.

        difficulty_window:
            최근 몇 개의 difficulty를 percentile 기준 분포로 사용할지 결정한다.

        difficulty_gamma:
            weight = (1 - p)^gamma 의 곡률을 결정한다.
            gamma = 1   -> 선형
            gamma > 1   -> 후반 급격 감소
            0 < gamma < 1 -> 초반 급격 감소
        """
        self.difficulty_window = max(1, int(getattr(self.config, "difficulty_window", 1024)))
        self.difficulty_gamma = float(getattr(self.config, "difficulty_gamma", 1.0))

        # Python list로 유지하면 구현이 단순하고 checkpoint 저장/복원도 쉽다.
        self.difficulty_history = []

    def get_difficulty_percentile(self, difficulty_value: float) -> float:
        """Return percentile of the current difficulty against recent history only.

        중요한 점:
        - 현재 sample은 아직 history에 넣지 않은 상태에서 percentile을 계산한다.
        - 즉, '최근 과거 W개'를 기준으로 현재 난이도의 상대적 위치를 본다.
        - history가 비어 있으면 warmup으로 간주하고 percentile=0.0으로 둔다.
          -> 초반에는 weight=1.0이 되어 불필요한 downweight를 피한다.
        """
        if len(self.difficulty_history) == 0:
            return 0.0

        history = np.asarray(self.difficulty_history, dtype=np.float32)
        difficulty_value = float(difficulty_value)

        # 현재 difficulty 이하인 과거 비율을 percentile로 사용한다.
        percentile = float((history <= difficulty_value).mean())

        # 수치 안정성을 위해 [0, 1] 범위로 클램프한다.
        percentile = min(max(percentile, 0.0), 1.0)
        return percentile

    def append_difficulty_history(self, difficulty_value: float):
        """Append one difficulty value and keep only the recent window."""
        self.difficulty_history.append(float(difficulty_value))

        # window를 초과하면 가장 오래된 기록부터 버린다.
        if len(self.difficulty_history) > self.difficulty_window:
            self.difficulty_history = self.difficulty_history[-self.difficulty_window:]

    def get_difficulty_weight(self, percentile: float) -> float:
        """Convert percentile p into a continuous loss weight.

        v010 core rule:
            weight = (1 - p)^gamma

        p=0 -> weight=1
        p=1 -> weight=0
        """
        percentile = min(max(float(percentile), 0.0), 1.0)
        return float((1.0 - percentile) ** self.difficulty_gamma)

    def get_latest_checkpoint(self):
        """Returns the latest checkpoint from `checkpoint_dir`

        Only considers files with the .ckpt extension (PyTorch checkpoint files).
        """
        ckpt_dir = self.config.checkpoint_dir

        if not os.path.isdir(ckpt_dir):
            return None

        # Filter for files with "ckpt" extension matching the pattern "step-*.ckpt"
        checkpoints = [f for f in os.listdir(ckpt_dir) if f.startswith("step-") and f.endswith(".ckpt")]

        if not checkpoints:
            return None

        # Sort the checkpoint files by step number and get the latest
        try:
            latest_checkpoint = sorted(checkpoints, key=lambda x: int(x.split("-")[1].split(".")[0]))[-1]
            checkpoint_path = os.path.join(ckpt_dir, latest_checkpoint)
            return checkpoint_path
        except Exception as e:
            print(f"Error parsing checkpoint filenames: {e}")
            return None

    def load_checkpoint(self):
        """Load model and training state from checkpoint.

        First checks if `checkpoint_path` is directly specified. If not, attempts to find
        the latest checkpoint in the checkpoint directory.
        """

        checkpoint_path = None
        if hasattr(self.config, "checkpoint_path") and self.config.checkpoint_path:
            checkpoint_path = self.config.checkpoint_path
        elif hasattr(self.config, "checkpoint_dir") and self.config.checkpoint_dir:
            checkpoint_path = self.get_latest_checkpoint()

        if checkpoint_path is None or not os.path.exists(checkpoint_path):
            print("No checkpoint found, starting from scratch.")
            return

        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.config.device, weights_only=True)

        # Load model state
        if "state_dict" not in checkpoint:
            raise ValueError("Checkpoint does not contain model state")

        self.raw_model.load_state_dict(checkpoint["state_dict"])

        # only_load_model=True면 model weight만 불러오고
        # optimizer/scheduler/step/history는 새 학습처럼 시작한다.
        if self.config.only_load_model:
            print("Only loading model weights")
            return

        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.curr_step = checkpoint["curr_step"]

        # v010: difficulty history 복원
        saved_history = checkpoint.get("difficulty_history", [])

        # DDP 저장 시: [rank0_history, rank1_history, ...] 형태로 저장된다.
        # single GPU 저장 시: [d1, d2, d3, ...] 형태일 수 있다.
        if self.ddp and isinstance(saved_history, list) and len(saved_history) > 0 and isinstance(saved_history[0],
                                                                                                  list):
            if self.ddp_rank < len(saved_history):
                self.difficulty_history = list(saved_history[self.ddp_rank])
            else:
                self.difficulty_history = []
        else:
            # single GPU checkpoint 또는 구버전 checkpoint fallback
            self.difficulty_history = list(saved_history) if isinstance(saved_history, list) else []

        # 현재 config의 difficulty_window에 맞춰 tail만 유지
        if len(self.difficulty_history) > self.difficulty_window:
            self.difficulty_history = self.difficulty_history[-self.difficulty_window:]

        print(f"Resuming training at step {self.curr_step}")
        print(f"Restored difficulty history with {len(self.difficulty_history)} entries")

    def save_checkpoint(self, name: str):
        """Save model and training state to checkpoint file.

        v010 추가 사항:
        - 최근 difficulty history도 함께 저장한다.
        - DDP에서는 각 rank의 history가 다를 수 있으므로,
          저장 직전에 all_gather_object로 rank별 history를 모은 뒤
          master process만 실제 파일을 기록한다.
        """

        # 각 rank의 최근 difficulty history를 직렬화 가능한 list로 준비한다.
        local_history = list(self.difficulty_history)

        if self.ddp:
            gathered_histories = [None for _ in range(self.ddp_world_size)]
            all_gather_object(gathered_histories, local_history)

            # 실제 파일 저장은 master만 수행한다.
            if not self.master_process:
                return

            difficulty_history_to_save = gathered_histories
        else:
            difficulty_history_to_save = local_history

        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(self.config.checkpoint_dir, name)

        checkpoint = {
            "config": self.model_config,
            "state_dict": self.raw_model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "curr_step": self.curr_step,
            # v010: 최근 difficulty history 저장
            "difficulty_history": difficulty_history_to_save,
        }
        torch.save(checkpoint, checkpoint_path)

    def manage_checkpoint(self):
        """
        Manages the number of temporary checkpoints by deleting the oldest ones
        if the count exceeds `max_checkpoints`. Permanent checkpoints are ignored.
        """
        ckpt_dir = self.config.checkpoint_dir
        limit = self.config.max_checkpoints

        # Filter for files with "ckpt" extension matching the pattern "step-*.ckpt"
        checkpoints = [f for f in os.listdir(ckpt_dir) if f.startswith("step-") and f.endswith(".ckpt")]
        temp_checkpoints = []
        for ckpt in checkpoints:
            try:
                step = int(ckpt.split("-")[1].split(".")[0])
                # Consider a checkpoint temporary if its step is not divisible by save_perm_every
                if step % self.config.save_perm_every != 0:
                    temp_checkpoints.append((step, ckpt))
            except:
                continue  # Ignore files that don't match the format

        # Sort temporary checkpoints by step number (ascending)
        temp_checkpoints.sort(key=lambda x: x[0])

        # Remove oldest temporary checkpoints if limit is exceeded
        num_to_delete = len(temp_checkpoints) - limit
        if num_to_delete > 0:
            for step, ckpt_name in temp_checkpoints[:num_to_delete]:
                ckpt_path = os.path.join(ckpt_dir, ckpt_name)
                try:
                    os.remove(ckpt_path)
                except Exception as e:
                    print(f"Error removing checkpoint {ckpt_path}: {e}")

    @ddp_cleanup
    def train(self):
        """Main training loop.

        Iterates through batches, processes them, updates model parameters,
        and handles checkpoint saving and metric logging.
        """

        if self.master_process:
            step_progress = tqdm(range(self.curr_step, self.config.max_steps), desc="Step", leave=True)
        else:
            step_progress = range(self.curr_step, self.config.max_steps)

        dataloader = iter(self.dataloader)
        for step in step_progress:
            # Get the next batch
            with Timer() as prior_timer:
                batch = next(dataloader)
            prior_time = prior_timer.elapsed

            # Train the model on the batch
            with Timer() as train_timer:
                results = self.run_batch(batch)
            train_time = train_timer.elapsed

            # Clear CUDA cache to free memory
            torch.cuda.empty_cache()

            self.curr_step = step + 1

            if self.master_process:
                # Add timing information to results
                results.update({"prior_time": prior_time, "train_time": train_time})

                # Update progress bar with rounded values for cleaner display
                step_progress.set_postfix(**{k: round(v, 3) if isinstance(v, float) else v for k, v in results.items()})

            # v010 + DDP resume exactness:
            # save_checkpoint() 내부에서 rank별 difficulty history를 모으므로
            # DDP일 때는 모든 rank가 여기로 들어와야 한다.
            is_temp_save = self.curr_step % self.config.save_temp_every == 0
            is_perm_save = self.curr_step % self.config.save_perm_every == 0

            if is_temp_save or is_perm_save:
                ckpt_name = f"step-{self.curr_step}.ckpt"
                self.save_checkpoint(name=ckpt_name)

                # checkpoint 파일 정리는 master만 수행한다.
                if self.master_process and is_temp_save and not is_perm_save and self.config.max_checkpoints > 0:
                    self.manage_checkpoint()

            # Logging to Weights & Biases
            if self.wandb_run is not None:
                # Add learning rate to results
                results["lr"] = self.scheduler.get_last_lr()[0]
                wandb.log(results, step=self.curr_step)

    def validate_micro_batch(self, micro_seq_len, micro_train_size):
        """
        Validate consistent sequence length and train size within a micro batch.

        Ensures all datasets in a micro batch share the same sequence length and
        train/test split position, required for efficient batch processing during
        gradient accumulation.

        Parameters
        ----------
        micro_seq_len : Tensor (micro_batch_size,)
            Sequence lengths for each dataset.

        micro_train_size : Tensor (micro_batch_size,)
            Training sizes (split positions) for each dataset.

        Returns
        -------
        tuple (int, int)
            The common (seq_len, train_size) for the micro batch.

        Raises
        ------
        ValueError
            If sequence lengths or train sizes are inconsistent.
        """
        if len(torch.unique(micro_seq_len)) > 1:
            raise ValueError("All datasets in the micro batch must have the same sequence length.")

        if len(torch.unique(micro_train_size)) > 1:
            raise ValueError("All datasets in the micro batch must have the same training size.")

        seq_len = micro_seq_len[0].item()
        train_size = micro_train_size[0].item()

        return seq_len, train_size

    def align_micro_batch(self, micro_X, micro_y, micro_d, seq_len):
        """
        Truncate micro batch tensors to required dimensions.

        Truncates sequence length and feature dimensions to the validated `seq_len`
        and the maximum active features (`micro_d.max()`) respectively. This optimizes
        memory and computation by removing unused tensor elements.

        Parameters
        ----------
        micro_X : Tensor (B, T, H)
            Input features per dataset.

        micro_y : Tensor (B, T)
            Target labels per dataset.

        micro_d : Tensor (B,)
            Number of active features per dataset.

        seq_len : int
            Validated sequence length for this micro batch.

        Returns
        -------
        tuple (Tensor, Tensor)
            Truncated (micro_X, micro_y) tensors with shapes
            (B, seq_len, micro_d.max()) and (B, seq_len).
        """
        # Truncate sequence length
        if micro_X.shape[1] > seq_len:
            micro_X = micro_X[:, :seq_len]

        if micro_y.shape[1] > seq_len:
            micro_y = micro_y[:, :seq_len]

        # Truncate feature dimension
        max_features = micro_d.max().item()
        if micro_X.shape[-1] > max_features:
            micro_X = micro_X[..., :max_features]

        return micro_X, micro_y

    def run_micro_batch(self, micro_batch, micro_batch_idx, num_micro_batches):
        """Process a micro batch for gradient accumulation.

        v010 변경 사항:
        - difficulty = CE - entropy 는 그대로 유지한다.
        - 다만 difficulty > 0 이진 Hard gate는 제거한다.
        - 대신 최근 difficulty history(window) 대비 percentile을 계산한다.
        - percentile p로부터 weight=(1-p)^gamma 를 구해 연속적으로 손실을 가중한다.
        """
        micro_X, micro_y, micro_d, micro_seq_len, micro_train_size = micro_batch
        seq_len, train_size = self.validate_micro_batch(micro_seq_len, micro_train_size)
        micro_X, micro_y = self.align_micro_batch(micro_X, micro_y, micro_d, seq_len)

        # Move to device
        micro_X = micro_X.to(self.config.device)
        micro_y = micro_y.to(self.config.device)
        micro_d = micro_d.to(self.config.device)

        y_train = micro_y[:, :train_size]
        y_test = micro_y[:, train_size:]

        # Set DDP gradient sync for last micro batch only
        if self.ddp:
            self.model.require_backward_grad_sync = micro_batch_idx == num_micro_batches - 1

        with self.amp_ctx:
            pred = self.model(micro_X, y_train, micro_d)  # (B, test_size, max_classes)
            pred = pred.flatten(end_dim=-2)
            true = y_test.long().flatten()

            # Base loss (raw CE)
            ce = F.cross_entropy(pred, true)

            # Non-finite guard for CE itself
            if not torch.isfinite(ce):
                raise NonFiniteLossError(
                    f"Non-finite pred at step {self.curr_step} micro-batch {micro_batch_idx + 1}/{num_micro_batches}"
                )

        # Difficulty는 autocast 밖에서 안정적으로 계산한다.
        with torch.no_grad():
            num_classes = pred.shape[-1]
            counts = torch.bincount(true, minlength=num_classes).to(dtype=torch.float32)
            total = counts.sum()

            if total > 0:
                p_label = counts / total
                p_label = p_label[p_label > 0]
                entropy = -(p_label * torch.log(p_label)).sum()  # scalar
            else:
                entropy = torch.tensor(0.0, device=true.device, dtype=torch.float32)

            # v009와 동일한 difficulty 정의 유지
            difficulty = ce.detach().to(dtype=torch.float32) - entropy
            difficulty_value = float(difficulty.item())

            # v010:
            # 현재 difficulty는 "최근 과거 history" 기준으로 percentile을 계산한다.
            # 아직 현재 sample은 history에 넣지 않는다.
            percentile = self.get_difficulty_percentile(difficulty_value)

            # 단일 하이퍼 gamma를 사용하는 연속 가중
            weight_value = self.get_difficulty_weight(percentile)

            # 현재 sample의 percentile 계산이 끝난 뒤 history에 추가한다.
            self.append_difficulty_history(difficulty_value)

        # Loss tensor와 같은 device/dtype으로 weight를 만든다.
        weight = ce.new_tensor(weight_value)
        loss = ce * weight

        # Non-finite guard for weighted loss
        with self.amp_ctx:
            if not torch.isfinite(loss):
                raise NonFiniteLossError(
                    f"Non-finite loss at step {self.curr_step} micro-batch {micro_batch_idx + 1}/{num_micro_batches}: "
                    f"loss={loss.detach().float().item()}"
                )

        # Scale loss for gradient accumulation and backpropagate
        scaled_loss = loss / num_micro_batches
        self.scaler.scale(scaled_loss).backward()

        with torch.no_grad():
            micro_results = {}

            # raw CE는 계속 남겨서 기존 지표와 비교 가능하게 둔다.
            micro_results["ce"] = (ce / num_micro_batches).item()

            # 실제 학습에 사용된 가중 손실
            micro_results["ce_weighted"] = scaled_loss.item()

            micro_results["entropy"] = (entropy / num_micro_batches).item()
            micro_results["difficulty"] = difficulty_value / num_micro_batches

            # v010 신규 로그
            micro_results["percentile"] = percentile / num_micro_batches
            micro_results["weight"] = weight_value / num_micro_batches

            accuracy = (pred.argmax(dim=1) == true).sum() / len(true)
            micro_results["accuracy"] = accuracy.item() / num_micro_batches

        return micro_results

    def run_batch(self, batch):
        """
        Trains the model on a batch of datasets. Handles gradient accumulation by
        splitting the batch into micro-batches. Supports variable-sized datasets
        by padding. Skips micro-batches on CUDA OOM errors. Updates model
        parameters and returns loss and accuracy metrics.

        Parameters
        ----------
        batch: tuple
            Contains tensors (X, y, d, seq_len, train_size) for the batch.
            X and y can be Tensors or NestedTensors (for variable sequence lengths).

        Returns
        ------
        dict
            Dictionary containing 'ce' (cross-entropy loss) and 'accuracy'.

        Raises
        ------
        RuntimeError
            If more than 10% of micro-batches fail due to OOM errors.
        """
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        # Pad nested tensors to the same size
        batch = [t.to_padded_tensor(padding=0.0) if t.is_nested else t for t in batch]

        # Split the batch into micro-batches along the first dimension
        num_micro_batches = math.ceil(self.config.batch_size / self.config.micro_batch_size)
        micro_batches = [torch.split(t, self.config.micro_batch_size, dim=0) for t in batch]
        micro_batches = list(zip(*micro_batches))

        results = {
            "ce": 0.0,
            "ce_weighted": 0.0,
            "entropy": 0.0,
            "difficulty": 0.0,
            "percentile": 0.0,
            "weight": 0.0,
            "accuracy": 0.0,
        }
        failed_batches = 0
        nonfinite_hit = False

        for idx, micro_batch in enumerate(micro_batches):
            try:
                micro_results = self.run_micro_batch(micro_batch, idx, num_micro_batches)
                for k, v in micro_results.items():
                    results[k] = results.get(k, 0.0) + v

            except NonFiniteLossError as e:
                # Drop the whole batch to avoid partial gradient contamination
                print(f"Warning: {e}. Dropping this batch (no optimizer step) at step {self.curr_step}.")
                nonfinite_hit = True
                break

            except torch.cuda.OutOfMemoryError:
                print(
                    f"Warning: OOM error in micro-batch {idx + 1}/{num_micro_batches} at step {self.curr_step}. Skipping."
                )
                torch.cuda.empty_cache()
                failed_batches += 1
                continue

        # If any non-finite occurred, discard accumulated grads and skip optimizer/scaler/scheduler step
        if nonfinite_hit:
            self.optimizer.zero_grad(set_to_none=True)

            # Optional: clear cache to reduce cascading OOM after NaNs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Add a signal in logs
            results["nonfinite"] = 1.0
            results["ce"] = float("nan")
            results["ce_weighted"] = float("nan")
            results["entropy"] = float("nan")
            results["difficulty"] = float("nan")
            results["percentile"] = float("nan")
            results["weight"] = float("nan")
            results["accuracy"] = 0.0
            return results
        else:
            results["nonfinite"] = 0.0

        failure_ratio = failed_batches / num_micro_batches
        if failure_ratio > 0.1:
            raise RuntimeError(
                f"({failure_ratio:.1%}) of micro-batches failed due to OOM at step {self.curr_step}. "
                f"Please check configuration to reduce memory consumption."
            )

        # Clip the gradient
        if self.config.gradient_clipping > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clipping)

        # Update parameters
        self.scaler.step(self.optimizer)
        self.scaler.update()

        # Update the learning rate
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()

        return results


if __name__ == "__main__":
    parser = build_parser()

    # Backward compatibility:
    # 예전 실행 스크립트가 --hard_loss_weight를 넘겨도 파싱이 깨지지 않게만 유지한다.
    # v010에서는 실제 학습 로직에서 이 값은 사용하지 않는다.
    if not any(getattr(a, "dest", None) == "hard_loss_weight" for a in parser._actions):
        parser.add_argument(
            "--hard_loss_weight",
            type=float,
            default=0.1,
            help="Deprecated in v010. Kept only for backward CLI compatibility.",
        )

    # 최근 몇 개의 difficulty를 percentile 기준 분포로 쓸지 결정한다.
    if not any(getattr(a, "dest", None) == "difficulty_window" for a in parser._actions):
        parser.add_argument(
            "--difficulty_window",
            type=int,
            default=1024,
            help="Number of recent difficulty values used to compute percentile.",
        )

    # weight=(1-p)^gamma 의 곡률을 조절하는 단일 하이퍼
    if not any(getattr(a, "dest", None) == "difficulty_gamma" for a in parser._actions):
        parser.add_argument(
            "--difficulty_gamma",
            type=float,
            default=1.0,
            help="Gamma for percentile-based weighting: weight=(1-p)^gamma.",
        )

    config = parser.parse_args()

    try:
        # Set the start method for subprocesses to 'spawn'
        set_start_method("spawn")
    except RuntimeError:
        pass  # Ignore the error if the context has already been set

    # Create trainer and start training
    trainer = Trainer(config)
    trainer.train()
