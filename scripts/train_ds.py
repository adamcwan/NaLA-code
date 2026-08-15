import os
import sys

# --- repo bootstrap: make `src/` importable when run as a plain script ---
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.abspath(os.path.join(_THIS_DIR, os.pardir, "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import json
import torch
import torch.distributed as dist
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import math
import argparse
import contextlib


import deepspeed

# Set CUDA_VISIBLE_DEVICES in your shell before launching training.

from nala.paths import DEEPSPEED_STEP2_CONFIG, DEFAULT_DATA_ROOT, OUTPUTS_DIR

from nala.models.model7B import LayoutLLM, model_config, point_backbone_config

from nala.data.data_preprocess_new import ThreeDFrontDataset, LayoutLLMDataCollator


class DistributedWeightedSampler(DistributedSampler):
    def __init__(
        self,
        dataset,
        weights,
        num_replicas=None,
        rank=None,
        num_samples=None,
        replacement=True,
        generator=None,
    ):
        super(DistributedWeightedSampler, self).__init__(
            dataset, num_replicas, rank, shuffle=False
        )
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.replacement = replacement
        self.generator = generator

        self.num_samples = (
            int(len(self.weights)) if num_samples is None else num_samples
        )

        self.num_samples_per_replica = int(
            math.ceil(self.num_samples / self.num_replicas)
        )

    def __iter__(self):

        g = torch.Generator()
        if self.generator is None:
            g.manual_seed(self.seed + self.epoch)
        else:
            g = self.generator

        global_indices = torch.multinomial(
            self.weights, self.num_samples, self.replacement, generator=g
        ).tolist()

        total_size = self.num_samples_per_replica * self.num_replicas
        if len(global_indices) < total_size:
            padding = global_indices[: (total_size - len(global_indices))]
            global_indices += padding
        else:
            global_indices = global_indices[:total_size]

        assert len(global_indices) == total_size
        indices = global_indices[self.rank : total_size : self.num_replicas]

        assert len(indices) == self.num_samples_per_replica

        return iter(indices)

    def __len__(self):
        return self.num_samples_per_replica


def batch_to_device(batch, device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    elif isinstance(batch, dict):
        return {k: batch_to_device(v, device) for k, v in batch.items()}
    elif isinstance(batch, list):
        return [batch_to_device(v, device) for v in batch]
    else:
        return batch


def save_nuclear_checkpoint(model, output_dir, epoch, step):
    """"""

    # DeepSpeedEngine -> LayoutLLM
    model_to_save = model.module if hasattr(model, "module") else model

    os.makedirs(output_dir, exist_ok=True)
    file_name = f"checkpoint-nuclear-epoch-{epoch}-step-{step}.pth"
    save_path = os.path.join(output_dir, file_name)

    print(f"☢️ [Nuclear Save] Gathering FULL state_dict from Rank 0...")
    full_state_dict = model_to_save.state_dict()

    cpu_state_dict = {k: v.cpu() for k, v in full_state_dict.items()}

    print(f"☢️ [Nuclear Save] Saving {len(cpu_state_dict)} tensors to {save_path}...")
    torch.save(
        {
            "epoch": epoch,
            "global_step": step,
            "model_state_dict": cpu_state_dict,
        },
        save_path,
    )

    # def save_tokenizer_and_special_tokens(model, save_dir):
    os.makedirs(os.path.join(output_dir, "tokenizer"), exist_ok=True)
    model_to_save.tokenizer.save_pretrained(os.path.join(output_dir, "tokenizer"))
    with open(
        os.path.join(output_dir, "tokenizer", "special_tokens.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(model_to_save.config.special_tokens, f, ensure_ascii=False, indent=2)

    print(f"✅ [Nuclear Save] Done. File size will be large.")

    del full_state_dict
    del cpu_state_dict
    # ==========================================

    # ==========================================


def get_cosine_schedule_with_warmup(
    optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5, last_epoch=-1
):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(
            0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
        )

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)


def parse_args():
    parser = argparse.ArgumentParser(description="Train LayoutLLM Distributed")

    parser.add_argument(
        "--local_rank", type=int, default=int(os.getenv("LOCAL_RANK", -1))
    )

    parser.add_argument("--stage", type=int, default=2)
    parser.add_argument("--base_model_path", type=str, default="")
    parser.add_argument("--data_root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output_dir", type=str, default=str(OUTPUTS_DIR / "ckpt"))
    parser.add_argument("--log_dir", type=str, default=str(OUTPUTS_DIR / "ckpt"))

    # Model hyperparameters
    parser.add_argument("--hidden_size", type=int, default=3584)
    parser.add_argument("--item_position_dim", type=int, default=5)
    parser.add_argument("--pos_decoder_layer", type=int, default=3)
    parser.add_argument("--pos_decoder_dim", type=list[int], default=[128, 64, 32])
    parser.add_argument("--projection_hidden_layer", type=int, default=2)
    parser.add_argument("--projection_hidden_dim", type=list[int], default=[128, 128])

    parser.add_argument("--max_assets_per_seq", type=int, default=20)
    parser.add_argument(
        "--asset_encoder_type",
        type=str,
        default="pointbert",
        choices=["pointbert", "pointmae"],
        help="Asset point cloud encoder backbone",
    )
    parser.add_argument(
        "--asset_encoder_ckpt",
        type=str,
        default=None,
        help="Override asset encoder checkpoint path",
    )
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha scaling")

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_acc_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument(
        "--encoder_lr",
        type=float,
        default=0.0,
        help="Separate lr for asset_encoder. 0 = frozen (default).",
    )
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--save_epochs", type=int, default=10)
    parser.add_argument("--dataset_to_use", type=str, default="3D_FRONT")
    parser.add_argument("--imaginarium_mix_ratio", type=float, default=0.7)
    parser.add_argument("--presume_gt_rate", type=float, default=0.1)

    parser.add_argument("--eval_steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--mem_epoch_and_opt_state", type=int, default=0)

    return parser.parse_args()


def nan_hook(module, args, output):

    if isinstance(output, tuple):
        tensor = output[0]
    elif isinstance(output, torch.Tensor):
        tensor = output
    else:
        return

    if torch.isnan(tensor).any() or torch.isinf(tensor).any():

        rank = dist.get_rank() if dist.is_initialized() else 0
        print(
            f"\n[Rank {rank}] !!! NaN/Inf detected in {module.__class__.__name__} !!!"
        )

        print(f" - Shape: {tensor.shape}")
        print(f" - Max value: {tensor.max().item()}")
        print(f" - Min value: {tensor.min().item()}")
        print(f" - Mean value: {tensor.mean().item()}")

        if tensor.dim() == 3:

            nan_mask = torch.isnan(tensor) | torch.isinf(tensor)
            b_idx, s_idx, _ = torch.where(nan_mask)
            if len(b_idx) > 0:
                print(f" - First bad token at Batch: {b_idx[0]}, Seq: {s_idx[0]}")

        raise RuntimeError(f"NaN found in layer: {module}")


def main():
    args = parse_args()

    args.per_device_train_batch_size = args.batch_size
    args.gradient_accumulation_steps = args.grad_acc_steps

    pass
    deepspeed.init_distributed()

    global_rank = dist.get_rank()

    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = dist.get_world_size()

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    if global_rank == 0:

        print(
            f"Training on {world_size} GPUs. Global Batch Size (Approx) = {args.batch_size * args.grad_acc_steps * world_size}"
        )
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(args.log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=args.log_dir)
    else:
        writer = None

    seed = args.seed + global_rank
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # -----------------------------------------------------------------------

    # -----------------------------------------------------------------------
    if global_rank == 0:
        print("Loading Dataset...")

        # 3D front dataset
    scene_list_path = "data/3Dfront_cleaned/converted_scenes_file_list.json"
    with open(scene_list_path, "r") as file:
        ThreeD_all_scene_list = json.load(file)
    ThreeD_all_scene_list = ThreeD_all_scene_list[:-10]

    ThreeD_layout_data_dir = args.data_root + "/3Dfront_cleaned/centralized_scene"
    ThreeD_asset_data_dir = args.data_root + "/3Dfront_cleaned/3D-FUTURE-model"
    ThreeD_asset_data_desc = args.data_root + "/3Dfront_cleaned/empty_scene_glbs"
    ThreeD_asset_swap_dict_dir = (
        args.data_root + "/3Dfront_cleaned/category_to_model_ids.json"
    )

    ThreeD_all_dataset = ThreeDFrontDataset(
        ThreeD_all_scene_list,
        ThreeD_layout_data_dir,
        ThreeD_asset_data_dir,
        ThreeD_asset_data_desc,
        use_asset_desc=True,
        use_scene_desc=True,
        use_asset_swap=True,
        augment_scene_rot=True,
        augment_asset_rot=False,
        asset_swap_dict_dir=ThreeD_asset_swap_dict_dir,
        pristine_prob=args.presume_gt_rate,
        sampled_orders_path=os.path.join(
            args.data_root, "3Dfront_cleaned/sampled_orders.json"
        ),
        asset_usage_table_path=os.path.join(
            args.data_root, "3Dfront_cleaned/usage_table.json"
        ),
    )

    # Imaginarium dataset
    with open("data/Imaginarium/converted_scenes_file_list.json", "r") as file:
        Imaginrium_all_scene_list = json.load(file)
    Imaginrium_all_scene_list = Imaginrium_all_scene_list[:-2]

    Imaginrium_layout_data_dir = args.data_root + "/Imaginarium/centralized_scene"
    Imaginrium_asset_data_dir = args.data_root + "/Imaginarium/imaginarium_assets_obj"
    Imaginrium_asset_data_desc = args.data_root + "/Imaginarium/empty_scene_glbs"
    Imaginrium_asset_swap_dict_dir = (
        args.data_root + "/Imaginarium/category_to_model_ids.json"
    )
    Imaginrium_category_list = (
        args.data_root + "/Imaginarium/model_ids_to_category.json"
    )

    Imaginrium_all_set = ThreeDFrontDataset(
        Imaginrium_all_scene_list,
        Imaginrium_layout_data_dir,
        Imaginrium_asset_data_dir,
        Imaginrium_asset_data_desc,
        use_asset_desc=True,
        use_scene_desc=True,
        use_asset_swap=True,
        augment_scene_rot=True,
        augment_asset_rot=False,
        asset_swap_dict_dir=Imaginrium_asset_swap_dict_dir,
        asset_category_list=Imaginrium_category_list,
        pristine_prob=args.presume_gt_rate,
        sampled_orders_path=os.path.join(
            args.data_root, "Imaginarium/sampled_orders.json"
        ),
        asset_usage_table_path=os.path.join(
            args.data_root, "Imaginarium/usage_table.json"
        ),
    )

    # M3DLayout dataset
    with open(
        "data/M3DLayout/scene_dataset/infinigen_converted/converted_scenes_file_list.json",
        "r",
    ) as file:
        M3D_all_scene_list = json.load(file)

    M3D_layout_data_dir = (
        args.data_root
        + "/M3DLayout/scene_dataset/infinigen_converted/centralized_scene"
    )
    M3D_asset_data_dir = (
        args.data_root + "/M3DLayout/scene_dataset/infinigen_converted/assets"
    )
    M3D_asset_data_desc = (
        args.data_root + "/M3DLayout/scene_dataset/infinigen_converted/empty_scene_glbs"
    )
    M3D_asset_swap_dict_dir = (
        args.data_root
        + "/M3DLayout/scene_dataset/infinigen_converted/category_to_model_ids.json"
    )
    M3D_category_list = (
        args.data_root
        + "/M3DLayout/scene_dataset/infinigen_converted/model_ids_to_category.json"
    )

    M3D_all_set = ThreeDFrontDataset(
        M3D_all_scene_list,
        M3D_layout_data_dir,
        M3D_asset_data_dir,
        M3D_asset_data_desc,
        use_asset_desc=True,
        use_scene_desc=True,
        use_asset_swap=False,
        augment_scene_rot=False,
        augment_asset_rot=False,
        asset_swap_dict_dir=M3D_asset_swap_dict_dir,
        asset_category_list=M3D_category_list,
        pristine_prob=args.presume_gt_rate,
        sampled_orders_path="data/M3DLayout/scene_dataset/infinigen_converted/sampled_orders.json",
        asset_usage_table_path="data/M3DLayout/scene_dataset/infinigen_converted/usage_table.json",
        scene_is_m3dlayout=True,
    )

    if args.dataset_to_use == "3D_FRONT":
        train_dataset = ThreeD_all_dataset
        sampler_cls = DistributedSampler
        sampler_kwargs = {"shuffle": True}

    elif args.dataset_to_use == "Imaginarium":
        train_dataset = Imaginrium_all_set
        sampler_cls = DistributedSampler
        sampler_kwargs = {"shuffle": True}

    elif args.dataset_to_use == "M3DLayout":
        train_dataset = M3D_all_set
        sampler_cls = DistributedSampler
        sampler_kwargs = {"shuffle": True}

    elif args.dataset_to_use == "mixed_all":
        # M3DLayout : 3D-FRONT : Imaginarium = 2 : 2 : 1
        # M3DLayout keeps its own augmentation (no swap, no scene rot)
        # 3D-FRONT / Imaginarium keep their own augmentation (with swap, scene rot)
        n_m3d = len(M3D_all_set)
        n_3df = len(ThreeD_all_dataset)
        n_img = len(Imaginrium_all_set)

        # Use Imaginarium as the base "1 unit", oversample to achieve 2:2:1
        # Total epoch samples ≈ repeat_img * n_img * 5
        # M3DLayout contributes 2/5, 3DFront 2/5, Imaginarium 1/5
        # Oversample Imaginarium so total epoch ~20k scenes (reasonable)
        target_unit = 2000  # ~2000 scenes per "unit"
        repeat_img = max(1, int(target_unit / n_img))
        repeat_m3d = max(1, int(target_unit * 2 / n_m3d))
        repeat_3df = max(1, int(target_unit * 2 / n_3df))

        datasets_to_concat = (
            [M3D_all_set] * repeat_m3d
            + [ThreeD_all_dataset] * repeat_3df
            + [Imaginrium_all_set] * repeat_img
        )

        train_dataset = ConcatDataset(datasets_to_concat)
        sampler_cls = DistributedSampler
        sampler_kwargs = {"shuffle": True}

        if global_rank == 0:
            n_eff_m3d = repeat_m3d * n_m3d
            n_eff_3df = repeat_3df * n_3df
            n_eff_img = repeat_img * n_img
            n_total = n_eff_m3d + n_eff_3df + n_eff_img
            print(f"[Mixed All] Target Ratio M3DLayout:3DFront:Imaginarium = 2:2:1")
            print(f"  Original sizes: M3D={n_m3d}, 3DF={n_3df}, IMG={n_img}")
            print(
                f"  Repeat factors: M3D={repeat_m3d}, 3DF={repeat_3df}, IMG={repeat_img}"
            )
            print(
                f"  Effective sizes: M3D={n_eff_m3d}, 3DF={n_eff_3df}, IMG={n_eff_img}"
            )
            print(f"  Total epoch scenes: {n_total}")
            print(
                f"  Effective ratio: {n_eff_m3d/n_total:.2f} : {n_eff_3df/n_total:.2f} : {n_eff_img/n_total:.2f}"
            )

            # -----------------------------------------------------------------------
            # B. Initialize Model
            # -----------------------------------------------------------------------
    if global_rank == 0:
        print("Initializing Model...")

    config = model_config(
        device=device,
        token_3D_start_end=True,
        token_item_start_end=True,
        hidden_size=args.hidden_size,
        item_position_dim=args.item_position_dim,
        pos_decoder_layer=args.pos_decoder_layer,
        pos_decoder_dim=args.pos_decoder_dim,
        asset_encoder_type=args.asset_encoder_type,
        asset_encoder_ckpt_path=args.asset_encoder_ckpt,
    )

    point_config = point_backbone_config(
        model_name="",
        load_model=True,
        model_dir="",
        trans_dim=384,
        depth=12,
        drop_path_rate=0.1,
        cls_dim=40,
        num_heads=6,
        group_size=32,
        num_group=512,
        point_dims=3,
        encoder_dims=256,
        scene_dim=6,
        box_dim=3,
        box_hidden_layer=2,
        box_hidden_dim=[128, 128],
        use_max_pool=True,
        use_color=True,
        projection_hidden_layer=args.projection_hidden_layer,
        projection_hidden_dim=args.projection_hidden_dim,
    )

    model = LayoutLLM(
        # base_model_name_or_path=args.base_model_path,
        config=config,
        point_backbone_config=point_config,
    )
    model.base.gradient_checkpointing_enable()
    model.add_lora(r=args.lora_r, lora_alpha=args.lora_alpha)

    if args.stage == 1:
        model.set_trainable_modules_for_finetune(stage=1, debug_mode=False)
    else:
        model.set_trainable_modules_for_finetune(stage=2, debug_mode=False)

        # Optionally unfreeze the asset encoder with a separate (very small) learning rate
    if args.encoder_lr > 0:
        if global_rank == 0:
            print(f"🔓 Unfreezing asset_encoder with lr={args.encoder_lr}")
        for p in model.extractor.asset_encoder.parameters():
            p.requires_grad = True

    if args.resume_from:
        if global_rank == 0:
            print(f"☢️ [Nuclear Load] Loading FULL model from {args.resume_from}")

        checkpoint = torch.load(
            args.resume_from, map_location="cpu", weights_only=False
        )

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

            # Filter out LoRA keys whose shapes don't match (e.g. resuming r=8 into r=32).
            # Non-LoRA weights load normally; mismatched LoRA layers reinitialize.
        current_sd = model.state_dict()
        filtered_sd = {}
        skipped_lora = []
        for k, v in state_dict.items():
            if k in current_sd and v.shape != current_sd[k].shape:
                skipped_lora.append(k)
            else:
                filtered_sd[k] = v

        msg = model.load_state_dict(filtered_sd, strict=False)

        if global_rank == 0:
            print("☢️ [Nuclear Load] Result:")
            print(f"   Missing Keys: {len(msg.missing_keys)}")
            if len(msg.missing_keys) > 0:
                print(f"   Sample Missing: {msg.missing_keys[:10]}")
            print(f"   Unexpected Keys: {len(msg.unexpected_keys)}")
            if skipped_lora:
                print(
                    f"   Skipped (shape mismatch, likely LoRA rank change): {len(skipped_lora)}"
                )
                print(f"   Sample Skipped: {skipped_lora[:5]}")

            has_extractor = any("extractor" in k for k in state_dict.keys())
            has_lora = any("lora" in k for k in state_dict.keys())
            print(
                f"   Safety Check -> Contains Extractor: {has_extractor}, Contains LoRA: {has_lora}"
            )

            if not has_extractor:
                print(
                    "⚠️⚠️⚠️ WARNING: Extractor weights NOT FOUND in this checkpoint! ⚠️⚠️⚠️"
                )

                # -----------------------------------------------------------------------

                # -----------------------------------------------------------------------
    collator = LayoutLLMDataCollator(
        model.tokenizer,
        model.special_token_map,
        max_length=args.max_length,
        shuffle_items=True,
        max_items=args.max_assets_per_seq,
        sampling_prob=0.8,
        anchor_threshold=0.5,
        asset_desc_dropout=True,
        permute_type_tokens=False,
    )

    train_sampler = sampler_cls(
        train_dataset,
        num_replicas=dist.get_world_size(),
        rank=dist.get_rank(),
        **sampler_kwargs,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
        drop_last=True,
    )

    # -----------------------------------------------------------------------
    # D. Optimizer & Scheduler Prep (multi-group LR)
    # -----------------------------------------------------------------------
    no_decay = ["bias", "LayerNorm.weight"]

    encoder_param_ids = set()
    if args.encoder_lr > 0:
        encoder_param_ids = {
            id(p) for p in model.extractor.asset_encoder.parameters() if p.requires_grad
        }

    def _is_encoder(n, p):
        return id(p) in encoder_param_ids

    encoder_decay = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and _is_encoder(n, p) and not any(nd in n for nd in no_decay)
    ]
    encoder_no_decay = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and _is_encoder(n, p) and any(nd in n for nd in no_decay)
    ]
    main_decay = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad
        and not _is_encoder(n, p)
        and not any(nd in n for nd in no_decay)
    ]
    main_no_decay = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not _is_encoder(n, p) and any(nd in n for nd in no_decay)
    ]

    optimizer_grouped_parameters = [
        {"params": main_decay, "weight_decay": args.weight_decay, "lr": args.lr},
        {"params": main_no_decay, "weight_decay": 0.0, "lr": args.lr},
    ]
    if encoder_decay or encoder_no_decay:
        optimizer_grouped_parameters.append(
            {
                "params": encoder_decay,
                "weight_decay": args.weight_decay,
                "lr": args.encoder_lr,
            }
        )
        optimizer_grouped_parameters.append(
            {"params": encoder_no_decay, "weight_decay": 0.0, "lr": args.encoder_lr}
        )

    if global_rank == 0:
        n_main = sum(p.numel() for p in main_decay + main_no_decay)
        n_enc = sum(p.numel() for p in encoder_decay + encoder_no_decay)
        print(
            f"[Optimizer] main params: {n_main:,} (lr={args.lr}), "
            f"encoder params: {n_enc:,} (lr={args.encoder_lr})"
        )

    optimizer = optim.AdamW(optimizer_grouped_parameters, lr=args.lr)

    num_update_steps_per_epoch = len(train_loader) // args.grad_acc_steps
    max_train_steps = args.epochs * num_update_steps_per_epoch
    num_warmup_steps = int(max_train_steps * args.warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps, max_train_steps
    )

    # -----------------------------------------------------------------------
    # DeepSpeed Initialize
    # -----------------------------------------------------------------------
    with open(DEEPSPEED_STEP2_CONFIG, "r") as f:
        ds_config_dict = json.load(f)

    ds_config_dict["train_micro_batch_size_per_gpu"] = int(args.batch_size)
    ds_config_dict["gradient_accumulation_steps"] = int(args.grad_acc_steps)

    model_engine, optimizer, _, scheduler = deepspeed.initialize(
        args=args,
        model=model,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        config=ds_config_dict,
    )

    # -----------------------------------------------------------------------
    # E. Resume
    # -----------------------------------------------------------------------
    start_epoch = 0
    global_step = 0

    # -----------------------------------------------------------------------
    # F. Training Loop
    # -----------------------------------------------------------------------
    if global_rank == 0:
        print("Start Training with DeepSpeed...")

    for epoch in range(start_epoch, args.epochs):
        model_engine.train()
        train_sampler.set_epoch(epoch)

        if global_rank == 0:
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        else:
            progress_bar = train_loader

        for step, batch in enumerate(progress_bar):
            # 1. Data to GPU
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            prefix_lens = batch["prefix_lens"].to(device)

            batch_processed = batch_to_device(batch["batch_processed"], device)

            # [DeepSpeed Change 4] Forward & Backward

            outputs = model_engine(
                input_ids, attention_mask, batch_processed, prefix_lens, labels
            )
            # outputs = model_engine(input_ids, attention_mask, batch_processed, prefix_lens, labels)

            if isinstance(outputs, tuple):
                loss = outputs[0]
                loss_dict = outputs[1]
            else:
                loss = outputs
                loss_dict = {}

                # loss = loss / args.grad_acc_steps  <-- REMOVE

                # Backward
            model_engine.backward(loss)

            model_engine.step()

            global_step += 1

            # ============================================================

            # ============================================================

            loss_val = loss.detach()

            logit_val = loss_dict.get("logit_loss", torch.tensor(0.0, device=device))
            pos_val = loss_dict.get("position_loss", torch.tensor(0.0, device=device))
            angle_val = loss_dict.get("angle_loss", torch.tensor(0.0, device=device))
            size_val = loss_dict.get("size_loss", torch.tensor(0.0, device=device))

            if not torch.is_tensor(logit_val):
                logit_val = torch.tensor(float(logit_val), device=device)
            if not torch.is_tensor(pos_val):
                pos_val = torch.tensor(float(pos_val), device=device)
            if not torch.is_tensor(angle_val):
                angle_val = torch.tensor(float(angle_val), device=device)
            if not torch.is_tensor(size_val):
                size_val = torch.tensor(float(size_val), device=device)

            metrics_tensor = torch.stack(
                [loss_val, logit_val, pos_val, angle_val, size_val]
            )

            if step % 10 == 0:
                dist.all_reduce(metrics_tensor, op=dist.ReduceOp.AVG)

            avg_loss = metrics_tensor[0].item()
            avg_logit = metrics_tensor[1].item()
            avg_pos = metrics_tensor[2].item()
            avg_angle = metrics_tensor[3].item()
            avg_size = metrics_tensor[4].item()

            if global_rank == 0:
                current_lr = optimizer.param_groups[0]["lr"]
                enc_lr = (
                    optimizer.param_groups[2]["lr"]
                    if len(optimizer.param_groups) > 2
                    else 0.0
                )

                if step % 2 == 0:
                    writer.add_scalar("Train/Total_Loss", avg_loss, global_step)
                    writer.add_scalar("Train/LR", current_lr, global_step)
                    writer.add_scalar("Train/Encoder_LR", enc_lr, global_step)
                    writer.add_scalar("Train/logit_loss", avg_logit, global_step)
                    writer.add_scalar("Train/position_loss", avg_pos, global_step)
                    writer.add_scalar("Train/angle_loss", avg_angle, global_step)
                    writer.add_scalar("Train/size_loss", avg_size, global_step)

                progress_bar.set_postfix(
                    {
                        "Loss": f"{avg_loss:.3f}",
                        "L_logit": f"{avg_logit:.3f}",
                        "L_pos": f"{avg_pos:.3f}",
                        "L_angle": f"{avg_angle:.3f}",
                        "L_size": f"{avg_size:.3f}",
                        "lr": f"{current_lr:.6f}",
                    }
                )

                # [DeepSpeed Change 5] Checkpointing

                if global_step % args.save_steps == 0:

                    save_nuclear_checkpoint(
                        model_engine, args.output_dir, epoch, global_step
                    )

        if global_rank == 0 and (epoch + 1) % args.save_epochs == 0:

            save_nuclear_checkpoint(
                model_engine, args.output_dir, epoch + 1, global_step
            )

        dist.barrier()

    if global_rank == 0:
        writer.close()
        print("Training Done!")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
