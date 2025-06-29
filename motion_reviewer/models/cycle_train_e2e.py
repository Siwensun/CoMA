# @GonzaloMartinGarcia
# Training code for 'Fine-Tuning Image-Conditional Diffusion Models is Easier than You Think'.
# This training code is a modified version of the original text-to-image SD training code from the HuggingFace Inc. Team,
# https://github.com/huggingface/diffusers/blob/main/examples/text_to_image/train_text_to_image.py.
  
import argparse
import logging
import math
import os
import shutil

import accelerate
import datasets
import torch
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from packaging import version
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

import diffusers
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.utils import check_min_version, is_wandb_available
from diffusers.utils.import_utils import is_xformers_available
from diffusers.utils.torch_utils import is_compiled_module

from torch.optim.lr_scheduler import LambdaLR
from dataloaders.load import *
from util.noise import pyramid_noise_like, pyramid_noise_like_timestep
from util.loss import ScaleAndShiftInvariantLoss, AngularLoss, MSELoss
from util.unet_prep import replace_unet_conv_in
from util.lr_scheduler import IterExponential

import sys
from torch.nn import Conv2d, Parameter
import torch.nn.functional as F

def depth_scale_shift_normalization(depth):

    bsz = depth.shape[0]

    depth_ = depth[:,0,:,:].reshape(bsz,-1).cpu().numpy()
    min_value = torch.from_numpy(np.percentile(a=depth_,q=2,axis=1)).to(depth)[...,None,None,None]
    max_value = torch.from_numpy(np.percentile(a=depth_,q=98,axis=1)).to(depth)[...,None,None,None]

    normalized_depth = ((depth - min_value)/(max_value-min_value+1e-5) - 0.5) * 2
    normalized_depth = torch.clip(normalized_depth, -1., 1.)

    return normalized_depth

def resize_max_res_tensor(input_tensor, mode, recom_resolution=768):
    assert input_tensor.shape[1]==3
    original_H, original_W = input_tensor.shape[2:]
    downscale_factor = min(recom_resolution/original_H, recom_resolution/original_W)
    
    if mode == 'normal':
        resized_input_tensor = F.interpolate(input_tensor,
                                            scale_factor=downscale_factor,
                                            mode='nearest')
    else:
        resized_input_tensor = input_tensor

    if mode == 'depth':
        return resized_input_tensor / downscale_factor
    else:
        return resized_input_tensor

if is_wandb_available():
    import wandb

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.27.0.dev0")
logger = get_logger(__name__, log_level="INFO")

#############
# Arguments 
#############

def parse_args():
    parser = argparse.ArgumentParser(description="Training code for 'Fine-Tuning Image-Conditional Diffusion Models is Easier than You Think'.")
    # Our settings:
    parser.add_argument(
        "--x2rgb_modality",
        # choices=["rgb", "depth", "normals", "albedo", "diffuse", "roughness", "metallicity"],
        nargs='+',
        default=['normals'],
        required=True,
    )
    parser.add_argument(
        "--rgb2x_modality",
        # choices=["rgb", "depth", "normals", "albedo", "diffuse", "roughness", "metallicity"],
        nargs='+',
        default=['normals'],
        required=True,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["hypersim", "interiorverse", "matrixcity", "virtualkitti"],
        required=True,
    )
    parser.add_argument(
        "--rgb2x_condition",
        nargs='+',
        default=['rgb'],
        help='add conditions to the generation, default is rgb only, to add other condition, use format: --condition rgb cond_1 cond_2 ...'
    )
    parser.add_argument(
        "--x2rgb_condition",
        nargs='+',
        default=['rgb'],
        help='add conditions to the generation, default is rgb only, to add other condition, use format: --condition rgb cond_1 cond_2 ...'
    )
    parser.add_argument(
        "--mix_data",
        action="store_true",
        help="Mix data from different datasets."
    )
    parser.add_argument(
        "--lr_exp_warmup_steps",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--lr_total_iter_length",
        type=int,
        default=20000,
    )
    # Stable diffusion training settings
    parser.add_argument(
        "--x2rgb_pretrained_model_name_or_path",
        type=str,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--rgb2x_pretrained_model_name_or_path",
        type=str,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="training/model-finetuned",
        required=True,
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=None, 
        help="A seed for reproducible training."
    )
    parser.add_argument(
        "--train_batch_size", 
        type=int, 
        default=2, 
        help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--num_train_epochs", 
        type=int, 
        default=15,
    )
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
        required=True,
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=16,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=3e-5,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=1,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        choices=["tensorboard", "wandb"],
    )
    parser.add_argument(
        "--local_rank", 
        type=int, 
        default=-1,
        help="For distributed training: local_rank"
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=20000,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints are only suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--enable_xformers_memory_efficient_attention", 
        action="store_true", 
        help="Whether or not to use xformers."
    )
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="e2e-ft-diffusion",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
    )

    args = parser.parse_args()
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    return args

########################
# VAE Helper Functions
########################

# Apply VAE Encoder to image
def encode_image(vae, image):
    # h = vae.encode(image).latent_dist.mode()
    # latent = h
    h = vae.encoder(image)
    moments = vae.quant_conv(h)
    latent, _ = torch.chunk(moments, 2, dim=1)
    return latent

# Apply VAE Decoder to latent
def decode_image(vae, latent):
    z = vae.post_quant_conv(latent)
    image = vae.decoder(z)
    # image = vae.decoder(latent)
    return image

##########################
# MAIN Training Function
##########################

def main():
    args = parse_args()

    # Init accelerator and logger
    logging_dir = os.path.join(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # Set seed
    if args.seed is not None:
        set_seed(args.seed)

    # Save training arguments in a .txt file
    if accelerator.is_main_process:
        args_dict = vars(args)
        args_str = '\n'.join(f"{key}: {value}" for key, value in args_dict.items())
        args_path = os.path.join(args.output_dir, "arguments.txt")
        os.makedirs(args.output_dir, exist_ok=True)
        with open(args_path, 'w') as file:
            file.write(args_str)
    # Load model components
    noise_scheduler = DDPMScheduler.from_pretrained("zheng95z/rgb-to-x", subfolder="scheduler")
    tokenizer    = CLIPTokenizer.from_pretrained("zheng95z/rgb-to-x", subfolder="tokenizer", revision=args.revision)
    text_encoder = CLIPTextModel.from_pretrained("zheng95z/rgb-to-x", subfolder="text_encoder", revision=args.revision, variant=args.variant)
    vae          = AutoencoderKL.from_pretrained("zheng95z/rgb-to-x", subfolder="vae", revision=args.revision, variant=args.variant)
    x2rgb_unet         = UNet2DConditionModel.from_pretrained( args.x2rgb_pretrained_model_name_or_path, subfolder="unet", revision=None)
    rgb2x_unet         = UNet2DConditionModel.from_pretrained( args.rgb2x_pretrained_model_name_or_path, subfolder="unet", revision=None)
    
    # Adjust UNet input layers if necessary
    x2rgb_channel = 23 # 4 + 4 * 4 + 3
    if x2rgb_unet.config['in_channels'] != x2rgb_channel:
        replace_unet_conv_in(x2rgb_unet, x2rgb_channel)
        logger.info("x2rgb_Unet conv_in layer is replaced for condition-output input")
    else:
        logger.info("x2rgb_Unet conv_in layer is not replaced")
    
    rgb2x_channel = 4 + 4 * len(args.rgb2x_condition)
    if rgb2x_unet.config['in_channels'] != rgb2x_channel:
        replace_unet_conv_in(rgb2x_unet, rgb2x_channel)
        logger.info("rgb2x_Unet conv_in layer is replaced for condition-output input")
    else:
        logger.info("rgb2x_Unet conv_in layer is not replaced")


    # Freeze or set model components to training mode
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    x2rgb_unet.train()
    rgb2x_unet.train()

    # Use xformers for efficient attention
    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers
            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warn(
                    "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
                )
            x2rgb_unet.enable_xformers_memory_efficient_attention()
            rgb2x_unet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")

    # Diffusers model loading and saving functions 
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                for i, model in enumerate(models):
                    model.save_pretrained(os.path.join(output_dir, "unet_{}".format(i))) # 0 for x2rgb, 1 for rgb2x
                    # make sure to pop weight so that corresponding model is not saved again
                    weights.pop()
        def load_model_hook(models, input_dir):
            for _ in range(len(models)):
                # pop models so that they are not loaded again
                model = models.pop()
                # load diffusers style into model
                load_model = UNet2DConditionModel.from_pretrained(input_dir, subfolder="unet")
                model.register_to_config(**load_model.config)
                model.load_state_dict(load_model.state_dict())
                del load_model
        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    # Gradient checkpointing
    if args.gradient_checkpointing:
        x2rgb_unet.enable_gradient_checkpointing()
        rgb2x_unet.enable_gradient_checkpointing()

    # Optimizer
    x2rgb_optimizer_cls = torch.optim.AdamW
    x2rgb_optimizer = x2rgb_optimizer_cls(
        x2rgb_unet.parameters(),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    rgb2x_optimizer_cls = torch.optim.AdamW
    rgb2x_optimizer = rgb2x_optimizer_cls(
        rgb2x_unet.parameters(),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # Learning rate scheduler
    lr_func      = IterExponential(total_iter_length = args.lr_total_iter_length*accelerator.num_processes, final_ratio = 0.01, warmup_steps = args.lr_exp_warmup_steps*accelerator.num_processes)
    x2rgb_lr_scheduler = LambdaLR(optimizer=x2rgb_optimizer, lr_lambda=lr_func)
    rgb2x_lr_scheduler = LambdaLR(optimizer=rgb2x_optimizer, lr_lambda=lr_func)

    args.x2rgb_modality = [modality.lower() for modality in args.x2rgb_modality]
    args.rgb2x_modality = [modality.lower() for modality in args.rgb2x_modality]
    all_modality = args.x2rgb_modality + args.rgb2x_modality
    # Training datasets
    if args.dataset == 'hypersim':
        hypersim_root_dir = "data/hyper-sim"
        train_dataset_hypersim = Hypersim(root_dir=hypersim_root_dir, transform=True, modality=all_modality, caption=True)
        train_dataloader = torch.utils.data.DataLoader(train_dataset_hypersim, shuffle=True, batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers)
    elif args.dataset == 'interiorverse':
        interiorverse_root_dir = "data/interiorverse"
        train_dataset_interiorverse = Interiorverse(root_dir=interiorverse_root_dir, transform=True, modality=all_modality)
        train_dataloader = torch.utils.data.DataLoader(train_dataset_interiorverse, shuffle=True, batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers)
    elif args.dataset == 'matrixcity':
        matrixcity_root_dir = "data/MatrixCity"
        train_dataset_matrixcity = MatrixCity(root_dir=matrixcity_root_dir, transform=True, modality=all_modality)
        train_dataloader = torch.utils.data.DataLoader(train_dataset_matrixcity, shuffle=True, batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers)
    elif args.dataset == 'virtualkitti':
        virtualkitti_root_dir = "data/virtual_kitti_2"
        train_dataset_vkitti = VirtualKITTI2(root_dir=virtualkitti_root_dir, transform=True, modality=all_modality)
        train_dataloader = torch.utils.data.DataLoader(train_dataset_vkitti, shuffle=True, batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers)
    else:
        raise ValueError("This dataset is not deployed")
    
    # if args.mix_data == False:
    #     train_dataloader = train_dataloader_hypersim
    # else:
    #     interiorverse_root_dir = "data/interiorverse"
    #     train_dataset_interiorverse = Interiorverse(root_dir=interiorverse_root_dir, transform=True)
    #     train_dataloader_interiorverse = torch.utils.data.DataLoader(train_dataset_interiorverse, shuffle=True, batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers)
    #     train_dataloader = MixedDataLoader(train_dataloader_hypersim, train_dataloader_interiorverse, split1=9, split2=1)

    # Prepare everything with `accelerator` (Move to GPU)
    x2rgb_unet, x2rgb_optimizer, train_dataloader, x2rgb_lr_scheduler, = accelerator.prepare(
        x2rgb_unet, x2rgb_optimizer, train_dataloader, x2rgb_lr_scheduler
    )
    rgb2x_unet, rgb2x_optimizer, rgb2x_lr_scheduler = accelerator.prepare(
        rgb2x_unet, rgb2x_optimizer, rgb2x_lr_scheduler
    )

    # Mixed precision and weight dtype
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
        args.mixed_precision = accelerator.mixed_precision
        x2rgb_unet.to(dtype=weight_dtype)
        rgb2x_unet.to(dtype=weight_dtype)
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        args.mixed_precision = accelerator.mixed_precision
        x2rgb_unet.to(dtype=weight_dtype)
        rgb2x_unet.to(dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)    
    text_encoder.to(accelerator.device, dtype=weight_dtype)

    # Calculate number of training steps and epochs
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        # delete "condition", "modality" key from tracker_config
        tracker_config.pop("x2rgb_condition")
        tracker_config.pop("rgb2x_condition")
        tracker_config.pop("x2rgb_modality")
        tracker_config.pop("rgb2x_modality")
        accelerator.init_trackers(args.tracker_project_name, tracker_config)

    # Function for unwrapping if model was compiled with `torch.compile`.
    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    logger.info("***** Running training *****")
    # logger.info(f"  Num examples = {len(train_dataset_vkitti)+len(train_dataset_hypersim)}")
    # logger.info(f"  Num examples = {len(train_dataset_hypersim)}")
    if args.dataset == 'hypersim':
        logger.info(f"  Num examples = {len(train_dataset_hypersim)}")
    elif args.dataset == 'interiorverse':
        logger.info(f"  Num examples = {len(train_dataset_interiorverse)}")
    elif args.dataset == 'matrixcity':
        logger.info(f"  Num examples = {len(train_dataset_matrixcity)}")
    elif args.dataset == 'virtualkitti':
        logger.info(f"  Num examples = {len(train_dataset_vkitti)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")

    prompts = {
            "albedo": "Albedo (diffuse basecolor)",
            "normals": "Camera-space Normal",
            "roughness": "Roughness",
            "metallicity": "Metallicness",
            "irradiance": "Irradiance (diffuse lighting)",
        }
    logger.info(f"rgb2x_modalities to predict: {args.rgb2x_modality}")
    rgb2x_text_prompts = [prompts[modality] for modality in args.rgb2x_modality]
    logger.info(f"rgb2x_Text prompts: {rgb2x_text_prompts}")

    global_step = 0
    first_epoch = 0

    # Resume training from checkpoint
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None
        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:  
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            global_step = int(path.split("-")[1])

            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch
    else:
        initial_global_step = 0

    # Progress bar
    progress_bar = tqdm(
        range(0, args.max_train_steps), 
        initial=initial_global_step, 
        desc="Steps", 
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,) 

    # Init task specific losses
    ssi_loss           = ScaleAndShiftInvariantLoss()
    angular_loss_norm  = AngularLoss()
    mse_loss           = MSELoss()

    # Text encoding
    rgb2x_text_token    = tokenizer(rgb2x_text_prompts, padding="max_length", truncation=True, return_tensors="pt").input_ids
    rgb2x_text_token    = rgb2x_text_token.to(accelerator.device)
    rgb2x_text_encoding = text_encoder(rgb2x_text_token, return_dict=False)[0]
    rgb2x_text_encoding = rgb2x_text_encoding.to(accelerator.device)

    # Get noise scheduling parameters for later conversion from a parameterized prediction into latent.
    alpha_prod = noise_scheduler.alphas_cumprod.to(accelerator.device, dtype=weight_dtype)
    beta_prod  = 1 - alpha_prod
    scaling_factors = {
            "albedo": 0.17301377137652138,
            "normals": 0.17483895473058078,
            "roughness": 0.1680724853626448,
            "metallicity": 0.13135013390855135,
        }
    # Training Loop
    for epoch in range(first_epoch, args.num_train_epochs):
        logger.info(f"At Epoch {epoch}:")
        x2rgb_train_loss = 0.0
        rgb2x_train_loss = 0.0

        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(x2rgb_unet, rgb2x_unet):
                '''
                    First round e2e
                '''
                # Validity mask
                val_mask = batch["val_mask"].bool().to(device=accelerator.device)
                # x2rgb     
                x2rgb_text_token    = tokenizer(batch["caption"], padding="max_length", truncation=True, return_tensors="pt").input_ids
                x2rgb_text_token    = x2rgb_text_token.to(accelerator.device)
                x2rgb_text_encoding = text_encoder(x2rgb_text_token, return_dict=False)[0]
                x2rgb_text_encoding = x2rgb_text_encoding.to(accelerator.device)
                
                # Sample noisy latent
                x2rgb_noisy_latents = []
                for modality in args.x2rgb_modality:
                    if modality not in batch.keys():
                        raise ValueError(f"Modality {modality} not in batch.")
                    modality_latents = encode_image(vae, batch[modality].to(device=accelerator.device, dtype=weight_dtype)) * vae.config.scaling_factor
                    
                    x2rgb_timesteps = torch.ones((modality_latents.shape[0],), device=modality_latents.device) * (noise_scheduler.config.num_train_timesteps-1) # 999
                    x2rgb_timesteps = x2rgb_timesteps.long()

                    noise = pyramid_noise_like_timestep(modality_latents, x2rgb_timesteps) 
                    x2rgb_noisy_latents.append(noise_scheduler.add_noise(modality_latents, noise, x2rgb_timesteps))
                x2rgb_noisy_latents = torch.cat(x2rgb_noisy_latents, dim=0)

                height_latent, width_latent = x2rgb_noisy_latents.shape[-2:]
                x2rgb_all_conditions = {}
                for condition in args.x2rgb_condition:
                    if condition not in batch.keys():
                        # logger.info(f"Condition {condition} not in batch.")
                        x2rgb_all_conditions[condition] = None
                    else:
                        x2rgb_all_conditions[condition] = batch[condition]
                
                x2rgb_conditions = []
                for name, condition in x2rgb_all_conditions.items():
                    if condition is None:
                        image_latent = torch.zeros_like(
                                            x2rgb_noisy_latents,
                                        ).to(device=accelerator.device, dtype=weight_dtype)
                        if name == "irradiance":
                            image_latent = image_latent[:, 0:3]
                        x2rgb_conditions.append(image_latent)
                    else:
                        if name == "irradiance":
                            image_latent = F.interpolate(
                                                condition.to(device=accelerator.device, dtype=weight_dtype),
                                                size=(height_latent, width_latent),
                                                mode="bilinear",
                                                align_corners=False,
                                                antialias=True,
                                            )
                        else:
                            scaling_factor = scaling_factors[name]
                            image_latent = encode_image(vae, condition.to(device=accelerator.device, dtype=weight_dtype)) * scaling_factor
                        x2rgb_conditions.append(image_latent)
                
                # rgb2x
                rgb2x_conditions = []
                for condition in args.rgb2x_condition:
                    if condition not in batch.keys():
                        logger.info(f"rgb2x_Condition {condition} not in batch.")
                    else:
                        # Encode condition, usually rgb is the first condition
                        condition_latents = encode_image(vae, batch[condition].to(device=accelerator.device, dtype=weight_dtype))
                        condition_latents = condition_latents * vae.config.scaling_factor
                        rgb2x_conditions.append(condition_latents)

                # Set timesteps to the first denoising step
                rgb2x_timesteps = torch.ones((rgb2x_conditions[0].shape[0],), device=rgb2x_conditions[0].device) * (noise_scheduler.config.num_train_timesteps-1) # 999
                rgb2x_timesteps = rgb2x_timesteps.long()
                
                # Sample noisy latent
                rgb2x_noisy_latents = []
                for modality in args.rgb2x_modality:
                    if modality not in batch.keys():
                        raise ValueError(f"rgb2x_Modality {modality} not in batch.")
                    modality_latents = encode_image(vae, batch[modality].to(device=accelerator.device, dtype=weight_dtype)) * vae.config.scaling_factor
                    noise = pyramid_noise_like_timestep(modality_latents, rgb2x_timesteps) 
                    rgb2x_noisy_latents.append(noise_scheduler.add_noise(modality_latents, noise, rgb2x_timesteps))
                rgb2x_noisy_latents = torch.cat(rgb2x_noisy_latents, dim=0)


                # Generate UNet prediction
                # duplicate text embeddings for each generation per prompt, using mps friendly method
                x2rgb_batch_text_embed = x2rgb_text_encoding
                x2rgb_conditions = [condition.repeat((len(args.x2rgb_modality), 1, 1, 1)) for condition in x2rgb_conditions]
                x2rgb_timesteps = x2rgb_timesteps.repeat(len(args.x2rgb_modality))

                rgb2x_batch_text_embed = torch.repeat_interleave(rgb2x_text_encoding, repeats=len(batch["rgb"]), dim=0)
                rgb2x_conditions = [condition.repeat((len(args.rgb2x_modality), 1, 1, 1)) for condition in rgb2x_conditions]
                rgb2x_timesteps = rgb2x_timesteps.repeat(len(args.rgb2x_modality))


                x2rgb_conditions.insert(0, x2rgb_noisy_latents)
                rgb2x_conditions.insert(0, rgb2x_noisy_latents)
                
                x2rgb_unet_input = (
                    torch.cat(x2rgb_conditions, dim=1).to(accelerator.device)
                )   
                rgb2x_unet_input = (
                    torch.cat(rgb2x_conditions, dim=1).to(accelerator.device)
                )

                x2rgb_model_pred = x2rgb_unet(x2rgb_unet_input, x2rgb_timesteps, x2rgb_batch_text_embed, return_dict=False)[0]
                rgb2x_model_pred = rgb2x_unet(rgb2x_unet_input, rgb2x_timesteps, rgb2x_batch_text_embed, return_dict=False)[0]
                # End-to-end fine-tuning 
                rgb2x_loss = torch.tensor(0.0, device=accelerator.device, requires_grad=True)
                x2rgb_loss = torch.tensor(0.0, device=accelerator.device, requires_grad=True)

                # Convert parameterized prediction into latent prediction.
                # Code is based on the DDIM code from diffusers,
                # https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_ddim.py.
                x2rgb_alpha_prod_t = alpha_prod[x2rgb_timesteps].view(-1, 1, 1, 1)
                x2rgb_beta_prod_t  =  beta_prod[x2rgb_timesteps].view(-1, 1, 1, 1)
                if noise_scheduler.config.prediction_type == "v_prediction":
                    x2rgb_current_latent_estimate = (x2rgb_alpha_prod_t**0.5) * x2rgb_noisy_latents - (x2rgb_beta_prod_t**0.5) * x2rgb_model_pred
                elif noise_scheduler.config.prediction_type == "epsilon":
                    x2rgb_current_latent_estimate = (x2rgb_noisy_latents - x2rgb_beta_prod_t ** (0.5) * x2rgb_model_pred) / x2rgb_alpha_prod_t ** (0.5)
                elif noise_scheduler.config.prediction_type == "sample":
                    x2rgb_current_latent_estimate = x2rgb_model_pred
                else:
                    raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")
                
                rgb2x_alpha_prod_t = alpha_prod[rgb2x_timesteps].view(-1, 1, 1, 1)
                rgb2x_beta_prod_t  =  beta_prod[rgb2x_timesteps].view(-1, 1, 1, 1)
                if noise_scheduler.config.prediction_type == "v_prediction":
                    rgb2x_current_latent_estimate = (rgb2x_alpha_prod_t**0.5) * rgb2x_noisy_latents - (rgb2x_beta_prod_t**0.5) * rgb2x_model_pred
                elif noise_scheduler.config.prediction_type == "epsilon":
                    rgb2x_current_latent_estimate = (rgb2x_noisy_latents - rgb2x_beta_prod_t ** (0.5) * rgb2x_model_pred) / rgb2x_alpha_prod_t ** (0.5)
                elif noise_scheduler.config.prediction_type == "sample":
                    rgb2x_current_latent_estimate = rgb2x_model_pred
                else:
                    raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")

                # clip and threshold prediction (only here for completeness, not used by SD2 or our models with v_prediction)
                if noise_scheduler.config.thresholding:
                    pred_original_sample = noise_scheduler._threshold_sample(pred_original_sample)
                elif noise_scheduler.config.clip_sample:
                    pred_original_sample = pred_original_sample.clamp(
                        -noise_scheduler.config.clip_sample_range, noise_scheduler.config.clip_sample_range
                    )
                
                # Decode latent prediction
                x2rgb_current_latent_estimate = x2rgb_current_latent_estimate / vae.config.scaling_factor
                x2rgb_all_current_estimates = decode_image(vae, x2rgb_current_latent_estimate)
                rgb2x_current_latent_estimate = rgb2x_current_latent_estimate / vae.config.scaling_factor
                rgb2x_all_current_estimates = decode_image(vae, rgb2x_current_latent_estimate)

                # Post-process predicted images and retrieve ground truth
                bs = batch["rgb"].shape[0]
                x2rgb_ground_truths, x2rgb_current_estimates = [], []
                rgb2x_ground_truths, rgb2x_current_estimates = [], []
                for i, modality in enumerate(args.x2rgb_modality):
                    x2rgb_current_estimate = x2rgb_all_current_estimates[i * bs : (i + 1) * bs]
                    if modality == "depth":
                        x2rgb_current_estimate = x2rgb_current_estimate.mean(dim=1, keepdim=True) 
                        x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1) 
                        x2rgb_current_estimates.append(x2rgb_current_estimate)
                        x2rgb_ground_truths.append(batch["metric"].to(device=accelerator.device, dtype=weight_dtype))
                    elif modality == "normals":
                        x2rgb_norm = torch.norm(x2rgb_current_estimate, p=2, dim=1, keepdim=True) + 1e-5
                        x2rgb_current_estimate = x2rgb_current_estimate / x2rgb_norm
                        x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1)
                        x2rgb_current_estimates.append(x2rgb_current_estimate)
                        x2rgb_ground_truths.append(batch["normals"].to(device=accelerator.device, dtype=weight_dtype))
                    elif modality == "albedo":
                        x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1)
                        x2rgb_current_estimates.append(x2rgb_current_estimate)
                        x2rgb_ground_truths.append(batch["albedo"].to(device=accelerator.device, dtype=weight_dtype))
                    elif modality == "diffuse":
                        x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1)
                        x2rgb_current_estimates.append(x2rgb_current_estimate)
                        x2rgb_ground_truths.append(batch["diffuse"].to(device=accelerator.device, dtype=weight_dtype))
                    elif modality == "roughness":
                        x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1)
                        x2rgb_current_estimates.append(x2rgb_current_estimate)
                        x2rgb_ground_truths.append(batch["roughness"].to(device=accelerator.device, dtype=weight_dtype))
                    elif modality == "metallicity":
                        x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1)
                        x2rgb_current_estimates.append(x2rgb_current_estimate)
                        x2rgb_ground_truths.append(batch["metallicity"].to(device=accelerator.device, dtype=weight_dtype))
                    elif modality == "rgb":
                        x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1)
                        x2rgb_current_estimates.append(x2rgb_current_estimate)
                        x2rgb_ground_truths.append(batch["rgb"].to(device=accelerator.device, dtype=weight_dtype))
                    else:
                        raise ValueError(f"Unknown modality {modality}")
                
                for i, modality in enumerate(args.rgb2x_modality):
                    rgb2x_current_estimate = rgb2x_all_current_estimates[i * bs : (i + 1) * bs]
                    if modality == "depth":
                        rgb2x_current_estimate = rgb2x_current_estimate.mean(dim=1, keepdim=True)
                        rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                        rgb2x_current_estimates.append(rgb2x_current_estimate)
                        rgb2x_ground_truths.append(batch["metric"].to(device=accelerator.device, dtype=weight_dtype))
                    elif modality == "normals":
                        rgb2x_norm = torch.norm(rgb2x_current_estimate, p=2, dim=1, keepdim=True) + 1e-5
                        rgb2x_current_estimate = rgb2x_current_estimate / rgb2x_norm
                        rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                        rgb2x_current_estimates.append(rgb2x_current_estimate)
                        rgb2x_ground_truths.append(batch["normals"].to(device=accelerator.device, dtype=weight_dtype))
                    elif modality == "albedo":
                        rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                        rgb2x_current_estimates.append(rgb2x_current_estimate)
                        rgb2x_ground_truths.append(batch["albedo"].to(device=accelerator.device, dtype=weight_dtype))
                    elif modality == "diffuse":
                        rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                        rgb2x_current_estimates.append(rgb2x_current_estimate)
                        rgb2x_ground_truths.append(batch["diffuse"].to(device=accelerator.device, dtype=weight_dtype))
                    elif modality == "roughness":
                        rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                        rgb2x_current_estimates.append(rgb2x_current_estimate)
                        rgb2x_ground_truths.append(batch["roughness"].to(device=accelerator.device, dtype=weight_dtype))
                    elif modality == "metallicity":
                        rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                        rgb2x_current_estimates.append(rgb2x_current_estimate)
                        rgb2x_ground_truths.append(batch["metallicity"].to(device=accelerator.device, dtype=weight_dtype))
                    elif modality == "rgb":
                        rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                        rgb2x_current_estimates.append(rgb2x_current_estimate)
                        rgb2x_ground_truths.append(batch["rgb"].to(device=accelerator.device, dtype=weight_dtype))
                    else:
                        raise ValueError(f"Unknown modality {modality}")

                # Compute task-specific loss   
                x2rgb_estimation_loss = 0
                for modality, current_estimate, ground_truth in zip(args.x2rgb_modality, x2rgb_current_estimates, x2rgb_ground_truths):
                    if modality == "depth":         
                        estimation_loss_ssi = ssi_loss(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_ssi).any():
                            x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_ssi
                    elif modality == "normals":
                        estimation_loss_ang_norm = angular_loss_norm(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_ang_norm).any():
                            x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_ang_norm
                    elif modality == "albedo":
                        estimation_loss_mse = mse_loss(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_mse).any():
                            x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_mse
                    elif modality == "diffuse":
                        estimation_loss_mse = mse_loss(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_mse).any():
                            x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_mse
                    elif modality == "roughness":
                        estimation_loss_ang_norm = angular_loss_norm(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_ang_norm).any():
                            x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_ang_norm 
                    elif modality == "metallicity":
                        estimation_loss_ang_norm = angular_loss_norm(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_ang_norm).any():
                            x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_ang_norm 
                    elif modality == "rgb":
                        estimation_loss_mse = mse_loss(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_mse).any():
                            x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_mse
                    else:
                        raise ValueError(f"Unknown modality {modality}")
                x2rgb_loss = x2rgb_loss + x2rgb_estimation_loss
                
                rgb2x_estimation_loss = 0
                for modality, current_estimate, ground_truth in zip(args.rgb2x_modality, rgb2x_current_estimates, rgb2x_ground_truths):
                    if modality == "depth":         
                        estimation_loss_ssi = ssi_loss(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_ssi).any():
                            rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_ssi
                    elif modality == "normals":
                        estimation_loss_ang_norm = angular_loss_norm(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_ang_norm).any():
                            rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_ang_norm
                    elif modality == "albedo":
                        estimation_loss_mse = mse_loss(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_mse).any():
                            rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_mse
                    elif modality == "diffuse":
                        estimation_loss_mse = mse_loss(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_mse).any():
                            rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_mse
                    elif modality == "roughness":
                        estimation_loss_ang_norm = angular_loss_norm(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_ang_norm).any():
                            rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_ang_norm 
                    elif modality == "metallicity":
                        estimation_loss_ang_norm = angular_loss_norm(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_ang_norm).any():
                            rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_ang_norm 
                    elif modality == "rgb":
                        estimation_loss_mse = mse_loss(current_estimate, ground_truth, val_mask)
                        if not torch.isnan(estimation_loss_mse).any():
                            rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_mse
                    else:
                        raise ValueError(f"Unknown modality {modality}")
                    
                rgb2x_loss = rgb2x_loss + rgb2x_estimation_loss
                    
                # Gather the losses across all processes for logging (if we use distributed training).
                rgb2x_avg_loss = accelerator.gather(rgb2x_loss.repeat(args.train_batch_size)).mean()
                rgb2x_train_loss += rgb2x_avg_loss.item() / args.gradient_accumulation_steps

                x2rgb_avg_loss = accelerator.gather(x2rgb_loss.repeat(args.train_batch_size)).mean()
                x2rgb_train_loss += x2rgb_avg_loss.item() / args.gradient_accumulation_steps

                # Backpropagate
                accelerator.backward(rgb2x_loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(rgb2x_unet.parameters(), args.max_grad_norm)
                rgb2x_optimizer.step()
                rgb2x_lr_scheduler.step()
                rgb2x_optimizer.zero_grad()

                accelerator.backward(x2rgb_loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(x2rgb_unet.parameters(), args.max_grad_norm)
                x2rgb_optimizer.step()
                x2rgb_lr_scheduler.step()
                x2rgb_optimizer.zero_grad()

                '''
                    Second round cycle e2e
                '''
                # rgb2x
                rgb2x_conditions = []
                for condition in args.rgb2x_condition:
                    if condition not in batch.keys():
                        logger.info(f"rgb2x_Condition {condition} not in batch.")
                    else:
                        # Encode condition, usually rgb is the first condition
                        condition_latents = encode_image(vae, x2rgb_all_current_estimates.to(device=accelerator.device, dtype=weight_dtype))
                        condition_latents = condition_latents * vae.config.scaling_factor
                        rgb2x_conditions.append(condition_latents)
                
                # x2rgb     
                x2rgb_all_conditions = {}
                bs = batch["rgb"].shape[0]
                for i, condition in enumerate(args.x2rgb_condition):
                    if condition not in batch.keys():
                        # logger.info(f"Condition {condition} not in batch.")
                        x2rgb_all_conditions[condition] = None
                    else:
                        x2rgb_all_conditions[condition] = rgb2x_all_current_estimates[i * bs : (i + 1) * bs]
                
                x2rgb_conditions = []
                for name, condition in x2rgb_all_conditions.items():
                    if condition is None:
                        image_latent = torch.zeros_like(
                                            x2rgb_noisy_latents,
                                        ).to(device=accelerator.device, dtype=weight_dtype)
                        if name == "irradiance":
                            image_latent = image_latent[:, 0:3]
                        x2rgb_conditions.append(image_latent)
                    else:
                        if name == "irradiance":
                            image_latent = F.interpolate(
                                                condition.to(device=accelerator.device, dtype=weight_dtype),
                                                size=(height_latent, width_latent),
                                                mode="bilinear",
                                                align_corners=False,
                                                antialias=True,
                                            )
                        else:
                            scaling_factor = scaling_factors[name]
                            image_latent = encode_image(vae, condition.to(device=accelerator.device, dtype=weight_dtype)) * scaling_factor
                        x2rgb_conditions.append(image_latent)
                
                x2rgb_batch_text_embed = x2rgb_text_encoding
                x2rgb_conditions = [condition.repeat((len(args.x2rgb_modality), 1, 1, 1)) for condition in x2rgb_conditions]
                # x2rgb_timesteps = x2rgb_timesteps.repeat(len(args.x2rgb_modality))

                rgb2x_batch_text_embed = torch.repeat_interleave(rgb2x_text_encoding, repeats=len(batch["rgb"]), dim=0)
                rgb2x_conditions = [condition.repeat((len(args.rgb2x_modality), 1, 1, 1)) for condition in rgb2x_conditions]
                # rgb2x_timesteps = rgb2x_timesteps.repeat(len(args.rgb2x_modality))


                x2rgb_conditions.insert(0, x2rgb_noisy_latents)
                rgb2x_conditions.insert(0, rgb2x_noisy_latents)
                
                x2rgb_unet_input = (
                    torch.cat(x2rgb_conditions, dim=1).to(accelerator.device)
                )   
                rgb2x_unet_input = (
                    torch.cat(rgb2x_conditions, dim=1).to(accelerator.device)
                )

                x2rgb_model_pred = x2rgb_unet(x2rgb_unet_input.detach(), x2rgb_timesteps.detach(), x2rgb_batch_text_embed.detach(), return_dict=False)[0]
                rgb2x_model_pred = rgb2x_unet(rgb2x_unet_input.detach(), rgb2x_timesteps.detach(), rgb2x_batch_text_embed.detach(), return_dict=False)[0]

                if val_mask.any():
                    x2rgb_alpha_prod_t = alpha_prod[x2rgb_timesteps].view(-1, 1, 1, 1)
                    x2rgb_beta_prod_t  =  beta_prod[x2rgb_timesteps].view(-1, 1, 1, 1)
                    if noise_scheduler.config.prediction_type == "v_prediction":
                        x2rgb_current_latent_estimate = (x2rgb_alpha_prod_t**0.5) * x2rgb_noisy_latents - (x2rgb_beta_prod_t**0.5) * x2rgb_model_pred
                    elif noise_scheduler.config.prediction_type == "epsilon":
                        x2rgb_current_latent_estimate = (x2rgb_noisy_latents - x2rgb_beta_prod_t ** (0.5) * x2rgb_model_pred) / x2rgb_alpha_prod_t ** (0.5)
                    elif noise_scheduler.config.prediction_type == "sample":
                        x2rgb_current_latent_estimate = x2rgb_model_pred
                    else:
                        raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")
                    
                    rgb2x_alpha_prod_t = alpha_prod[rgb2x_timesteps].view(-1, 1, 1, 1)
                    rgb2x_beta_prod_t  =  beta_prod[rgb2x_timesteps].view(-1, 1, 1, 1)
                    if noise_scheduler.config.prediction_type == "v_prediction":
                        rgb2x_current_latent_estimate = (rgb2x_alpha_prod_t**0.5) * rgb2x_noisy_latents - (rgb2x_beta_prod_t**0.5) * rgb2x_model_pred
                    elif noise_scheduler.config.prediction_type == "epsilon":
                        rgb2x_current_latent_estimate = (rgb2x_noisy_latents - rgb2x_beta_prod_t ** (0.5) * rgb2x_model_pred) / rgb2x_alpha_prod_t ** (0.5)
                    elif noise_scheduler.config.prediction_type == "sample":
                        rgb2x_current_latent_estimate = rgb2x_model_pred
                    else:
                        raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")

                    # clip and threshold prediction (only here for completeness, not used by SD2 or our models with v_prediction)
                    if noise_scheduler.config.thresholding:
                        pred_original_sample = noise_scheduler._threshold_sample(pred_original_sample)
                    elif noise_scheduler.config.clip_sample:
                        pred_original_sample = pred_original_sample.clamp(
                            -noise_scheduler.config.clip_sample_range, noise_scheduler.config.clip_sample_range
                        )
                    
                    # Decode latent prediction
                    x2rgb_current_latent_estimate = x2rgb_current_latent_estimate / vae.config.scaling_factor
                    x2rgb_all_current_estimates = decode_image(vae, x2rgb_current_latent_estimate)
                    rgb2x_current_latent_estimate = rgb2x_current_latent_estimate / vae.config.scaling_factor
                    rgb2x_all_current_estimates = decode_image(vae, rgb2x_current_latent_estimate)

                    # End-to-end fine-tuning 
                    rgb2x_loss = torch.tensor(0.0, device=accelerator.device, requires_grad=True)
                    x2rgb_loss = torch.tensor(0.0, device=accelerator.device, requires_grad=True)

                    # Post-process predicted images and retrieve ground truth
                    bs = batch["rgb"].shape[0]
                    x2rgb_ground_truths, x2rgb_current_estimates = [], []
                    rgb2x_ground_truths, rgb2x_current_estimates = [], []
                    for i, modality in enumerate(args.x2rgb_modality):
                        x2rgb_current_estimate = x2rgb_all_current_estimates[i * bs : (i + 1) * bs]
                        if modality == "depth":
                            x2rgb_current_estimate = x2rgb_current_estimate.mean(dim=1, keepdim=True) 
                            x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1) 
                            x2rgb_current_estimates.append(x2rgb_current_estimate)
                            x2rgb_ground_truths.append(batch["metric"].to(device=accelerator.device, dtype=weight_dtype))
                        elif modality == "normals":
                            x2rgb_norm = torch.norm(x2rgb_current_estimate, p=2, dim=1, keepdim=True) + 1e-5
                            x2rgb_current_estimate = x2rgb_current_estimate / x2rgb_norm
                            x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1)
                            x2rgb_current_estimates.append(x2rgb_current_estimate)
                            x2rgb_ground_truths.append(batch["normals"].to(device=accelerator.device, dtype=weight_dtype))
                        elif modality == "albedo":
                            x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1)
                            x2rgb_current_estimates.append(x2rgb_current_estimate)
                            x2rgb_ground_truths.append(batch["albedo"].to(device=accelerator.device, dtype=weight_dtype))
                        elif modality == "diffuse":
                            x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1)
                            x2rgb_current_estimates.append(x2rgb_current_estimate)
                            x2rgb_ground_truths.append(batch["diffuse"].to(device=accelerator.device, dtype=weight_dtype))
                        elif modality == "roughness":
                            x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1)
                            x2rgb_current_estimates.append(x2rgb_current_estimate)
                            x2rgb_ground_truths.append(batch["roughness"].to(device=accelerator.device, dtype=weight_dtype))
                        elif modality == "metallicity":
                            x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1)
                            x2rgb_current_estimates.append(x2rgb_current_estimate)
                            x2rgb_ground_truths.append(batch["metallicity"].to(device=accelerator.device, dtype=weight_dtype))
                        elif modality == "rgb":
                            x2rgb_current_estimate = torch.clamp(x2rgb_current_estimate,-1,1)
                            x2rgb_current_estimates.append(x2rgb_current_estimate)
                            x2rgb_ground_truths.append(batch["rgb"].to(device=accelerator.device, dtype=weight_dtype))
                        else:
                            raise ValueError(f"Unknown modality {modality}")
                    
                    for i, modality in enumerate(args.rgb2x_modality):
                        rgb2x_current_estimate = rgb2x_all_current_estimates[i * bs : (i + 1) * bs]
                        if modality == "depth":
                            rgb2x_current_estimate = rgb2x_current_estimate.mean(dim=1, keepdim=True)
                            rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                            rgb2x_current_estimates.append(rgb2x_current_estimate)
                            rgb2x_ground_truths.append(batch["metric"].to(device=accelerator.device, dtype=weight_dtype))
                        elif modality == "normals":
                            rgb2x_norm = torch.norm(rgb2x_current_estimate, p=2, dim=1, keepdim=True) + 1e-5
                            rgb2x_current_estimate = rgb2x_current_estimate / rgb2x_norm
                            rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                            rgb2x_current_estimates.append(rgb2x_current_estimate)
                            rgb2x_ground_truths.append(batch["normals"].to(device=accelerator.device, dtype=weight_dtype))
                        elif modality == "albedo":
                            rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                            rgb2x_current_estimates.append(rgb2x_current_estimate)
                            rgb2x_ground_truths.append(batch["albedo"].to(device=accelerator.device, dtype=weight_dtype))
                        elif modality == "diffuse":
                            rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                            rgb2x_current_estimates.append(rgb2x_current_estimate)
                            rgb2x_ground_truths.append(batch["diffuse"].to(device=accelerator.device, dtype=weight_dtype))
                        elif modality == "roughness":
                            rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                            rgb2x_current_estimates.append(rgb2x_current_estimate)
                            rgb2x_ground_truths.append(batch["roughness"].to(device=accelerator.device, dtype=weight_dtype))
                        elif modality == "metallicity":
                            rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                            rgb2x_current_estimates.append(rgb2x_current_estimate)
                            rgb2x_ground_truths.append(batch["metallicity"].to(device=accelerator.device, dtype=weight_dtype))
                        elif modality == "rgb":
                            rgb2x_current_estimate = torch.clamp(rgb2x_current_estimate,-1,1)
                            rgb2x_current_estimates.append(rgb2x_current_estimate)
                            rgb2x_ground_truths.append(batch["rgb"].to(device=accelerator.device, dtype=weight_dtype))
                        else:
                            raise ValueError(f"Unknown modality {modality}")

                    # Compute task-specific loss   
                    x2rgb_estimation_loss = 0
                    for modality, current_estimate, ground_truth in zip(args.x2rgb_modality, x2rgb_current_estimates, x2rgb_ground_truths):
                        if modality == "depth":         
                            estimation_loss_ssi = ssi_loss(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_ssi).any():
                                x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_ssi
                        elif modality == "normals":
                            estimation_loss_ang_norm = angular_loss_norm(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_ang_norm).any():
                                x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_ang_norm
                        elif modality == "albedo":
                            estimation_loss_mse = mse_loss(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_mse).any():
                                x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_mse
                        elif modality == "diffuse":
                            estimation_loss_mse = mse_loss(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_mse).any():
                                x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_mse
                        elif modality == "roughness":
                            estimation_loss_ang_norm = angular_loss_norm(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_ang_norm).any():
                                x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_ang_norm 
                        elif modality == "metallicity":
                            estimation_loss_ang_norm = angular_loss_norm(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_ang_norm).any():
                                x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_ang_norm 
                        elif modality == "rgb":
                            estimation_loss_mse = mse_loss(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_mse).any():
                                x2rgb_estimation_loss = x2rgb_estimation_loss + estimation_loss_mse
                        else:
                            raise ValueError(f"Unknown modality {modality}")
                    x2rgb_loss = x2rgb_loss + x2rgb_estimation_loss
                    
                    rgb2x_estimation_loss = 0
                    for modality, current_estimate, ground_truth in zip(args.rgb2x_modality, rgb2x_current_estimates, rgb2x_ground_truths):
                        if modality == "depth":         
                            estimation_loss_ssi = ssi_loss(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_ssi).any():
                                rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_ssi
                        elif modality == "normals":
                            estimation_loss_ang_norm = angular_loss_norm(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_ang_norm).any():
                                rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_ang_norm
                        elif modality == "albedo":
                            estimation_loss_mse = mse_loss(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_mse).any():
                                rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_mse
                        elif modality == "diffuse":
                            estimation_loss_mse = mse_loss(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_mse).any():
                                rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_mse
                        elif modality == "roughness":
                            estimation_loss_ang_norm = angular_loss_norm(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_ang_norm).any():
                                rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_ang_norm 
                        elif modality == "metallicity":
                            estimation_loss_ang_norm = angular_loss_norm(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_ang_norm).any():
                                rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_ang_norm 
                        elif modality == "rgb":
                            estimation_loss_mse = mse_loss(current_estimate, ground_truth, val_mask)
                            if not torch.isnan(estimation_loss_mse).any():
                                rgb2x_estimation_loss = rgb2x_estimation_loss + estimation_loss_mse
                        else:
                            raise ValueError(f"Unknown modality {modality}")
                    rgb2x_loss = rgb2x_loss + rgb2x_estimation_loss
                    
                # Gather the losses across all processes for logging (if we use distributed training).
                rgb2x_avg_loss = accelerator.gather(rgb2x_loss.repeat(args.train_batch_size)).mean()
                rgb2x_train_loss += rgb2x_avg_loss.item() / args.gradient_accumulation_steps

                x2rgb_avg_loss = accelerator.gather(x2rgb_loss.repeat(args.train_batch_size)).mean()
                x2rgb_train_loss += x2rgb_avg_loss.item() / args.gradient_accumulation_steps

                # Backpropagate
                accelerator.backward(rgb2x_loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(rgb2x_unet.parameters(), args.max_grad_norm)
                rgb2x_optimizer.step()
                rgb2x_lr_scheduler.step()
                rgb2x_optimizer.zero_grad()

                accelerator.backward(x2rgb_loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(x2rgb_unet.parameters(), args.max_grad_norm)
                x2rgb_optimizer.step()
                x2rgb_lr_scheduler.step()
                x2rgb_optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"rgb2x_train_loss": rgb2x_train_loss}, step=global_step)
                accelerator.log({"rgb2x_lr": rgb2x_lr_scheduler.get_last_lr()[0]}, step=global_step)
                rgb2x_train_loss = 0.0

                accelerator.log({"x2rgb_train_loss": x2rgb_train_loss}, step=global_step)
                accelerator.log({"x2rgb_lr": x2rgb_lr_scheduler.get_last_lr()[0]}, step=global_step)
                x2rgb_train_loss = 0.0

                # Save model checkpoint 
                if global_step % args.checkpointing_steps == 0:
                    logger.info(f"Entered Saving Code at global step {global_step} checkpointing_steps {args.checkpointing_steps}")
                    if accelerator.is_main_process:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(args.output_dir)
                            checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))
                            # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                removing_checkpoints = checkpoints[0:num_to_remove]
                                logger.info(
                                    f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                )
                                logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")
                                for removing_checkpoint in removing_checkpoints:
                                    removing_checkpoint = os.path.join(args.output_dir, removing_checkpoint)
                                    shutil.rmtree(removing_checkpoint)
                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        # print(accelerator._models)
                        # accelerator1 = Accelerator()
                        # accelerator1.register_save_state_pre_hook(save_model_hook)
                        # accelerator1.register_load_state_pre_hook(load_model_hook)
                        # accelerator1.register_for_checkpointing(x2rgb_unet, x2rgb_optimizer, x2rgb_lr_scheduler)
                        # accelerator1.save_state(os.path.join(save_path, "x2rgb"))

                        # accelerator2 = Accelerator()
                        # accelerator2.register_for_checkpointing(rgb2x_unet, rgb2x_optimizer, rgb2x_lr_scheduler)
                        # accelerator2.save_state(os.path.join(save_path, "rgb2x"))

                        # x2rgb_unet.save_state(os.path.join(save_path, "x2rgb"))
                        # x2rgb_optimizer.save_state(os.path.join(save_path, "x2rgb"))
                        # x2rgb_lr_scheduler.save_state(os.path.join(save_path, "x2rgb"))
                        # rgb2x_unet.save_state(os.path.join(save_path, "rgb2x"))
                        # rgb2x_optimizer.save_state(os.path.join(save_path, "rgb2x"))
                        # rgb2x_lr_scheduler.save_state(os.path.join(save_path, "rgb2x"))

                        logger.info(f"Saved state to {save_path}")

            # Log loss and learning rate for progress bar
            logs = {"rgb2x_step_loss": rgb2x_loss.detach().item(), "rgb2x_lr": rgb2x_lr_scheduler.get_last_lr()[0], "x2rgb_step_loss": x2rgb_loss.detach().item(), "x2rgb_lr": x2rgb_lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)

            # Break training
            if global_step >= args.max_train_steps:
                break     
    
    # Create SD pipeline using the trained modules and save it.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        rgb2x_unet = unwrap_model(rgb2x_unet)
        x2rgb_unet = unwrap_model(x2rgb_unet)
        x2rgb_scheduler = DDPMScheduler.from_pretrained(
            args.x2rgb_pretrained_model_name_or_path, 
            subfolder="scheduler", 
            timestep_spacing="trailing", # set scheduler timestep spacing to trailing for later inference.
            revision=args.revision, 
            variant=args.variant
        )
        rgb2x_scheduler = DDPMScheduler.from_pretrained(
            args.rgb2x_pretrained_model_name_or_path, 
            subfolder="scheduler", 
            timestep_spacing="trailing", # set scheduler timestep spacing to trailing for later inference.
            revision=args.revision, 
            variant=args.variant
        )
        x2rgb_pipeline = StableDiffusionPipeline.from_pretrained(
            args.x2rgb_pretrained_model_name_or_path,
            text_encoder=text_encoder,
            vae=vae,
            unet=x2rgb_unet,
            scheduler=x2rgb_scheduler,
            revision=args.revision,
            variant=args.variant,
        )
        rgb2x_pipeline = StableDiffusionPipeline.from_pretrained(
            args.rgb2x_pretrained_model_name_or_path,
            text_encoder=text_encoder,
            vae=vae,
            unet=rgb2x_unet,
            scheduler=rgb2x_scheduler,
            revision=args.revision,
            variant=args.variant,
        )
        logger.info(f"Saving pipeline to {args.output_dir}")
        x2rgb_pipeline.save_pretrained(args.output_dir + "/x2rgb")
        rgb2x_pipeline.save_pretrained(args.output_dir + "/rgb2x")
    
    logger.info(f"Finished training.")

    accelerator.end_training()

if __name__ == "__main__":
    main()