
import argparse
import os
import random
import clip
import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.transforms.functional import normalize
import ipdb
import copy


from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers import AutoModel, AutoTokenizer


from transformers import BertTokenizer
import json
import torch.nn.functional as F
import tqdm
from torch import nn
import re

from torch.cuda.amp import autocast, GradScaler
import torch.optim as optim
import itertools
import math
import gc



import time
import torchvision.transforms as T

from internvl.configuration_internvl_chat import InternVLChatConfig
from internvl.conversation import get_conv_template
from internvl.get_input_ids import get_single_turn_input_ids



MAX_LENGTH = 8192
IGNORE_INDEX = -100
DEFAULT_RANDOM_SEED = 2023
device = "cuda" if torch.cuda.is_available() else "cpu"
# scaler = GradScaler()


def set_random_seed(seed: int = 42):
    """
    Set the random seed for reproducibility across Python, NumPy, and PyTorch.

    Args:
        seed (int): The seed value to use for random number generation.

    Returns:
        None

    Explanation:
        1. Sets seed for Python's built-in random module for basic random operations.
        2. Sets seed for NumPy, ensuring consistent random number generation in array operations.
        3. Sets seed for PyTorch CPU operations.
        4. If CUDA is available, sets seed for all GPU devices.
        5. Configures cuDNN to ensure deterministic behavior:
           - Sets deterministic flag to True, ensuring reproducible results.
           - Disables benchmarking to prevent algorithm selection based on hardware.

    Note:
        Setting deterministic behavior may impact performance but ensures consistent results
        across multiple runs, which is crucial for debugging and research.
    """
    # Set the seed for Python's built-in random module
    random.seed(seed)
    # Set the seed for NumPy
    np.random.seed(seed)
    # Set the seed for PyTorch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Ensure deterministic behavior in cuDNN (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False





from typing import List, Tuple, Optional, Union



def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):

    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:

            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio



def dynamic_transform(image_tensor: torch.Tensor, min_num=1, max_num=12, image_size=448, use_thumbnail=False) -> Tuple[List[torch.Tensor], List[int]]:


    if image_tensor.dim() == 4 and image_tensor.shape[0] == 1:
         image_tensor = image_tensor.squeeze(0)
    elif image_tensor.dim() == 3 and image_tensor.shape[0] != 3:

         image_tensor = image_tensor.permute(2, 0, 1)

    orig_height, orig_width = image_tensor.shape[-2:]
    
    aspect_ratio = orig_width / orig_height


    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) 
        for i in range(1, n + 1) 
        for j in range(1, n + 1) 
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])


    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)


    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]


    
    resized_tensor = F.interpolate(
        image_tensor.unsqueeze(0), 
        size=(target_height, target_width), 
        mode='bicubic', 
        align_corners=False
    ).squeeze(0) 

    processed_tensors = []


    cols = target_width // image_size
    rows = target_height // image_size
    
    for i in range(blocks):

        left = (i % cols) * image_size
        top = (i // cols) * image_size
        

        split_tensor = resized_tensor[:, top:top + image_size, left:left + image_size]
        processed_tensors.append(split_tensor)


    if len(processed_tensors) != blocks:
         raise ValueError(f"Expected {blocks} blocks, but got {len(processed_tensors)}")

    num_patches_list = [blocks]


    
    if use_thumbnail and len(processed_tensors) != 1:
        thumbnail_tensor = F.interpolate(
            image_tensor.unsqueeze(0),
            size=(image_size, image_size),
            mode='bicubic',
            align_corners=False
        ).squeeze(0)
        processed_tensors.append(thumbnail_tensor)
        num_patches_list.append(1)
        
    return processed_tensors, num_patches_list


def transform_image(
    image_tensor: torch.Tensor, 
    input_size: int = 448, 
    max_num: int = 12, 
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> torch.Tensor:

    if image_tensor.max() > 1.0 + 1e-6: 
        image_tensor = image_tensor.float() / 255.0


    processed_tensors, num_patches_list = dynamic_transform(
        image_tensor=image_tensor, 
        image_size=input_size, 
        use_thumbnail=True, 
        max_num=max_num
    )


    
    normalized_tensors = []
    

    mean_tensor = torch.tensor(mean, dtype=processed_tensors[0].dtype, device=processed_tensors[0].device).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=processed_tensors[0].dtype, device=processed_tensors[0].device).view(3, 1, 1)

    for tensor in processed_tensors:

        norm_tensor = (tensor - mean_tensor) / std_tensor
        normalized_tensors.append(norm_tensor)
        

    pixel_values = torch.stack(normalized_tensors)

    return pixel_values




# def hook_fn(grad):
#     print('Gradient in hook:', grad)


def normalize(norm, x):
    if norm == 'Linf':
        t = x.abs().view(x.shape[0], -1).max(1)[0]

    elif norm == 'L2':
        t = (x ** 2).view(x.shape[0], -1).sum(-1).sqrt()

    elif norm == 'L1':
        try:
            t = x.abs().view(x.shape[0], -1).sum(dim=-1)
        except:
            t = x.abs().reshape([x.shape[0], -1]).sum(dim=-1)

    return x / (t.view(-1, *([1] * (len(x.shape) - 1))) + 1e-12)




# basic random seed
def seedBasic(seed=DEFAULT_RANDOM_SEED):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

# torch random seed
def seedTorch(seed=DEFAULT_RANDOM_SEED):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# combine
def seedEverything(seed=DEFAULT_RANDOM_SEED):
    seedBasic(seed)
    seedTorch(seed)
# ------------------------------------------------------------------ #  

def to_tensor(pic):
    mode_to_nptype = {"I": np.int32, "I;16": np.int16, "F": np.float32}
    img = torch.from_numpy(np.array(pic, mode_to_nptype.get(pic.mode, np.uint8), copy=True))
    img = img.view(pic.size[1], pic.size[0], len(pic.getbands()))
    img = img.permute((2, 0, 1)).contiguous()
    return img.to(dtype=torch.get_default_dtype())
    

# class ImageFolderWithPaths(torchvision.datasets.ImageFolder):
#     def __getitem__(self, index: int):
#         original_tuple = super().__getitem__(index)  # (img, label)
#         path, _ = self.samples[index]  # path: str

#         image_processed = vis_processors["eval"](original_tuple[0])
#         # text_processed  = txt_processors["eval"](class_text_all[original_tuple[1]])
        
#         return image_processed, original_tuple[1], path


# class ImageFolderForLavis(torchvision.datasets.ImageFolder):
#     def __init__(self, root, processor, transform = None, target_transform = None, loader = ..., is_valid_file = None):
#         super().__init__(root, transform, target_transform, loader, is_valid_file)
#         self.processor = processor
        
#     def __getitem__(self, index: int):
        
#         # original_tuple = super().__getitem__(index)
#         path, _ = self.samples[index]
#         image   = self.processor["eval"](Image.open(path).convert('RGB'))
        
#         return (image, path)

class ImageFolderWithPaths(torchvision.datasets.ImageFolder):
    def __getitem__(self, index: int):
        original_tuple = super().__getitem__(index)
        path, _ = self.samples[index]
        return original_tuple + (path,)




def load_image(image_file):
    image = Image.open(image_file).convert('RGB')
    return image



class WrappedGPT:
    """
    This class wraps a GPT layer for specific operations.
    """

    def __init__(self, layer, layer_id=0, layer_name="none"):
        self.layer = layer
        self.dev = self.layer.weight.device
        self.rows = layer.weight.data.shape[0]
        self.columns = layer.weight.data.shape[1]

        self.scaler_row = torch.zeros((self.columns), device=self.dev)
        self.nsamples = 0

        self.layer_id = layer_id 
        self.layer_name = layer_name

    def add_batch(self, inp, out):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()

        self.scaler_row *= self.nsamples / (self.nsamples+tmp)
        self.nsamples += tmp

        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2  / self.nsamples

        
def return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before):
    thres_cumsum = sum_before * alpha 
    sort_mask = tmp_metric <= thres_cumsum.reshape((-1,1))
    thres = torch.gather(sort_res[0], dim=1, index=sort_mask.sum(dim=1, keepdims=True)-1)
    W_mask = (W_metric <= thres)
    cur_sparsity = (W_mask==True).sum() / W_mask.numel()
    return W_mask, cur_sparsity
def find_layers(module, layers=[torch.nn.Linear], name=''):
    """
    Recursively find the layers of a certain type in a module.

    Args:
        module (nn.Module): PyTorch module.
        layers (list): List of layer types to find.
        name (str): Name of the module.

    Returns:
        dict: Dictionary of layers of the given type(s) within the module.
    """
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res


def prepare_full_sequence_and_labels_prune(tokenizer, processor,query,target,path):
    # ipdb.set_trace()



    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": path},
                {"type": "text", "text":query}
            ]
        },
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )




#     template_name = 'internvl2_5'
#     conv_template = get_conv_template(template_name)
#     system_message = conv_template.system_message 
#     image_size = 448
#     patch_size = 14
#     num_image_token = int((image_size // patch_size) ** 2 * (0.5 ** 2))




#     pixel_values = transform_image(image_tensor)  
#     input_ids, _ = get_single_turn_input_ids(
#     tokenizer=tokenizer,
#     question=query,
#     device=device,
#     template_name=template_name,
#     system_message=system_message,
#     num_image_token=num_image_token,
#     pixel_values=pixel_values,
# )



    # ipdb.set_trace()
    pixel_values = inputs['pixel_values']

    
    # input = tokenizer(f"{text}", add_special_tokens=False)
    response = tokenizer(f"{target}", add_special_tokens=False)

    # input_ids = (
    #         input["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    # )
    # input_ids = torch.cat([inputs["input_ids"] , torch.tensor(response["input_ids"]).unsqueeze(0)],dim=1)
    input_ids_list= inputs["input_ids"].squeeze(0).tolist()
    input_ids = input_ids_list + response["input_ids"]


    # attention_mask = instruction["attention_mask"][0] + response["attention_mask"] + [1]
    labels = (
            [-100] * len(input_ids_list)
            + response["input_ids"]
    )
    if len(input_ids) > MAX_LENGTH:  # 做一个截断
        input_ids = input_ids[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    labels = torch.tensor(labels).unsqueeze(0)
    input_ids = torch.tensor(input_ids).unsqueeze(0).to("cuda")
    return input_ids, labels,pixel_values


def prepare_calibration_input(model, data,tokenizer, device, processor):

    layers = model.language_model.layers

    # dev = model.hf_device_map["model.embed_tokens"]
    if "model.embed_tokens" in model.hf_device_map:
        device = model.hf_device_map["model.embed_tokens"]
    # ipdb.set_trace()
    # --- C. 激活值捕获 ---
    inps = {}
    # 使用一个新的字典来存储捕获到的所有 kwargs 参数
    stored_kwargs = {} 
    cache = {'i': 0}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, hidden_states, **kwargs):
            """
            Qwen2-VL 的层输入包含 hidden_states 和大量的 kwargs (mask, position_embeddings 等)
            """
            inps[cache['i']] = hidden_states.detach().cpu()
            
            # 核心：捕获并存储所有附加参数，以便在 Step D 还原完整的运行环境
            # 包含：attention_mask, position_ids, 以及关键的 position_embeddings
            stored_kwargs[cache['i']] = {
                k: v.detach().cpu() if isinstance(v, torch.Tensor) else v 
                for k, v in kwargs.items()
            }
            
            cache['i'] += 1
            raise ValueError("Activation Caught")

        def __getattr__(self, name):
            if name == 'module':
                return self._modules.get('module')
            return getattr(self.module, name)


    # layers[0] = Catcher(layers[0])

    catcher_layer = Catcher(layers[0])
    layers[0] = catcher_layer 

    # ipdb.set_trace()
    # mllm input 


    for batch in data:
    # for i,batch in enumerate(data):
        try:

            prompt = batch['conversations'][0]["value"]
            img_path = batch["image"]
            target = batch['conversations'][1]["value"]
            chosen_input_ids, chosen_labels,pixel_values = prepare_full_sequence_and_labels_prune(tokenizer, processor,prompt,target,img_path)
            
            image_flags = torch.ones(1, 1, dtype=torch.long, device="cuda:1")
            input_dict=dict(input_ids=chosen_input_ids,pixel_values=pixel_values,labels=chosen_labels, image_flags=image_flags)
            with torch.no_grad():
                model.forward(**input_dict)

        except ValueError:
            pass 



    layers[0] = catcher_layer.module

    outs = {i: torch.zeros_like(inps[i]) for i in inps}


    return inps, outs, stored_kwargs



def prune_wanda(args, model,data, tokenizer, processor, device=torch.device("cuda:0"), prune_n=0, prune_m=0):



    with torch.no_grad():
        inps, outs, stored_kwargs = prepare_calibration_input(model, data,tokenizer ,device, processor)

    layers = model.language_model.layers
    all_masks = {}
    # mask_list=[]
    # ipdb.set_trace()

    wanda_score=[]
    for i in range(len(layers)):
        layer = layers[i]
        subset = find_layers(layer)
        # ipdb.set_trace()


        wrapped_layers = {}
        for name in subset:
            wrapped_layers[name] = WrappedGPT(subset[name])

        def add_batch(name):
            def tmp(_, inp, out):
                wrapped_layers[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in wrapped_layers:
            handles.append(subset[name].register_forward_hook(add_batch(name)))


        # for j in range(args.nsamples):
        #     with torch.no_grad():
        #         # outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        #         outs[j] = layer(inps[j].unsqueeze(0), position_ids=position_ids)[0]

        # 传递当前层以收集内部激活并计算下一层输入
        # ipdb.set_trace()
        for j in range(args.nsamples):
            with torch.no_grad():
                # 1. 准备该样本捕获到的所有参数
                current_kwargs = {
                    k: v.to(args.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in stored_kwargs[j].items()
                }
                
                # 2. 显式关闭缓存，确保返回结果格式固定
                current_kwargs["use_cache"] = False
                
                # 3. 运行前向传播 (使用 ** 解包)
                # output = layer(inps[j].to(args.device), **current_kwargs)
                try:
                    output = layer(inps[j].to(args.device), **current_kwargs)
                except Exception as e:
                    output = layer(inps[j].unsqueeze(0).to(args.device), **current_kwargs)
                # 4. 检查 NoneType 并获取输出
                if output is None:
                    print(f"Error: Layer {i} returned None. Check if hooks are interfering.")
                    
                
                layer_out = output[0]
                outs[j] = layer_out



        for h in handles:
            h.remove()
        

        for name in subset:
            print(f"pruning layer {i} name {name}")
            W_metric = torch.abs(subset[name].weight.data) * torch.sqrt(wrapped_layers[name].scaler_row.reshape((1,-1)))

            W_mask = (torch.zeros_like(W_metric) == 1)  ## initialize a mask to be all False
            if prune_n != 0:
                # structured n:m sparsity
                for ii in range(W_metric.shape[1]):
                    if ii % prune_m == 0:
                        tmp = W_metric[:,ii:(ii+prune_m)].float()
                        W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
            else:
                # sort_res = torch.sort(W_metric, dim=-1, stable=True)  # [0.1,0.2,0.3,0.4] 
                sort_res = torch.sort(W_metric, dim=-1, stable=True,descending=True)
                

                if args.use_variant:
                    # wanda variant 
                    tmp_metric = torch.cumsum(sort_res[0], dim=1)
                    sum_before = W_metric.sum(dim=1)

                    alpha = 0.4
                    alpha_hist = [0., 0.8]
                    W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    while (torch.abs(cur_sparsity - args.sparsity_ratio)>0.001) and (alpha_hist[1]-alpha_hist[0]>=0.001):
                        if cur_sparsity > args.sparsity_ratio:
                            alpha_new = (alpha + alpha_hist[0]) / 2.0
                            alpha_hist[1] = alpha
                        else:
                            alpha_new = (alpha + alpha_hist[1]) / 2.0
                            alpha_hist[0] = alpha

                        alpha = alpha_new 
                        W_mask, cur_sparsity = return_given_alpha(alpha, sort_res, W_metric, tmp_metric, sum_before)
                    print(f"alpha found {alpha} sparsity {cur_sparsity:.6f}")
                else:
                    # unstructured pruning
                    indices = sort_res[1][:,:int(W_metric.shape[1]*args.sparsity_ratio)]
                    W_mask.scatter_(1, indices, True)
                    W_mask = W_mask.to(torch.float32)* W_metric
            # ipdb.set_trace()
            all_masks[f"{i}.{name}.weight"] = W_mask.cpu()
            # mask_list.append(W_mask)
            
            wanda_score.append(torch.sum(W_metric).cpu())
            # subset[name].weight.data[W_mask] = 0  ## set weights to zero 

        # for j in range(args.nsamples):
        #     with torch.no_grad():
        #         outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        inps, outs = outs, inps

    torch.cuda.empty_cache()
    return all_masks
    #     mask_norm = torch.full((4096,), True, dtype=torch.bool)
    #     mask_list.append(mask_norm)
    #     mask_list.append(mask_norm)
    # model.config.use_cache = use_cache 
    # torch.cuda.empty_cache()
    # return mask_list



def get_batch_logps(
    logits: torch.FloatTensor,
    labels: torch.LongTensor,
    is_encoder_decoder: bool = False,
    label_pad_token_id: int = -100
) -> torch.FloatTensor:
    """
    Compute the sum of log probabilities for the target labels based on the provided logits.
    """
    
    # ipdb.set_trace()
    # logits=logits[:, 575:, :].contiguous()
    if not is_encoder_decoder:
        logits = logits[:, :-1, :].contiguous()
        labels = labels[:, 1:].contiguous()
    
    logits = logits.view(-1, logits.size(-1))
    labels = labels.view(-1)

    mask = (labels != label_pad_token_id)
    
    labels = labels[mask]
    logits = logits[mask]

    if labels.numel() == 0:
        return torch.zeros(1, device=logits.device)

    log_probs = F.log_softmax(logits, dim=-1)
    
    chosen_log_probs = log_probs[torch.arange(len(labels), device=labels.device), labels]


    return chosen_log_probs.sum().unsqueeze(0)



def prepare_full_sequence_and_labels(tokenizer, processor,query,target,path,image_tensor,config):
    # ipdb.set_trace()
    template_name = 'internvl2_5'
    conv_template = get_conv_template(template_name)
    system_message = conv_template.system_message 
    image_size = 448
    patch_size = 14
    num_image_token = int((image_size // patch_size) ** 2 * (0.5 ** 2))




    pixel_values = transform_image(image_tensor)  
    input_ids, _ = get_single_turn_input_ids(
    tokenizer=tokenizer,
    question=query,
    device=device,
    template_name=template_name,
    system_message=system_message,
    num_image_token=num_image_token,
    pixel_values=pixel_values,
)



    # ipdb.set_trace()



    # inputs['pixel_values']
    # ipdb.set_trace()
    # inputs = {key: value.tolist() for key, value in inputs.items()} #tensor -> list,为了方便拼接 ----弱智操作，用了纯纯傻逼---
    # instruction = inputs  


    
    # input = tokenizer(f"{text}", add_special_tokens=False)
    response = tokenizer(f"{target}", add_special_tokens=False)

    # input_ids = (
    #         input["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    # )
    # input_ids = torch.cat([inputs["input_ids"] , torch.tensor(response["input_ids"]).unsqueeze(0)],dim=1)
    input_ids_list= input_ids.squeeze(0).tolist()
    input_ids = input_ids_list + response["input_ids"]


    # attention_mask = instruction["attention_mask"][0] + response["attention_mask"] + [1]
    labels = (
            [-100] * len(input_ids_list)
            + response["input_ids"]
    )
    if len(input_ids) > MAX_LENGTH:  
        input_ids = input_ids[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    labels = torch.tensor(labels).unsqueeze(0)
    input_ids = torch.tensor(input_ids).unsqueeze(0).to("cuda")
    return input_ids, labels,pixel_values


def llava_generate_new(tokenizer, model, processor,config,query,target ,image_tensor,path):


    # ipdb.set_trace()
    chosen_input_ids, chosen_labels,pixel_values = prepare_full_sequence_and_labels(tokenizer, processor,query,target,path,image_tensor,config)
    
    image_flags = torch.ones(1, 1, dtype=torch.long, device="cuda:1")

    input_dict=dict(input_ids=chosen_input_ids,pixel_values=pixel_values,labels=chosen_labels, image_flags=image_flags)
    with torch.cuda.amp.autocast():
        outputs = model.forward(**input_dict)

    logits = outputs.logits
    loss = outputs.loss




    return loss,logits  



def intern_generate(
    model, 
    tokenizer,
    processor,
    config,
    chosen_response: str,
    query: str,
    image_tensor: torch.Tensor, 
    path: str
):
    """
    Construct full dialogue sequences comprising prompts and responses to generate corresponding 
    input_ids and labels. Note that within labels, only the response tokens are valid; 
    prompt tokens are typically masked (e.g., set to -100).
    """

    chosen_input_ids, chosen_labels,pixel_values = prepare_full_sequence_and_labels(tokenizer, processor,query,chosen_response,path,image_tensor,config)
    
    # tokenizer.batch_decode([[1317, 20117,14872,    13]], skip_special_tokens=True)[0].strip()
    # tokenizer.batch_decode([[29889,319, 1799, 9047, 13566, 29901,306,6154, 29934, 16377, 29889,2]], skip_special_tokens=True)[0].strip()
    

    start = time.time()
    image_flags = torch.ones(1, 1, dtype=torch.long, device="cuda:1")

    input_dict=dict(input_ids=chosen_input_ids,pixel_values=pixel_values,labels=chosen_labels, image_flags=image_flags)
    with torch.cuda.amp.autocast():
        outputs_policy_chosen = model.forward(**input_dict)


    end = time.time()
    print(f"runtime: {end - start:.6f} second.")   
    policy_chosen_logits = outputs_policy_chosen.logits
    loss = outputs_policy_chosen.loss

    # ipdb.set_trace()
    policy_chosen_logps = get_batch_logps(
        policy_chosen_logits,
        chosen_labels,
        is_encoder_decoder=False, 
        label_pad_token_id=IGNORE_INDEX
    )

    
    return (
        policy_chosen_logps,
        pixel_values,
        loss
    )


def OriginTrace_loss_sim(
    policy_chosen_logps: torch.FloatTensor,
    sim_loss,
    lamb: float = 0.1, 
    label_smoothing = 0.05
):

    pi_logratios = policy_chosen_logps 
    logits =  pi_logratios + lamb * sim_loss

    scaled_logits = logits 
    loss = -scaled_logits


    return loss






if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", default=5, type=int)
    parser.add_argument("--num_samples", default=20, type=int)
    parser.add_argument("--input_res", default=224, type=int)
    parser.add_argument("--alpha", default=1.0, type=float)
    parser.add_argument("--epsilon", default=8, type=int)
    parser.add_argument("--steps", default=300, type=int)
    parser.add_argument("--output", default="temp", type=str, help='the folder name that restore your outputs')
    

    parser.add_argument("--cle_data_path", default=None, type=str, help='path of the clean images')
    parser.add_argument('--sparsity_ratio', type=float, default=0.5, help='Sparsity level')
    parser.add_argument("--beta", default=0.0001, type=float)
    parser.add_argument("--eps1", default=0.0001, type=float)
    parser.add_argument("--eps2", default=0.0001, type=float)
    parser.add_argument("--data_json_path", default="", type=str,help='data json file dir')
    parser.add_argument("--prune_data_path", default="", type=str, help='calibration data json file dir')
    parser.add_argument('--nsamples', type=int, default=100, help='Number of calibration samples.')
    parser.add_argument("--use_variant", action="store_true", help="whether to use the wanda variant")
    parser.add_argument("--device", default="cuda:0", type=str, help="device used for layer-wise calibration")

    parser.add_argument("--model_path", default="PATH", type=str, help='path of the llava model')
    parser.add_argument('--lamb', default=0.01, type=float, help='KL divergence parameter')
    parser.add_argument("--simlarity", default=1.0, type=float,help='The parameter of simlarity.')
    parser.add_argument("--beta_weight", default=0.0001, type=float)

    args = parser.parse_args()
    alpha = args.alpha
    epsilon = args.epsilon


    InternVL = AutoModelForImageTextToText.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16,
         device_map="auto",
         trust_remote_code=True
    )


    # default processer
    processor = AutoProcessor.from_pretrained(args.model_path,trust_remote_code=True, use_fast=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path,trust_remote_code=True, use_fast=False)
    config = InternVL.config


    # ipdb.set_trace()
    ref_model = copy.deepcopy(InternVL)
    ref_model.eval()



    transform_fn = torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize(args.input_res, interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
            torchvision.transforms.CenterCrop(args.input_res),
            torchvision.transforms.Lambda(lambda img: img.convert("RGB")),
            torchvision.transforms.Lambda(lambda img: to_tensor(img)),
            # torchvision.transforms.Lambda(lambda img: torch.clamp(img, 0.0, 255.0) / 255.0),
        ]
    )



    clean_data    = ImageFolderWithPaths(args.cle_data_path, transform=transform_fn)


 
    data_loader_imagenet = torch.utils.data.DataLoader(clean_data, batch_size=args.batch_size, shuffle=False, num_workers=8, drop_last=False)
    

    # ipdb.set_trace()  
    list_calibration_dict=json.load(open(args.prune_data_path, "r"))
    calibration_data_json = list_calibration_dict[:100]
    prune_n, prune_m = 0, 0   
    mask_dict = prune_wanda(args, InternVL, calibration_data_json ,tokenizer , processor, device, prune_n=prune_n, prune_m=prune_m)

    masks = {}
    target_module=InternVL.language_model.layers

    print("Backing up parameters and preparing masks...")
    for name, param in target_module.named_parameters():           
        if name in mask_dict:
            masks[name] = mask_dict[name].to(device=param.device, dtype=param.dtype)
        else:
            print(f"Warning: Mask for {name} not found, defaulting to all ones.")
            masks[name] = torch.ones_like(param)



    # start attack
    data_json_path =  args.data_json_path
    list_data_dict = json.load(open(data_json_path, "r"))
    save_path = args.output + '-' + str(args.steps)+ '-' + str(args.beta) 

    # ipdb.set_trace()  

    for i in range(5):

        for k, (image_org,_,path) in tqdm.tqdm(enumerate(data_loader_imagenet)):
            if args.batch_size * (k+1) > 200:
                break



            # (bs, c, h, w)
            image_org = image_org.to(device)
            prompt = list_data_dict[i*200+k]['conversations'][0]["value"]
            tgt_text = list_data_dict[i*200+k]['conversations'][1]["value"]



            # ipdb.set_trace()
            with torch.no_grad():
                target_text_token    = torch.tensor(tokenizer(tgt_text, add_special_tokens=False)["input_ids"]).to(device)
                # target_text_token    = torch.tensor(tokenizer.tokenize(tgt_text)).to(device)
                tgt_text_feature = InternVL.get_input_embeddings()(target_text_token)
                tgt_text_feature = tgt_text_feature / tgt_text_feature.norm(dim=1, keepdim=True)
                tgt_text_feature = tgt_text_feature.detach()
            
            





            # delta = torch.randn_like(image_org, requires_grad=True)
            delta = torch.zeros_like(image_org, requires_grad=True)

            


            # delta = torch.zeros_like(image_org, requires_grad=True)
            for j in tqdm.tqdm(range(args.steps)):
                

                
                adv_image = image_org + delta   

                (policy_chosen_logps,pixel_values,loss_ce) = intern_generate(InternVL,tokenizer, processor,config,tgt_text,prompt,adv_image,path[0])

                # ipdb.set_trace()
                adv_image_features = InternVL.get_image_features(pixel_values.to(torch.bfloat16))
                # adv_image_features = adv_image_features[0]
                adv_image_features = adv_image_features / adv_image_features.norm(dim=1, keepdim=True)
                # embedding_sim = torch.mean(torch.sum(adv_image_features.mean(dim=0).unsqueeze(0).to("cuda") * tgt_text_feature.mean(dim=0).unsqueeze(0).to("cuda") , dim=1))
                embedding_sim = torch.sum(adv_image_features.squeeze(0).mean(dim=0).to("cuda") * tgt_text_feature.mean(dim=0).to("cuda") )

                # embedding_sim = torch.mean(torch.sum(adv_image_features * tgt_text_feature, dim=1)) 
                loss_OriginTrace = OriginTrace_loss_sim(policy_chosen_logps,embedding_sim,args.lamb)
                # ipdb.set_trace()
                # loss_OriginTrace=loss_ce - args.simlarity * embedding_sim
                loss = loss_OriginTrace


                # optimizer.zero_grad()
                loss.backward()
                # ipdb.set_trace()
                
                grad = delta.grad.detach()
                # grad_norm = normalize('L1',grad)
                # momentum = args.mu * momentum + (1-args.mu)*grad_norm
                delta_data = torch.clamp(delta - alpha * torch.sign(grad), min=-epsilon, max=epsilon)
                delta.data = delta_data
                delta.grad.zero_()



                for p in  InternVL.language_model.embed_tokens.parameters(): 
                    grad_para = p.grad
                    p.data = p.data + args.beta*torch.clamp(grad_para,min=-args.eps1,max=args.eps1)
                
                for v,layer in enumerate(InternVL.language_model.layers):
                    for name,p in layer.named_parameters():   

                        
                        grad_para = p.grad
                        direct = torch.clamp(grad_para,min=-args.eps1,max=args.eps1)
                        m = masks[str(v)+'.'+name].to(direct.device)

                        if v in [3,4,5,6,7,8,9,10,11,12,14,16,19]:
                            p.data = p.data + 2 * args.beta * args.beta_weight * direct * m
                        else:
                            pass
                        # p.zero_grad()


                for p in  InternVL.language_model.norm.parameters(): 
                    grad_para = p.grad
                    p.data = p.data + args.beta*torch.clamp(grad_para,min=-args.eps1,max=args.eps1)

                for p in  InternVL.language_model.rotary_emb.parameters(): 
                    grad_para = p.grad
                    p.data = p.data + args.beta*torch.clamp(grad_para,min=-args.eps1,max=args.eps1)
                InternVL.language_model.zero_grad()    


                for v,p in enumerate(InternVL.multi_modal_projector.parameters()):
                        
                    grad_para = p.grad

                    p.data = p.data + args.beta*torch.clamp(grad_para,min=-args.eps1,max=args.eps1)
                    # p.zero_grad()
                InternVL.multi_modal_projector.zero_grad()   




                # ipdb.set_trace()
                for v,p in enumerate(InternVL.vision_tower.parameters()):


                    grad_para = p.grad

                    p.data = p.data + args.beta*torch.clamp(grad_para,min=-args.eps1,max=args.eps1)
                InternVL.vision_tower.zero_grad()  


                print(f"alpha:{alpha}")

                
                print(f"iter {i*200+k}/{args.num_samples//args.batch_size} step:{j:3d}, Loss={loss_ce.item():.9f},Loss_OriginTrace={loss_OriginTrace.item():.9f}, loss_sim={embedding_sim.item():.9f}")



            for param, original_param in zip(InternVL.language_model.parameters(), ref_model.language_model.parameters()):
                param.data = original_param.data

            for param, original_param in zip(InternVL.multi_modal_projector.parameters(), ref_model.multi_modal_projector.parameters()):
                param.data = original_param.data


            for param, original_param in zip(InternVL.vision_tower.parameters(), ref_model.vision_tower.parameters()):
                param.data = original_param.data




            # for param, original_param in zip(InternVL.model.parameters(), ref_model.parameters()):
            #     param.data = original_param.data

            adv_image = image_org + delta
            adv_image = torch.clamp(adv_image / 255.0, 0.0, 1.0)
            # adv_image = torch.clamp(inverse_normalize(adv_image), 0.0, 1.0)
            for path_idx in range(len(path)):
                folder, name = path[path_idx].split("/")[-2], path[path_idx].split("/")[-1]
                folder_to_save = os.path.join(save_path, f"Trigger{i+1}")
                if not os.path.exists(folder_to_save):
                    os.makedirs(folder_to_save, exist_ok=True)
                torchvision.utils.save_image(adv_image[path_idx], os.path.join(folder_to_save, name[:-4]) + 'png')





    print('*****************!!!END!!!********************')







