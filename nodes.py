import os
import json
import traceback
from pathlib import Path
import folder_paths
from comfy import model_management
import comfy.utils
from .aura_sr import AuraSR
from .utils import *


def _init_aurasr_folder_paths():
    if "aura-sr" not in folder_paths.folder_names_and_paths:
        aurasr_folders = []
        if os.path.isdir(folder_paths.models_dir):
            aurasr_folders = [
                p for p in os.listdir(folder_paths.models_dir)
                if os.path.isdir(os.path.join(folder_paths.models_dir, p))
                and p.lower() in ("aura-sr", "aurasr", "aura_sr")
            ]
        aurasr_fullpath = (
            os.path.join(folder_paths.models_dir, aurasr_folders[0])
            if aurasr_folders
            else os.path.join(folder_paths.models_dir, "Aura-SR")
        )
        os.makedirs(aurasr_fullpath, exist_ok=True)
        folder_paths.folder_names_and_paths["aura-sr"] = (
            [aurasr_fullpath],
            set(folder_paths.supported_pt_extensions),
        )
    else:
        existing_paths, existing_exts = folder_paths.folder_names_and_paths["aura-sr"]
        merged_exts = set(existing_exts) | set(folder_paths.supported_pt_extensions)
        folder_paths.folder_names_and_paths["aura-sr"] = (list(existing_paths), merged_exts)


_init_aurasr_folder_paths()


AuraSRUpscalers = []


def _find_json_in_dir(directory: Path, target_stem_lower: str):
    if not directory.is_dir():
        return None
    for entry in directory.iterdir():
        if entry.is_file() and entry.suffix.lower() == ".json" and entry.stem.lower() == target_stem_lower:
            return entry
    return None


def get_config(model_path):
    if not model_path:
        return None
    model_file = Path(model_path)
    model_dir = model_file.parent

    # 0 - same directory, same stem as model
    cfg = _find_json_in_dir(model_dir, model_file.stem.lower())
    if cfg is not None:
        return json.loads(cfg.read_text(encoding="utf-8"))

    # 1 - same directory, config.json
    cfg = _find_json_in_dir(model_dir, "config")
    if cfg is not None:
        return json.loads(cfg.read_text(encoding="utf-8"))

    # 2 - fallback to config.json at registered aura-sr root directories
    root_paths = [Path(p) for p in folder_paths.get_folder_paths("aura-sr")]
    try:
        resolved_model_dir = model_dir.resolve()
        root_paths.sort(key=lambda r: 0 if resolved_model_dir.is_relative_to(r.resolve()) else 1)
    except Exception:
        pass

    for root in root_paths:
        cfg = _find_json_in_dir(root, "config")
        if cfg is not None:
            print(f"\n[AuraSR-ComfyUI] WARNING:\n\tCould not find a config named 'config.json'/modelname.json for model: '{model_file}'")
            print(f"\tUsing '{cfg}' instead.")
            print("\tIf this configuration is not intended for this model then it can cause errors or quality loss in the output!!\n")
            return json.loads(cfg.read_text(encoding="utf-8"))
    return None


def getAuraClassFromMemory(model_name):
    i = 0
    while (i < len(AuraSRUpscalers)):
        if model_name == AuraSRUpscalers[i].model_name:
            if not AuraSRUpscalers[i].loaded: # remove if model not loaded
                AuraSRUpscalers[i].unload()
                AuraSRUpscalers.pop(i)
            else:
                return AuraSRUpscalers[i]
        i += 1
    return None


class AuraSRUpscaler:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"model_name": (folder_paths.get_filename_list("aura-sr"),),
                             "image": ("IMAGE",),
                             "mode": (["4x", "4x_overlapped_checkboard", "4x_overlapped_constant"],),
                             "reapply_transparency": ("BOOLEAN", {"default": True}),
                             "tile_batch_size": ("INT", {"default": 8, "min": 1, "max": 32}),
                             "device": (["default", "cpu"],),
                             "offload_to_cpu": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "transparency_mask": ("MASK",),
            },
        }
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "main"

    CATEGORY = "AuraSR"
    
    def __init__(self):
        self.loaded = False
        self.model_name = ""
        self.aura_sr = None
        self.upscaling_factor = 4
        self.device_warned = False
        self.config = None
        self.device = "cpu"
    
    
    def unload(self):
        had_model = self.aura_sr is not None
        if self.aura_sr is not None:
            self.aura_sr.upsampler = None
        self.aura_sr = None
        self.loaded = False
        self.model_name = ""
        self.upscaling_factor = 4
        self.config = None
        self.device = "cpu"
        if had_model:
            model_management.soft_empty_cache()
    
    
    def load(self, model_name, device):
        model_path = folder_paths.get_full_path("aura-sr", model_name)
        if not model_path:
            print(f"[AuraSR-ComfyUI] Model '{model_name}' not found in aura-sr model paths.")
            self.config = None
            return
        self.config = get_config(model_path)
        if self.config is None:
            return
        
        try:
            self.upscaling_factor = int(self.config["image_size"] / self.config["input_image_size"])
        except Exception:
            print(f"[AuraSR-ComfyUI] Failed to calculate {model_name}'s upscaling factor. Defaulting to 4.")
            self.upscaling_factor = 4
        
        checkpoint = comfy.utils.load_torch_file(model_path, safe_load=True)
        
        self.aura_sr = AuraSR(config=self.config, device=device)
        self.aura_sr.upsampler.load_state_dict(checkpoint, strict=True)
        self.aura_sr.upsampler.eval()
        
        self.loaded = True
        self.model_name = model_name
        self.device = device
    
    
    def load_from_memory(self, cl, device):
        self.loaded = True
        self.model_name = cl.model_name
        self.aura_sr = cl.aura_sr
        self.upscaling_factor = cl.upscaling_factor
        self.device_warned = cl.device_warned
        self.config = cl.config
        if device != cl.device:
            self.aura_sr.upsampler.to(device)
            cl.device = device
        self.device = device
    
    
    
    def main(self, model_name, image, mode, reapply_transparency, tile_batch_size, device, offload_to_cpu, transparency_mask=None):
        
        # set device (directml_enabled was removed in ComfyUI v0.46.0)
        torch_device = model_management.get_torch_device()
        if getattr(model_management, "directml_enabled", False):
            if device == "default" and not self.device_warned:
                print("[AuraSR-ComfyUI] Cannot run AuraSR on DirectML device. Using CPU instead (this will be VERY SLOW!)")
                self.device_warned = True
            device = "cpu"
        else:
            device = torch_device if device == "default" else "cpu"
            device = device if str(device).lower() != "cpu" else "cpu"
        
        # load/unload model
        class_in_memory = getAuraClassFromMemory(model_name)
        if not self.loaded or self.model_name != model_name:
            
            if class_in_memory is None:
                self.unload()
                self.load(model_name, device)
                if self.loaded and self not in AuraSRUpscalers:
                    AuraSRUpscalers.append(self)
            else:
                self.load_from_memory(class_in_memory, device)
            
            if self.config is None:
                print("[AuraSR-ComfyUI] Could not find a config/ModelName .json file! Please download it from the model's HF page and place it according to the instructions (https://github.com/vvb7456/AuraSR-ComfyUI?tab=readme-ov-file#instructions).\nReturning original image.")
                return (image, )
        else:
            if self.device != device:
                self.aura_sr.upsampler.to(device)
                self.device = device
                if class_in_memory is not None:
                    class_in_memory.device = device
        
        
        # iterate through images input
        upscaled_images = []
        reapply_transparency = reapply_transparency if len(image) == 1 else False
        inference_failed = False
        check_interrupt = getattr(model_management, "throw_exception_if_processing_interrupted", None)
        try:
            for tensor_image in image:
                if check_interrupt is not None:
                    check_interrupt()
            
                # prepare input image and resized_alpha
                input_image, resized_alpha = prepare_input(tensor_image if len(image) != 1 else image, transparency_mask, reapply_transparency, self.upscaling_factor)
                
                # upscale
                try:
                    if mode == "4x":
                        upscaled_image = self.aura_sr.upscale_4x(
                            image=input_image,
                            max_batch_size=tile_batch_size,
                            check_interrupt=check_interrupt,
                        )
                    elif mode == "4x_overlapped_checkboard":
                        upscaled_image = self.aura_sr.upscale_4x_overlapped(
                            image=input_image,
                            max_batch_size=tile_batch_size,
                            weight_type='checkboard',
                            check_interrupt=check_interrupt,
                        )
                    else:
                        upscaled_image = self.aura_sr.upscale_4x_overlapped(
                            image=input_image,
                            max_batch_size=tile_batch_size,
                            weight_type='constant',
                            check_interrupt=check_interrupt,
                        )
                except Exception:
                    inference_failed = True
                    print("[AuraSR-ComfyUI] Failed to upscale with AuraSR. Returning original image.")
                    traceback.print_exc()
                    break
                
                # apply resized_alpha
                if reapply_transparency and resized_alpha is not None:
                    try:
                        upscaled_image = paste_alpha(upscaled_image, resized_alpha)
                    except Exception:
                        print("[AuraSR-ComfyUI] Failed to apply alpha layer.")
                        traceback.print_exc()
                
                # back to tensor and add to list
                upscaled_images.append(pil2tensor(upscaled_image))
        finally:
            if inference_failed:
                self.unload()
            elif offload_to_cpu and self.aura_sr is not None and self.aura_sr.upsampler is not None:
                self.aura_sr.upsampler.to("cpu")
                self.device = "cpu"
                if class_in_memory is not None:
                    class_in_memory.device = "cpu"
                model_management.soft_empty_cache()
        
        if inference_failed:
            return (image, )
        
        # create output tensor from list of tensors
        output = torch.cat(upscaled_images, dim=0)
        return (output, )




NODE_CLASS_MAPPINGS = {
    "AuraSR.AuraSRUpscaler": AuraSRUpscaler
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AuraSR.AuraSRUpscaler": "AuraSR Upscaler"
}
