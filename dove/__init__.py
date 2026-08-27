from torch import nn
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, Qwen2DecoderLayer, Qwen2Model
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLAttention,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLModel,
    Qwen2_5_VLTextModel,
    Qwen2_5_VLVisionAttention,
    Qwen2_5_VLVisionBlock,
    Qwen2_5_VisionTransformerPretrainedModel,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLModel,
    Qwen3VLTextAttention,
    Qwen3VLTextDecoderLayer,
    Qwen3VLTextModel,
    Qwen3VLVisionAttention,
    Qwen3VLVisionBlock,
    Qwen3VLVisionModel,
)

from llava.model.language_model.llava_qwen import LlavaQwenForCausalLM
from llava.model.llava_arch import LlavaMetaForCausalLM
from llava.model.multimodal_encoder.siglip_encoder import SigLipAttention, SigLipVisionTower

from .configuration_dove import DoveConfig
from .llava_arch import LlavaMetaForCausalLM_encode_images, LlavaMetaForCausalLM_prepare_inputs_labels_for_multimodal
from .modeling_qwen2 import Qwen2Attention_forward, Qwen2DecoderLayer_forward, Qwen2Model_forward
from .modeling_qwen2_5_vl import (
    Qwen2_5_VLAttention_forward,
    Qwen2_5_VLForConditionalGeneration_generate,
    Qwen2_5_VLModel_forward,
    Qwen2_5_VLModel_get_video_features,
    Qwen2_5_VLTextModel_forward,
    Qwen2_5_VLVisionAttention_forward,
    Qwen2_5_VLVisionBlock_forward,
    Qwen2_5_VisionTransformerPretrainedModel_forward,
)
from .modeling_qwen3_vl import (
    Qwen3VLModel_forward,
    Qwen3VLModel_get_image_features,
    Qwen3VLModel_get_video_features,
    Qwen3VLTextAttention_forward,
    Qwen3VLTextDecoderLayer_forward,
    Qwen3VLTextModel_forward,
    Qwen3VLVisionAttention_forward,
    Qwen3VLVisionBlock_forward,
    Qwen3VLVisionModel_forward,
)
from .siglip_encoder import SigLipAttention_forward, SigLipVisionTower_forward

__all__ = ["DoveConfig", "dove"]


def _text_layer_count(model: nn.Module) -> int:
    configs = [getattr(model, "config", None)]
    root = configs[0]
    if root is not None:
        configs.extend((getattr(root, "text_config", None), getattr(root, "llm_config", None)))
    inner = getattr(model, "model", None)
    configs.extend((
        getattr(inner, "config", None),
        getattr(getattr(inner, "language_model", None), "config", None),
        getattr(getattr(model, "language_model", None), "config", None),
    ))
    try:
        model_root = model.get_model()
        configs.extend((
            getattr(model_root, "config", None),
            getattr(getattr(model_root, "language_model", None), "config", None),
        ))
    except (AttributeError, TypeError):
        pass
    for config in configs:
        value = config.get("num_hidden_layers") if isinstance(config, dict) else getattr(config, "num_hidden_layers", None)
        if value is not None and int(value) > 0:
            return int(value)
    return 0


def dove(
    model: nn.Module,
    retention_ratio: float = 0.01,
    expansion: float = 1.30,
    pruning_layer: int = 20,
    llm_retention_ratio: float = 0.1923076923,
    compression_variant: str = "dove",
    strict_token_budget: bool | None = None,
) -> nn.Module:
    """Attach DOVE's training-free video-token compression to a supported model."""
    variant = str(compression_variant).strip().lower()
    if variant != "dove":
        raise ValueError(f"unsupported compression_variant={compression_variant!r}; expected 'dove'")

    if type(model) is LlavaQwenForCausalLM:
        LlavaMetaForCausalLM.encode_images = LlavaMetaForCausalLM_encode_images
        LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal = LlavaMetaForCausalLM_prepare_inputs_labels_for_multimodal
        SigLipAttention.forward = SigLipAttention_forward
        SigLipVisionTower.forward = SigLipVisionTower_forward
        Qwen2Attention.forward = Qwen2Attention_forward
        Qwen2DecoderLayer.forward = Qwen2DecoderLayer_forward
        Qwen2Model.forward = Qwen2Model_forward
        vision_tower = model.get_vision_tower()
        vision_tower._dove_variant = variant
        vision_tower.vision_tower.vision_model.encoder.layers[-1].self_attn.is_last_layer = True
    elif type(model) is Qwen2_5_VLForConditionalGeneration:
        Qwen2_5_VLAttention.forward = Qwen2_5_VLAttention_forward
        Qwen2_5_VLModel.get_video_features = Qwen2_5_VLModel_get_video_features
        Qwen2_5_VLTextModel.forward = Qwen2_5_VLTextModel_forward
        Qwen2_5_VLModel.forward = Qwen2_5_VLModel_forward
        Qwen2_5_VLVisionBlock.forward = Qwen2_5_VLVisionBlock_forward
        Qwen2_5_VLVisionAttention.forward = Qwen2_5_VLVisionAttention_forward
        Qwen2_5_VisionTransformerPretrainedModel.forward = Qwen2_5_VisionTransformerPretrainedModel_forward
        Qwen2_5_VLForConditionalGeneration.generate_ori = Qwen2_5_VLForConditionalGeneration.generate
        Qwen2_5_VLForConditionalGeneration.generate = Qwen2_5_VLForConditionalGeneration_generate
    elif type(model) is Qwen3VLForConditionalGeneration:
        for cls in (Qwen3VLVisionAttention, Qwen3VLVisionBlock, Qwen3VLVisionModel, Qwen3VLModel, Qwen3VLTextAttention, Qwen3VLTextDecoderLayer, Qwen3VLTextModel):
            if not hasattr(cls, "_dove_original_forward"):
                cls._dove_original_forward = cls.forward
        if not hasattr(Qwen3VLModel, "_dove_original_get_image_features"):
            Qwen3VLModel._dove_original_get_image_features = Qwen3VLModel.get_image_features
        if not hasattr(Qwen3VLModel, "_dove_original_get_video_features"):
            Qwen3VLModel._dove_original_get_video_features = Qwen3VLModel.get_video_features
        Qwen3VLVisionAttention.forward = Qwen3VLVisionAttention_forward
        Qwen3VLVisionBlock.forward = Qwen3VLVisionBlock_forward
        Qwen3VLVisionModel.forward = Qwen3VLVisionModel_forward
        Qwen3VLModel.forward = Qwen3VLModel_forward
        Qwen3VLTextAttention.forward = Qwen3VLTextAttention_forward
        Qwen3VLTextDecoderLayer.forward = Qwen3VLTextDecoderLayer_forward
        Qwen3VLTextModel.forward = Qwen3VLTextModel_forward
        Qwen3VLModel.get_image_features = Qwen3VLModel_get_image_features
        Qwen3VLModel.get_video_features = Qwen3VLModel_get_video_features
    else:
        raise NotImplementedError(f"DOVE is not supported for {type(model)} yet")

    dove_config = DoveConfig(
        retention_ratio=retention_ratio,
        expansion=expansion,
        pruning_layer=pruning_layer,
        llm_retention_ratio=llm_retention_ratio,
        compression_variant=variant,
    )
    dove_config.strict_token_budget = bool(strict_token_budget) if strict_token_budget is not None else False
    if dove_config.strict_token_budget:
        layers = _text_layer_count(model)
        if layers <= 0 or not (0 <= int(pruning_layer) <= layers):
            raise ValueError(f"invalid DOVE pruning depth K={pruning_layer}, L={layers}")
        average_multiplier = float(expansion) * (
            int(pruning_layer) + (layers - int(pruning_layer)) * float(llm_retention_ratio)
        ) / float(layers)
        if average_multiplier > 1.0 + 1e-9:
            raise ValueError(
                "strict hybrid compression exceeds the nominal layer-average token budget: "
                f"multiplier={average_multiplier:.10f}"
            )
        dove_config.last_dove_average_budget_multiplier = average_multiplier
        dove_config.strict_num_hidden_layers = layers

    if type(model) is Qwen2_5_VLForConditionalGeneration:
        dove_config._backbone = "qwen2_5_vl"
    elif type(model) is Qwen3VLForConditionalGeneration:
        dove_config._backbone = "qwen3_vl"
    else:
        dove_config._backbone = "llava"
    model.dove_config = dove_config
    model.model.dove_config = dove_config
    model.config.dove_bypass_active = False
    if type(model) in (Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration):
        model.model.language_model.dove_config = dove_config
        model.model.visual.dove_config = dove_config
    for module in model.modules():
        if isinstance(module, (Qwen2Attention, Qwen2_5_VLAttention, Qwen3VLTextAttention)):
            module.dove_config = dove_config
    return model
