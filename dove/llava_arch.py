import math
import random
import re
import torch
import torch.nn as nn
from torch.nn import functional as F
from llava.constants import IMAGE_TOKEN_INDEX, IGNORE_INDEX
from llava.mm_utils import get_anyres_image_grid_shape
from llava.model.llava_arch import LlavaMetaForCausalLM, unpad_image
from llava.utils import rank0_print
from .configuration_dove import DoveConfig
from .utils import extract_question_features, dove_compression

def LlavaMetaForCausalLM_encode_images(self: LlavaMetaForCausalLM, images: torch.Tensor):
    vision_outputs = self.get_model().get_vision_tower()(images)
    attention_source = 'missing'
    if torch.is_tensor(vision_outputs):
        image_features = vision_outputs
        cls_attentions = None
    elif isinstance(vision_outputs, (tuple, list)):
        image_features = vision_outputs[0]
        cls_attentions = vision_outputs[1] if len(vision_outputs) > 1 and torch.is_tensor(vision_outputs[1]) else None
        if cls_attentions is not None:
            attention_source = 'manual_qk'
    elif hasattr(vision_outputs, 'last_hidden_state'):
        image_features = vision_outputs.last_hidden_state
        cls_attentions = getattr(vision_outputs, 'attentions', None)
    elif isinstance(vision_outputs, dict):
        image_features = vision_outputs.get('image_features', None) or vision_outputs.get('last_hidden_state', None)
        cls_attentions = vision_outputs.get('cls_attentions', None) or vision_outputs.get('attentions', None)
    else:
        raise ValueError(f'Unsupported vision tower output type: {type(vision_outputs)}')
    image_features = self.get_model().mm_projector(image_features)
    if cls_attentions is None:
        cls_attentions = image_features.float().norm(dim=-1)
        attention_source = 'feature_norm'
    else:
        if cls_attentions.ndim == 4:
            cls_attentions = cls_attentions.mean(dim=1).mean(dim=1)
        elif cls_attentions.ndim == 3:
            cls_attentions = cls_attentions.mean(dim=1)
        elif cls_attentions.ndim != 2:
            cls_attentions = image_features.float().norm(dim=-1)
            attention_source = 'feature_norm'
        if cls_attentions.ndim != 2 or cls_attentions.shape[0] != image_features.shape[0] or cls_attentions.shape[-1] != image_features.shape[-2]:
            cls_attentions = image_features.float().norm(dim=-1)
            attention_source = 'feature_norm'
    setattr(self, '_dove_attention_source', attention_source)
    return (image_features, cls_attentions.to(image_features.dtype))

def LlavaMetaForCausalLM_prepare_inputs_labels_for_multimodal(self: LlavaMetaForCausalLM, input_ids, position_ids, attention_mask, past_key_values, labels, images, modalities=['image'], image_sizes=None):
    vision_tower = self.get_vision_tower()
    if vision_tower is None or images is None or input_ids.shape[1] == 1:
        return (input_ids, position_ids, attention_mask, past_key_values, None, labels)
    if isinstance(modalities, str):
        modalities = [modalities]
    if type(images) is list or images.ndim == 5:
        if type(images) is list:
            images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]
        video_idx_in_batch = []
        for _ in range(len(modalities)):
            if modalities[_] == 'video':
                video_idx_in_batch.append(_)
        images_list = []
        for image in images:
            if image.ndim == 4:
                images_list.append(image)
            else:
                images_list.append(image.unsqueeze(0))
        concat_images = torch.cat([image for image in images_list], dim=0)
        split_sizes = [image.shape[0] for image in images_list]
        encoded_image_features, cls_attentions = self.encode_images(concat_images)
        encoded_image_features = torch.split(encoded_image_features, split_sizes)
        image_features = []
        dove_config: DoveConfig = getattr(self, 'dove_config')
        assert len(encoded_image_features) == 1, 'Only support single video in a batch for now.'
        for idx, image_feat in enumerate(encoded_image_features):
            if idx in video_idx_in_batch:
                visual_token_start_index = torch.where(input_ids[0] == IMAGE_TOKEN_INDEX)[0].item()
                dove_config.visual_token_start_index = visual_token_start_index
                setattr(dove_config, '_dove_attention_source', getattr(self, '_dove_attention_source', 'missing'))
                pooled_image_feature = self.get_2dPool(image_feat)
                pooled_cls_attentions = self.get_2dPool(cls_attentions.unsqueeze(-1)).squeeze(-1)
                variant = str(getattr(dove_config, 'compression_variant', 'dove')).strip().lower()
                vision_tower = self.get_model().get_vision_tower()
                question_input_ids = input_ids.clone()
                embed_tokens = self.get_model().embed_tokens
                invalid_embedding_ids = (question_input_ids < 0) | (question_input_ids >= embed_tokens.num_embeddings)
                question_input_ids.masked_fill_(invalid_embedding_ids, 0)
                question_features = extract_question_features(input_ids=input_ids, inputs_embeds=embed_tokens(question_input_ids), attention_mask=attention_mask, invalid_token_ids=[IMAGE_TOKEN_INDEX])
                compressed_visual_tokens, keep_visual_indices = dove_compression(video_features=pooled_image_feature, cls_attention=pooled_cls_attentions, dove_config=dove_config, question_features=question_features)
                image_features.append(compressed_visual_tokens)
            else:
                image_features.append(image_feat)
        mm_patch_merge_type = getattr(self.config, 'mm_patch_merge_type', 'flat')
        image_aspect_ratio = getattr(self.config, 'image_aspect_ratio', 'square')
        mm_newline_position = getattr(self.config, 'mm_newline_position', 'one_token')
        if mm_patch_merge_type == 'flat':
            image_features = [x.flatten(0, 1) for x in image_features]
        elif mm_patch_merge_type.startswith('spatial'):
            new_image_features = []
            for image_idx, image_feature in enumerate(image_features):
                if image_idx in video_idx_in_batch:
                    if mm_newline_position == 'grid':
                        image_feature = self.add_token_per_grid(image_feature)
                        if getattr(self.config, 'add_faster_video', False):
                            faster_video_feature = self.add_token_per_grid(all_faster_video_features[image_idx])
                            concat_slow_fater_token = []
                            for _ in range(image_feature.shape[0]):
                                if _ % self.config.faster_token_stride == 0:
                                    concat_slow_fater_token.append(torch.cat((image_feature[_], self.model.faster_token[None].to(image_feature.device)), dim=0))
                                else:
                                    concat_slow_fater_token.append(torch.cat((faster_video_feature[_], self.model.faster_token[None].to(image_feature.device)), dim=0))
                            image_feature = torch.cat(concat_slow_fater_token)
                        new_image_features.append(image_feature)
                    elif mm_newline_position == 'frame':
                        num_frames, num_visual_tokens = pooled_image_feature.shape[:2]
                        compressed_visual_token_list = []
                        for frame_idx in range(num_frames):
                            start_idx = frame_idx * num_visual_tokens
                            end_idx = start_idx + num_visual_tokens
                            ind = torch.where((keep_visual_indices >= start_idx) & (keep_visual_indices < end_idx))[0]
                            frame_visual_tokens = compressed_visual_tokens[ind]
                            frame_visual_tokens = torch.cat((frame_visual_tokens, self.model.image_newline[None].to(image_feature.device)), dim=0)
                            compressed_visual_token_list.append(frame_visual_tokens)
                        image_feature = torch.cat(compressed_visual_token_list, dim=0)
                        dove_config.vision_token_length = int(image_feature.shape[0])
                        dove_config.llm_token_length = None
                        dove_config.visual_token_length = image_feature.shape[0]
                        new_image_features.append(image_feature)
                    elif mm_newline_position == 'one_token':
                        if 'unpad' in mm_patch_merge_type:
                            image_feature = torch.cat((image_feature, self.model.image_newline[None].to(image_feature.device)), dim=0)
                        new_image_features.append(image_feature)
                    elif mm_newline_position == 'no_token':
                        new_image_features.append(image_feature.flatten(0, 1))
                    else:
                        raise ValueError(f'Unexpected mm_newline_position: {mm_newline_position}')
                elif image_feature.shape[0] > 1:
                    base_image_feature = image_feature[0]
                    image_feature = image_feature[1:]
                    height = width = self.get_vision_tower().num_patches_per_side
                    assert height * width == base_image_feature.shape[0]
                    if 'anyres_max' in image_aspect_ratio:
                        matched_anyres_max_num_patches = re.match('anyres_max_(\\d+)', image_aspect_ratio)
                        if matched_anyres_max_num_patches:
                            max_num_patches = int(matched_anyres_max_num_patches.group(1))
                    if image_aspect_ratio == 'anyres' or 'anyres_max' in image_aspect_ratio:
                        if hasattr(self.get_vision_tower(), 'image_size'):
                            vision_tower_image_size = self.get_vision_tower().image_size
                        else:
                            raise ValueError('vision_tower_image_size is not found in the vision tower.')
                        try:
                            num_patch_width, num_patch_height = get_anyres_image_grid_shape(image_sizes[image_idx], self.config.image_grid_pinpoints, vision_tower_image_size)
                        except Exception as e:
                            rank0_print(f'Error: {e}')
                            num_patch_width, num_patch_height = (2, 2)
                        image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)
                    else:
                        image_feature = image_feature.view(2, 2, height, width, -1)
                    if 'maxpool2x2' in mm_patch_merge_type:
                        image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                        image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                        image_feature = nn.functional.max_pool2d(image_feature, 2)
                        image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                    elif 'unpad' in mm_patch_merge_type and 'anyres_max' in image_aspect_ratio and matched_anyres_max_num_patches:
                        unit = image_feature.shape[2]
                        image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                        image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                        image_feature = unpad_image(image_feature, image_sizes[image_idx])
                        c, h, w = image_feature.shape
                        times = math.sqrt(h * w / (max_num_patches * unit ** 2))
                        if times > 1.1:
                            image_feature = image_feature[None]
                            image_feature = nn.functional.interpolate(image_feature, [int(h // times), int(w // times)], mode='bilinear')[0]
                        image_feature = torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
                        image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                    elif 'unpad' in mm_patch_merge_type:
                        image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                        image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                        image_feature = unpad_image(image_feature, image_sizes[image_idx])
                        image_feature = torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
                        image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                    else:
                        image_feature = image_feature.permute(0, 2, 1, 3, 4).contiguous()
                        image_feature = image_feature.flatten(0, 3)
                    if 'nobase' in mm_patch_merge_type:
                        pass
                    else:
                        image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                    new_image_features.append(image_feature)
                else:
                    image_feature = image_feature[0]
                    if 'unpad' in mm_patch_merge_type:
                        image_feature = torch.cat((image_feature, self.model.image_newline[None]), dim=0)
                    new_image_features.append(image_feature)
            image_features = new_image_features
        else:
            raise ValueError(f'Unexpected mm_patch_merge_type: {self.config.mm_patch_merge_type}')
    else:
        image_features, _ = self.encode_images(images)
    if getattr(self.config, 'tune_mm_mlp_adapter', False) and getattr(self.config, 'mm_use_im_start_end', False):
        raise NotImplementedError
    _labels = labels
    _position_ids = position_ids
    _attention_mask = attention_mask
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    else:
        attention_mask = attention_mask.bool()
    if position_ids is None:
        position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
    if labels is None:
        labels = torch.full_like(input_ids, IGNORE_INDEX)
    _input_ids = input_ids
    input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
    labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]
    new_input_embeds = []
    new_labels = []
    cur_image_idx = 0
    for batch_idx, cur_input_ids in enumerate(input_ids):
        num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
        if num_images == 0:
            cur_image_features = image_features[cur_image_idx]
            cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
            cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
            new_input_embeds.append(cur_input_embeds)
            new_labels.append(labels[batch_idx])
            cur_image_idx += 1
            continue
        image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
        cur_input_ids_noim = []
        cur_labels = labels[batch_idx]
        cur_labels_noim = []
        for i in range(len(image_token_indices) - 1):
            cur_input_ids_noim.append(cur_input_ids[image_token_indices[i] + 1:image_token_indices[i + 1]])
            cur_labels_noim.append(cur_labels[image_token_indices[i] + 1:image_token_indices[i + 1]])
        split_sizes = [x.shape[0] for x in cur_labels_noim]
        cur_input_embeds = self.get_model().embed_tokens(torch.cat(cur_input_ids_noim))
        cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
        cur_new_input_embeds = []
        cur_new_labels = []
        for i in range(num_images + 1):
            cur_new_input_embeds.append(cur_input_embeds_no_im[i])
            cur_new_labels.append(cur_labels_noim[i])
            if i < num_images:
                try:
                    cur_image_features = image_features[cur_image_idx]
                except IndexError:
                    cur_image_features = image_features[cur_image_idx - 1]
                cur_image_idx += 1
                cur_new_input_embeds.append(cur_image_features)
                cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))
        cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]
        cur_new_input_embeds = torch.cat(cur_new_input_embeds)
        cur_new_labels = torch.cat(cur_new_labels)
        new_input_embeds.append(cur_new_input_embeds)
        new_labels.append(cur_new_labels)
    tokenizer_model_max_length = getattr(self.config, 'tokenizer_model_max_length', None)
    new_input_embeds = [x[:tokenizer_model_max_length] for x, modality in zip(new_input_embeds, modalities)]
    new_labels = [x[:tokenizer_model_max_length] for x, modality in zip(new_labels, modalities)]
    max_len = max((x.shape[0] for x in new_input_embeds))
    batch_size = len(new_input_embeds)
    new_input_embeds_padded = []
    new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
    attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
    position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)
    for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
        cur_len = cur_new_embed.shape[0]
        if getattr(self.config, 'tokenizer_padding_side', 'right') == 'left':
            new_input_embeds_padded.append(torch.cat((torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device), cur_new_embed), dim=0))
            if cur_len > 0:
                new_labels_padded[i, -cur_len:] = cur_new_labels
                attention_mask[i, -cur_len:] = True
                position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
        else:
            new_input_embeds_padded.append(torch.cat((cur_new_embed, torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)), dim=0))
            if cur_len > 0:
                new_labels_padded[i, :cur_len] = cur_new_labels
                attention_mask[i, :cur_len] = True
                position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
    new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)
    if _labels is None:
        new_labels = None
    else:
        new_labels = new_labels_padded
    if _attention_mask is None:
        attention_mask = None
    else:
        attention_mask = attention_mask.to(dtype=_attention_mask.dtype)
    if _position_ids is None:
        position_ids = None
    if getattr(self.config, 'use_pos_skipping', False) and self.training:
        position_ids = torch.arange(new_input_embeds.size(1), device=new_input_embeds.device).unsqueeze(0).to(new_input_embeds.device)
        split_position = random.randint(0, new_input_embeds.size(1))
        left_add = random.randint(0, self.config.pos_skipping_range)
        right_add = random.randint(left_add, self.config.pos_skipping_range)
        position_ids[:, :split_position] += left_add
        position_ids[:, split_position:] += right_add
    return (None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels)
