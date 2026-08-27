import gc
import inspect
import os
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union
import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration, Qwen3VLMoeForConditionalGeneration
from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.imports import optional_import
from lmms_eval.models.model_utils.reasoning_model_utils import parse_reasoning_model_answer
process_vision_info, _has_qwen_vl = optional_import('qwen_vl_utils', 'process_vision_info')
if not _has_qwen_vl:
    eval_logger.warning('Failed to import qwen_vl_utils; Please install it via `pip install qwen-vl-utils`')
VIDEO_SUFFIXES = ('.mp4', '.avi', '.mov', '.mkv', '.webm')

def _safe_nframes_for_video(total_frames: Optional[int], requested: int) -> int:
    if total_frames is None:
        return int(requested)
    total_frames = int(total_frames)
    requested = int(requested)
    if total_frames <= 0:
        return requested
    capped = min(requested, total_frames)
    if capped > 2 and capped % 2 == 1:
        capped -= 1
    if total_frames >= 2:
        capped = max(2, min(capped, total_frames))
    return capped

def _parse_qwen_nframes_limit(error: ValueError) -> Optional[int]:
    match = re.search('nframes should in interval \\[\\d+,\\s*(\\d+)\\], but got \\d+', str(error))
    if not match:
        return None
    max_allowed = int(match.group(1))
    if max_allowed < 2:
        return None
    if max_allowed > 2 and max_allowed % 2 == 1:
        max_allowed -= 1
    return max(2, max_allowed)

def _set_video_frame_limit(messages: List[List[dict]], nframes: int) -> None:
    for message in messages:
        for turn in message:
            content = turn.get('content')
            if not isinstance(content, list):
                continue
            for part in content:
                if isinstance(part, dict) and part.get('type') == 'video':
                    part.pop('fps', None)
                    part.pop('max_frames', None)
                    part['nframes'] = int(nframes)

def _release_video_file_cache(paths: List[str]) -> None:
    if os.environ.get('LMMS_EVAL_FADVISE_DONTNEED', '1').lower() in {'0', 'false', 'no'}:
        return
    if not hasattr(os, 'posix_fadvise') or not hasattr(os, 'POSIX_FADV_DONTNEED'):
        return
    for path in dict.fromkeys(paths):
        if not isinstance(path, str) or not os.path.isfile(path):
            continue
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass

def _metadata_value(metadata, name):
    if isinstance(metadata, dict):
        return metadata.get(name)
    return getattr(metadata, name, None)

def _qwen_frame_timing(video_metadata):
    if video_metadata is None or len(video_metadata) != 1:
        return None
    metadata = video_metadata[0]
    frame_indices = _metadata_value(metadata, 'frames_indices')
    fps = _metadata_value(metadata, 'fps')
    if frame_indices is None or fps is None:
        return None
    try:
        indices = torch.as_tensor(frame_indices, dtype=torch.float64).reshape(-1)
        fps_value = float(torch.as_tensor(fps).reshape(-1)[0].item())
    except (TypeError, ValueError, RuntimeError, IndexError):
        return None
    if indices.numel() == 0 or fps_value <= 0.0 or (not torch.isfinite(indices).all()):
        return None
    return (indices.div(fps_value).tolist(), 'qwen3_video_metadata')

def _dove_runtime_config(model):
    candidates = [model, getattr(model, 'model', None)]
    nested = getattr(getattr(model, 'model', None), 'language_model', None)
    candidates.append(nested)
    for candidate in candidates:
        config = getattr(candidate, 'dove_config', None) if candidate is not None else None
        if config is not None:
            return config
    return None

def _publish_frame_timing(model, timing):
    config = _dove_runtime_config(model)
    if config is None:
        return None
    config._dove_frame_times_sec = None
    config._dove_frame_times_source = 'missing'
    if str(getattr(config, 'compression_variant', '')).strip().lower() == 'dove' and timing is not None:
        config._dove_frame_times_sec, config._dove_frame_times_source = timing
    return config

def _clear_frame_timing(config) -> None:
    if config is not None:
        config._dove_frame_times_sec = None
        config._dove_frame_times_source = 'missing'

def _doc_value(doc, *names):
    if not isinstance(doc, dict):
        return None
    for name in names:
        value = doc.get(name)
        if value is not None and str(value).strip():
            return value
    return None

def _publish_dove_sample(config, doc, doc_id, context, task):
    if config is None:
        return
    sample_id = _doc_value(doc, 'id', 'question_id', 'uid', 'video_id')
    question = _doc_value(doc, 'question', 'query', 'instruction', 'input')
    category = _doc_value(doc, 'question_category', 'question_type', 'category', 'duration')
    config._debug_sample_id = str(sample_id if sample_id is not None else doc_id)
    config._dove_query_text = str(question if question is not None else context)
    config._dove_eval_category = None if category is None else str(category)
    config._dove_task_name = str(task)

def _clear_dove_sample(config) -> None:
    if config is None:
        return
    config._debug_sample_id = 'unknown'
    config._dove_query_text = ''
    config._dove_eval_category = None
    config._dove_task_name = None

@register_model('qwen3_vl')
class Qwen3_VL(lmms):
    """
    Qwen3_VL Model
    "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct"
    """

    def __init__(self, pretrained: str='Qwen/Qwen3-VL-4B-Instruct', device: Optional[str]='cuda', device_map: Optional[str]='auto', batch_size: Optional[Union[int, str]]=1, use_cache=True, attn_implementation: Optional[str]=None, min_pixels: int=256 * 28 * 28, max_pixels: int=1605632, total_pixels: Optional[int]=None, max_num_frames: int=32, use_custom_video_loader: Optional[bool]=False, fps: Optional[float]=None, max_image_size: Optional[int]=None, system_prompt: Optional[str]='You are a helpful assistant.', interleave_visuals: Optional[bool]=False, reasoning_prompt: Optional[str]=None, enable_dove: bool=False, retention_ratio: float=0.25, compression_variant: str='dove', expansion: float=1.25, pruning_layer: int=20, llm_retention_ratio: float=0.3, **kwargs) -> None:
        super().__init__()
        assert kwargs == {}, f'Unexpected kwargs: {kwargs}'
        valid_attn_implementations = [None, 'flash_attention_2', 'sdpa', 'eager']
        if attn_implementation not in valid_attn_implementations:
            raise ValueError(f'attn_implementation must be one of {valid_attn_implementations}, got {attn_implementation}')
        self.use_custom_video_loader = use_custom_video_loader
        self.fps = fps
        self.max_image_size = max_image_size
        if self.max_image_size and (not self.use_custom_video_loader):
            raise ValueError('max_image_size is only applicable if use_custom_video_loader is True')
        accelerator = Accelerator()
        self.accelerator = accelerator
        if accelerator.num_processes > 1:
            self._device = torch.device(f'cuda:{accelerator.local_process_index}')
            self.device_map = f'cuda:{accelerator.local_process_index}'
        else:
            self._device = torch.device(device)
            self.device_map = device_map if device_map else device
        model_kwargs = {'dtype': 'bfloat16', 'device_map': self.device_map}
        if attn_implementation is not None:
            model_kwargs['attn_implementation'] = attn_implementation
        match = re.search('A\\d+B', pretrained)
        model_fn = Qwen3VLMoeForConditionalGeneration if match else Qwen3VLForConditionalGeneration
        self._model = model_fn.from_pretrained(pretrained, **model_kwargs)
        if enable_dove:
            from dove import dove
            self._model = dove(model=self._model, retention_ratio=retention_ratio, expansion=expansion, compression_variant=compression_variant, pruning_layer=pruning_layer, llm_retention_ratio=llm_retention_ratio)
        self._model.eval()
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.total_pixels = total_pixels
        self.max_num_frames = max_num_frames
        if reasoning_prompt:
            self.reasoning_prompt = reasoning_prompt.replace('\\n', '\n')
        else:
            self.reasoning_prompt = None
        self.processor = AutoProcessor.from_pretrained(pretrained, max_pixels=max_pixels, min_pixels=min_pixels)
        self._tokenizer = AutoTokenizer.from_pretrained(pretrained)
        self.system_prompt = system_prompt
        self.interleave_visuals = interleave_visuals
        self._config = self.model.config
        self._max_length = kwargs.get('max_length', 2048)
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache
        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [DistributedType.FSDP, DistributedType.MULTI_GPU], 'Unsupported distributed type provided. Only DDP and FSDP are supported.'
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f'Using {accelerator.num_processes} devices with data parallelism')
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        if hasattr(self, 'accelerator'):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError('Loglikelihood is not implemented for Qwen2.5_VL')

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def _build_video_kwargs(self) -> dict:
        video_kwargs = {'max_pixels': self.max_pixels, 'min_pixels': self.min_pixels}
        if self.total_pixels is not None:
            video_kwargs['total_pixels'] = self.total_pixels
        if self.fps is not None:
            video_kwargs['fps'] = self.fps
            video_kwargs['max_frames'] = int(self.max_num_frames)
        else:
            video_kwargs['nframes'] = int(self.max_num_frames)
        return video_kwargs

    def _build_current_gen_kwargs(self, gen_kwargs: dict) -> dict:
        current_gen_kwargs = {'max_new_tokens': 128, 'temperature': 0.0, 'top_p': None, 'num_beams': 1, **gen_kwargs}
        if current_gen_kwargs['temperature'] > 0:
            current_gen_kwargs['do_sample'] = True
        else:
            current_gen_kwargs['do_sample'] = False
            current_gen_kwargs['temperature'] = None
            current_gen_kwargs['top_p'] = None
        return current_gen_kwargs

    def _preprocess_chunk(self, chunk):
        contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
        task = task[0]
        split = split[0]
        visual_list = [doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id]
        gen_kwargs = all_gen_kwargs[0]
        until = gen_kwargs.get('until', [self.tokenizer.decode(self.eot_token_id)])
        if isinstance(until, str):
            until = [until]
        elif not isinstance(until, list):
            raise ValueError(f"Expected `gen_kwargs['until']` to be of type Union[str, list], but got {type(until)}")
        until = [item for item in until if item != '\n\n']
        if isinstance(contexts, tuple):
            contexts = list(contexts)
        contexts = [context.replace('<image>', '') for context in contexts]
        video_paths_to_release = []
        batched_messages = []
        base_video_kwargs = self._build_video_kwargs()
        for idx, context in enumerate(contexts):
            message = [{'role': 'system', 'content': self.system_prompt}]
            if self.reasoning_prompt:
                context = context.strip() + self.reasoning_prompt
                contexts[idx] = context
            processed_visuals = []
            if visual_list[idx] is not None:
                for visual in visual_list[idx]:
                    if isinstance(visual, str) and visual.lower().endswith(VIDEO_SUFFIXES):
                        video_paths_to_release.append(visual)
                        processed_visuals.append({'type': 'video', 'video': visual, **base_video_kwargs})
                    elif isinstance(visual, Image.Image):
                        processed_visuals.append({'type': 'image', 'image': visual, 'max_pixels': self.max_pixels, 'min_pixels': self.min_pixels})
            if self.interleave_visuals is False:
                message.append({'role': 'user', 'content': processed_visuals + [{'type': 'text', 'text': context}]})
            else:
                image_placeholders = re.findall('<image \\d+>', context)
                content_parts = []
                text_parts = re.split('<image \\d+>', context)
                if text_parts[0]:
                    content_parts.append({'type': 'text', 'text': text_parts[0]})
                for image_pos, placeholder in enumerate(image_placeholders):
                    image_idx = int(re.search('<image (\\d+)>', placeholder).group(1)) - 1
                    image_idx = min(image_idx, len(processed_visuals) - 1) if processed_visuals else 0
                    if processed_visuals and image_idx < len(processed_visuals):
                        content_parts.append(processed_visuals[image_idx])
                    if image_pos + 1 < len(text_parts) and text_parts[image_pos + 1]:
                        content_parts.append({'type': 'text', 'text': text_parts[image_pos + 1]})
                message.append({'role': 'user', 'content': content_parts})
            batched_messages.append(message)
        texts = self.processor.apply_chat_template(batched_messages, tokenize=False, add_generation_prompt=True)
        while True:
            try:
                image_inputs, video_inputs, processed_video_kwargs = process_vision_info(batched_messages, return_video_kwargs=True, image_patch_size=16, return_video_metadata=True)
                break
            except ValueError as exc:
                fallback_nframes = _parse_qwen_nframes_limit(exc)
                if fallback_nframes is None:
                    raise
                _set_video_frame_limit(batched_messages, fallback_nframes)
        processed_video_kwargs.pop('nframes', None)
        processed_video_kwargs.pop('max_frames', None)
        video_metadata = None
        if video_inputs is not None and len(video_inputs) > 0 and isinstance(video_inputs[0], tuple):
            video_inputs, video_metadata = zip(*video_inputs)
            video_inputs = list(video_inputs)
            video_metadata = list(video_metadata)
        processor_kwargs = {'text': texts, 'images': image_inputs, 'videos': video_inputs, 'padding': True, 'return_tensors': 'pt', 'do_resize': False, **processed_video_kwargs}
        if self.batch_size > 1:
            processor_kwargs['padding_side'] = 'left'
        if video_metadata is not None:
            processor_kwargs['video_metadata'] = video_metadata
        inputs = self.processor(**processor_kwargs)
        if self.device_map == 'auto':
            inputs = inputs.to('cuda')
        else:
            inputs = inputs.to(self.device)
        frame_timing = _qwen_frame_timing(video_metadata)
        return (inputs, contexts, gen_kwargs, until, video_paths_to_release, frame_timing)

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            toks = self.tokenizer.encode(x[0])
            return (-len(toks), x[0])
        pbar = tqdm(total=len(requests), disable=self.rank != 0, desc='Model Responding')
        preserve_order = os.environ.get('LMMS_EVAL_PRESERVE_REQUEST_ORDER', '1').lower() not in {'0', 'false', 'no'}
        if preserve_order:
            request_args = [reg.args for reg in requests]
            chunks = [request_args[i:i + self.batch_size] for i in range(0, len(request_args), self.batch_size)]
            re_ords = None
        else:
            re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
            chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        if self.rank == 0 and os.environ.get('LMMS_EVAL_DEBUG_ORDER', '0').lower() in {'1', 'true', 'yes'}:
            eval_logger.info(f'Qwen3_VL generate_until file={__file__} preserve_order={preserve_order} requests={len(requests)} chunks={len(chunks)} batch_size={self.batch_size}')
        for chunk in chunks:
            inputs, contexts, gen_kwargs, until, video_paths_to_release, frame_timing = self._preprocess_chunk(chunk)
            _, _, _, doc_ids, tasks, splits = zip(*chunk)
            task = tasks[0]
            split = splits[0]
            sample_doc = self.task_dict[task][split][doc_ids[0]]
            current_gen_kwargs = self._build_current_gen_kwargs(gen_kwargs)
            pad_token_id = self.tokenizer.pad_token_id
            runtime_config = _publish_frame_timing(self.model, frame_timing)
            _publish_dove_sample(runtime_config, sample_doc, doc_ids[0], contexts[0], task)
            try:
                cont = self.model.generate(**inputs, eos_token_id=self.tokenizer.eos_token_id, pad_token_id=pad_token_id, do_sample=current_gen_kwargs['do_sample'], temperature=current_gen_kwargs['temperature'], top_p=current_gen_kwargs['top_p'], num_beams=current_gen_kwargs['num_beams'], max_new_tokens=current_gen_kwargs['max_new_tokens'], use_cache=self.use_cache)
            finally:
                _clear_dove_sample(runtime_config)
                _clear_frame_timing(runtime_config)
            generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, cont)]
            answers = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            del inputs, cont, generated_ids_trimmed
            for i, ans in enumerate(answers):
                for term in until:
                    if len(term) > 0:
                        ans = ans.split(term)[0]
                answers[i] = ans
            for ans, context in zip(answers, contexts):
                clean_ans = parse_reasoning_model_answer(ans)
                res.append(clean_ans)
                self.cache_hook.add_partial('generate_until', (context, gen_kwargs), clean_ans)
                pbar.update(1)
            if video_paths_to_release:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                _release_video_file_cache(video_paths_to_release)
                gc.collect()
        if re_ords is not None:
            res = re_ords.get_original(res)
        pbar.close()
        return res

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError('TODO: Implement multi-round generation')
