"""Backend Transformers local, plantilla oficial, contexto estricto y medidas CUDA."""
from __future__ import annotations

from copy import deepcopy
import gc
import hashlib
import random
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BatchEncoding

from src.segmentation import force_prompt
from src.transformations.core import require


def resolve_device(requested: str) -> str:
    """Resuelve el dispositivo de cómputo a usar.

    Args:
        requested: ``auto``, ``cpu`` o ``cuda``.

    Returns:
        ``cuda`` o ``cpu``; con ``auto`` elige ``cuda`` si está disponible.

    Raises:
        ValueError: Si el dispositivo es desconocido o se pide ``cuda`` sin que esté disponible.
    """
    require(requested in {'auto', 'cpu', 'cuda'}, 'Dispositivo desconocido')
    if requested == 'cuda':
        require(torch.cuda.is_available(), 'CUDA solicitada pero no disponible')
    return ('cuda' if torch.cuda.is_available() else 'cpu') if requested == 'auto' else requested


class TransformersBackend:
    """Backend local de Hugging Face Transformers con decodificación determinista (voraz).

    Usa la plantilla oficial de chat del tokenizador, rechaza entradas que no caben en el contexto configurado
    y mide tiempos y memoria CUDA por generación. Cumple el protocolo ``Backend``.

    Attributes:
        config: Configuración de ejecución recibida.
        device: Dispositivo resuelto (``cpu`` o ``cuda``).
        tokenizer: Tokenizador del modelo.
        model: Modelo causal en modo evaluación, sin gradientes.
        generation: Configuración de generación fijada (sin muestreo, un solo haz).
        metadata: Metadatos de modelo, plantilla, tokenizador y entorno para el diario.
        load_seconds: Segundos que tardó la carga del modelo.
    """
    def __init__(self, model: dict[str, str], config: dict[str, Any], *, allow_download: bool = False) -> None:
        """Carga tokenizador y modelo, fija semillas y configuración de generación, y registra metadatos.

        Args:
            model: Modelo a cargar: ``id``, ``revision`` y, opcionalmente, ``cuda_dtype`` (``float16`` por defecto o
                ``bfloat16``).
            config: Configuración de ejecución (``device``, ``seed``, ``attention_implementation``,
                ``max_new_tokens``, ``max_context_tokens``, ``prompt``, ``chat_template_kwargs``).
            allow_download: Si es False, solo se usan archivos locales de Hugging Face.

        Raises:
            ValueError: Si el dispositivo no es válido o no está disponible, si el tokenizador no trae plantilla de
                chat o si el modelo no soporta ``max_context_tokens``.
        """
        self.config = config
        self.device = resolve_device(config['device'])
        random.seed(config['seed'])
        np.random.seed(config['seed'])
        torch.manual_seed(config['seed'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # float16 por defecto en GPU; bfloat16 solo si el modelo lo declara tras la comprobación §10.1.
        dtype = ({'float16': torch.float16, 'bfloat16': torch.bfloat16}[model.get('cuda_dtype', 'float16')]
                 if self.device == 'cuda' else torch.float32)
        kwargs = {'revision': model['revision'], 'local_files_only': not allow_download, 'trust_remote_code': False}
        self.tokenizer = AutoTokenizer.from_pretrained(model['id'], **kwargs)
        template = self.tokenizer.get_chat_template()
        require(bool(template), 'Falta la plantilla oficial de chat; no usar plantilla alternativa')
        start = time.perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(
            model['id'], **kwargs, torch_dtype=dtype, attn_implementation=config['attention_implementation'],
            use_safetensors=True,
        ).to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)
        if self.device == 'cuda':
            torch.cuda.synchronize()
        self.generation = deepcopy(self.model.generation_config)
        self.generation.do_sample = False
        self.generation.max_new_tokens = config['max_new_tokens']
        self.generation.num_beams = 1
        self.generation.num_return_sequences = 1
        self.generation.use_cache = True
        self.generation.temperature = 1.0
        self.generation.top_p = 1.0
        self.generation.top_k = 50
        self.generation.repetition_penalty = 1.0
        if self.generation.pad_token_id is None:
            self.generation.pad_token_id = self.tokenizer.eos_token_id
        position_limit = getattr(self.model.config, 'max_position_embeddings', config['max_context_tokens'])
        require(position_limit >= config['max_context_tokens'], 'El modelo no soporta el contexto configurado')
        self.metadata = {
            'model': model, 'device': self.device, 'dtype': str(dtype),
            'gpu': torch.cuda.get_device_name(0) if self.device == 'cuda' else None,
            'gpu_total_memory': torch.cuda.get_device_properties(0).total_memory if self.device == 'cuda' else None,
            'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
            'chat_template': template, 'chat_template_sha256': hashlib.sha256(template.encode('utf-8')).hexdigest(),
            'tokenizer_sha256': hashlib.sha256(self.tokenizer.backend_tokenizer.to_str().encode('utf-8')).hexdigest(),
            'generation_config': self.generation.to_dict(), 'attention_implementation': config['attention_implementation'],
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cudnn_benchmark': torch.backends.cudnn.benchmark, 'tf32': torch.backends.cuda.matmul.allow_tf32,
        }
        self.load_seconds = time.perf_counter() - start

    def generate(self, task: dict[str, Any]) -> dict[str, Any]:
        """Genera la respuesta a un problema con el prompt y la plantilla oficial de chat.

        Si la tarea trae ``forced_segmentation``, sustituye los tokens canónicos de los enteros indicados por los
        del esquema forzado. Si la entrada más ``max_new_tokens`` excede ``max_context_tokens``, no genera.

        Args:
            task: Tarea con ``problem`` y, opcionalmente, ``forced_segmentation`` (``scheme`` y ``spans``).

        Returns:
            Diccionario con los tokens de entrada y el hash del prompt, más ``status``. Con ``context_overflow``
            añade el motivo; con ``generated`` añade tokens y texto generados, ``finish_reason``, tiempos, tokens
            por segundo y picos de memoria CUDA.

        Raises:
            ValueError: Si la segmentación forzada no puede aplicarse (ver ``force_prompt``).
        """
        start = time.perf_counter()
        # Un único mensaje user evita diferencias de instrucciones entre brazos/datasets.
        message = self.config['prompt'] + task['problem']
        encoded = self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': message}], tokenize=True, add_generation_prompt=True,
            return_tensors='pt', return_dict=True, truncation=False,
            # Variables fijas de plantilla (p. ej. date_string): sin ellas Llama 3.2 usa la fecha del día.
            **self.config['chat_template_kwargs'],
        )
        ids = encoded['input_ids'][0].tolist()
        forced = {}
        if task.get('forced_segmentation') is not None:
            canonical_ids = ids
            ids, forced = force_prompt(self.tokenizer, self.config, message, task['forced_segmentation'], canonical_ids)
            encoded = BatchEncoding({'input_ids': torch.tensor([ids], dtype=torch.long),
                                     'attention_mask': torch.ones((1, len(ids)), dtype=torch.long)})
            forced['canonical_input_token_ids'] = canonical_ids
        base = {'input_tokens': len(ids), 'input_token_ids': ids,
                'prompt_sha256': hashlib.sha256(message.encode('utf-8')).hexdigest(), **forced}
        if len(ids) + self.config['max_new_tokens'] > self.config['max_context_tokens']:
            return {**base, 'status': 'context_overflow', 'generation_attempted': False,
                    'reason': 'input_plus_reserved_output_exceeds_total_context'}
        encoded = encoded.to(self.device)
        tokenization_seconds = time.perf_counter() - start
        if self.device == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**encoded, generation_config=self.generation)
        if self.device == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        allocated = torch.cuda.max_memory_allocated() if self.device == 'cuda' else None
        reserved = torch.cuda.max_memory_reserved() if self.device == 'cuda' else None
        generated = output[0, len(ids):].tolist()
        eos = self.generation.eos_token_id
        eos_ids = [eos] if isinstance(eos, int) else (eos or [])
        eos_reached = bool(generated and generated[-1] in eos_ids)
        return {**base, 'status': 'generated', 'generation_attempted': True,
                'output_token_ids': generated, 'output_tokens': len(generated),
                'text': self.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                'finish_reason': 'eos' if eos_reached else 'length_or_other_stop',
                'reached_token_limit': len(generated) >= self.config['max_new_tokens'],
                'generation_seconds': elapsed, 'tokenization_and_transfer_seconds': tokenization_seconds,
                'tokens_per_second': len(generated)/elapsed if elapsed > 0 else None,
                'peak_cuda_allocated_bytes': allocated, 'peak_cuda_reserved_bytes': reserved,
                'model_load_seconds': self.load_seconds}

    def close(self) -> None:
        """Libera el modelo y vacía la caché de CUDA si se usó GPU."""
        del self.model
        gc.collect()
        if self.device == 'cuda':
            torch.cuda.empty_cache()
