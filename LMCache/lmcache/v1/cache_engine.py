# SPDX-License-Identifier: Apache-2.0
# Standard
from collections import defaultdict
from typing import (
    Any,
    Callable,
    Dict,
    Generator,
    List,
    Optional,
    Tuple,
    Union,
)
import asyncio
import gc
import multiprocessing
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# Third Party
import torch

# First Party
from lmcache.config import LMCacheEngineMetadata
from lmcache.logging import init_logger
from lmcache.observability import LMCacheStatsLogger, LMCStatsMonitor
from lmcache.usage_context import InitializeUsageContext
from lmcache.utils import CacheEngineKey, _lmcache_nvtx_annotate
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.event_manager import EventManager, EventType
from lmcache.v1.gpu_connector import (
    GPUConnectorInterface,
    SGLangLayerwiseGPUConnector,
    VLLMBufferLayerwiseGPUConnector,
    VLLMPagedMemLayerwiseGPUConnector,
)
from lmcache.v1.memory_management import CuFileMemoryAllocator  # noqa: E501
from lmcache.v1.memory_management import (  # noqa: E501
    MemoryAllocatorInterface,
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
    MixedMemoryAllocator,
    PagedTensorMemoryAllocator,
    TensorMemoryObj,
)
from lmcache.v1.storage_backend.storage_manager import StorageManager
from lmcache.v1.system_detection import NUMADetector, NUMAMapping
from lmcache.v1.token_database import (
    ChunkedTokenDatabase,
    SegmentTokenDatabase,
    TokenDatabase,
)

# Liang: 导入 TP group 用于跨 TP ranks 的同步
try:
    from vllm.distributed.parallel_state import (
        get_tp_group,
        get_tensor_model_parallel_world_size,
    )
    _HAS_TP_GROUP = True
except ImportError:
    _HAS_TP_GROUP = False
    logger_temp = init_logger(__name__)
    logger_temp.warning("Failed to import TP group utilities, TP synchronization will be disabled")

logger = init_logger(__name__)


class CacheEngineEndSignal:
    pass


class LMCacheEngine:
    """The main class for the cache engine.

    When storing the KV caches into the cache engine, it takes GPU KV
    caches from the serving engine and convert them into MemoryObjs that
    resides in the CPU. The MemoryObjs are then being stored into the
    StorageBackends in an asynchronous manner.

    When retrieving the KV caches from the cache engine, it fetches the
    MemoryObjs from the StorageBackends and convert them into GPU KV caches
    by GPUConnectors specialized for the serving engine.

    It also supports prefetching the KV caches from the StorageBackends.
    It relies on the StorageBackends to manage the requests of prefetching
    and real retrieval and avoid the conflicts.
    """

    def __init__(
        self,
        config: LMCacheEngineConfig,
        metadata: LMCacheEngineMetadata,
        token_database: TokenDatabase,
        gpu_connector: GPUConnectorInterface,
        broadcast_fn: Callable[[torch.Tensor, int], None],
        broadcast_object_fn: Callable[[Any, int], Any],
    ):
        logger.info(f"Creating LMCacheEngine with config: {config}")
        self.config = config
        self.metadata = metadata
        self.token_database = token_database
        self.gpu_connector = gpu_connector
        self.broadcast_fn = broadcast_fn
        self.broadcast_object_fn = broadcast_object_fn
        # save_only_first_rank only works when use mla
        self.save_only_first_rank = (
            self.config.get_extra_config_value("save_only_first_rank", metadata.use_mla)
            and metadata.use_mla
        )

        if self.save_only_first_rank:
            self.broadcast_stream = (
                self.gpu_connector.load_stream
                if hasattr(self.gpu_connector, "load_stream")
                else torch.cuda.Stream()
            )

        self.enable_controller = config.enable_controller

        # NOTE: Unix systems use fork by default
        multiprocessing.set_start_method("spawn", force=True)

        # avoid circular import
        # First Party
        from lmcache.v1.cache_controller import LMCacheWorker

        self.lmcache_worker: Optional[LMCacheWorker] = None
        if self.enable_controller:
            self.lmcache_worker = LMCacheWorker(config, metadata, self)

        self.async_loading = config.enable_async_loading
        self.event_manager = EventManager()

        self.storage_manager = StorageManager(
            config,
            metadata,
            # self.memory_allocator,
            event_manager=self.event_manager,
            lmcache_worker=self.lmcache_worker,
        )

        # HACK: remove this in the future
        # NOTE (Jiayi): This is currently used to support
        # dropping the kv cache from the buffer in PD backend
        # at decoder.
        self.remove_after_retrieve = config.enable_pd and config.pd_role == "receiver"

        self.use_layerwise = config.use_layerwise
        self.num_layers = metadata.kv_shape[0]
        if self.use_layerwise:
            if config.enable_blending:
                self.fmt = MemoryFormat.KV_2TD
            else:
                self.fmt = MemoryFormat.KV_T2D

        # NOTE(ApostaC): we haven't support lookup-cache yet
        self.lookup_cache: dict[CacheEngineKey, Any] = {}

        # lookup_id -> [pinned keys]
        self.lookup_pins: dict[str, list] = defaultdict(list)

        InitializeUsageContext(config.to_original_config(), metadata)
        self.stats_monitor = LMCStatsMonitor.GetOrCreate()

        self.post_inited = False

        # Whether to force store to wait if no CPU buffer is available
        self.force_store_wait = config.extra_config and config.extra_config.get(
            "force_store_wait", False
        )

        # Liang: 添加KVCodec video decoding thread pool管理
        # Get max_workers from config, default to 5
        # TODO(Jinghan): 如果不好，可以改成6
        self.kvcodec_max_workers = config.extra_config.get(
            "kvcodec_max_workers", 5
        ) if config.extra_config else 5
        self.kvcodec_thread_pool = ThreadPoolExecutor(
            max_workers=self.kvcodec_max_workers,
            thread_name_prefix="kvcodec_decoder"
        )
        logger.info(f"Created KVCodec thread pool with max_workers={self.kvcodec_max_workers}")

        # Liang: 初始化serializer/deserializer缓存（仅在初始化时执行一次）
        # 优先使用RemoteBackend中已经创建好的serializer/deserializer，避免重复初始化
        self._serializer_cache = {}
        self._deserializer_cache = {}
        
        # 从RemoteBackend获取已创建的serializer/deserializer
        remote_backend = self.storage_manager.storage_backends.get("RemoteBackend")
        if remote_backend is not None and hasattr(remote_backend, 'deserializer'):
            # 直接使用RemoteBackend中已经创建的serializer/deserializer
            if self.config.remote_serde is not None:
                self._serializer_cache[self.config.remote_serde] = remote_backend.serializer
                self._deserializer_cache[self.config.remote_serde] = remote_backend.deserializer
                logger.info(f"Using serializer/deserializer from RemoteBackend for method: {self.config.remote_serde}")
        
        # 为了向后兼容，保留remote_deserializer属性
        self.remote_deserializer = self._deserializer_cache.get(self.config.remote_serde) if self.config.remote_serde else None

        gc.collect()
        if not config.py_enable_gc:
            gc.disable()

    def _get_serializer(self, method: str):
        """获取指定method的serializer，如果不存在则创建并缓存"""
        if method not in self._serializer_cache:
            from lmcache.v1.storage_backend.naive_serde import CreateSerde
            serializer, _ = CreateSerde(method, self.metadata, self.config)
            self._serializer_cache[method] = serializer
            logger.info(f"Created and cached serializer for method: {method}")
        return self._serializer_cache[method]
    
    def _get_deserializer(self, method: str):
        """获取指定method的deserializer，如果不存在则创建并缓存"""
        if method not in self._deserializer_cache:
            from lmcache.v1.storage_backend.naive_serde import CreateSerde
            _, deserializer = CreateSerde(method, self.metadata, self.config)
            self._deserializer_cache[method] = deserializer
            logger.info(f"Created and cached deserializer for method: {method}")
        return self._deserializer_cache[method]

    def post_init(self, **kwargs) -> None:
        if "async_lookup_server" in kwargs:
            self.async_lookup_server = kwargs.pop("async_lookup_server")
            self.storage_manager.post_init(async_lookup_server=self.async_lookup_server)
        if not self.post_inited:
            logger.info("Post-initializing LMCacheEngine")
            self.gpu_connector.initialize_kvcaches_ptr(**kwargs)
            self.post_inited = True

    @_lmcache_nvtx_annotate
    @torch.inference_mode()
    def store(
        self,
        tokens: Optional[Union[torch.Tensor, list[int]]] = None,
        hashes: Optional[List[int]] = None,
        offsets: Optional[List[int]] = None,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        """Store the tokens/hashes and mask into the cache engine.

        :param Optional[torch.Tensor] tokens: The tokens of the corresponding KV caches.

        :param Optional[List[int]] hashes: The hashes of the corresponding KV caches.

        :param Optional[torch.Tensor] mask: The mask for the tokens. Should
            have the same length as tokens. And the mask should ALWAYS be like
            FFFFFTTTTTTT, where True means the tokens needs to be matched,
            and the Falses will ALWAYS be at the PREFIX of the tensor.

        :param **kwargs: The additional arguments for the storage backend which
            will be passed into the gpu_connector.
            Should include KV cache specific information (e.g., paged KV buffer
            and the page tables).

        :raises: ValueError if the number of Falses in the mask is not a
            multiple of the chunk size.
        """
        if self._is_passive():
            logger.debug(f"rank={self.metadata.worker_id} ignore store")
            return

        if mask is not None:
            num_to_store_tokens = torch.sum(mask).item()
        elif tokens is not None:
            num_to_store_tokens = len(tokens)
        elif hashes is not None:
            assert offsets is not None, (
                "Offsets should be set when hashes are provided during store"
            )
            num_to_store_tokens = sum(offsets)
            kwargs["slot_mapping"] = torch.tensor(
                kwargs["slot_mapping"], dtype=torch.long, device="cuda"
            )

        assert tokens is not None or hashes is not None, (
            "Either 'tokens' or 'hashes' must be provided."
        )

        monitor_req_id = self.stats_monitor.on_store_request(num_to_store_tokens)

        starts = []
        ends = []
        keys = []
        memory_objs = []

        offload_time = 0.0
        put_time = 0.0
        tot_kv_size = 0
        tot_token_num = 0
        t = time.perf_counter()

        request_configs = kwargs.get("request_configs")
        if request_configs is not None and len(request_configs) != 0:
            assert isinstance(request_configs, dict)

        for start, end, key in self.token_database.process_tokens(
            tokens,
            hashes,
            offsets,
            mask,
            request_configs=request_configs,
        ):
            assert isinstance(key, CacheEngineKey)
            # Allocate the memory object
            num_tokens = end - start
            kv_shape = self.gpu_connector.get_shape(num_tokens)
            kv_dtype = self.metadata.kv_dtype

            # TODO (Jiayi): should be batched in the future
            memory_obj = self.storage_manager.allocate(
                kv_shape,
                kv_dtype,
                busy_loop=self.force_store_wait,
            )
            if memory_obj is None:
                logger.warning(
                    "Local cpu memory under pressure so"
                    " choosing to not store the KV cache."
                )
                break

            starts.append(start)
            ends.append(end)
            keys.append(key)
            memory_objs.append(memory_obj)
            tot_kv_size += memory_obj.get_size()
            tot_token_num += num_tokens

        # memory_objs might be empty, directly return to avoid sending tokens
        if not memory_objs:
            return
        self.gpu_connector.batched_from_gpu(memory_objs, starts, ends, **kwargs)
        offload_time += time.perf_counter() - t

        t = time.perf_counter()

        transfer_spec = kwargs.get("transfer_spec", None)
        self.storage_manager.batched_put(keys, memory_objs, transfer_spec=transfer_spec)
        put_time += time.perf_counter() - t

        tot_time = offload_time + put_time

        logger.info(
            "Stored %d out of total %d tokens. size: %.4f gb, cost %.4f ms, "
            "throughput: %.4f GB/s; offload_time: %.4f ms, put_time: %.4f ms",
            tot_token_num,
            num_to_store_tokens,
            tot_kv_size / 1024**3,
            tot_time * 1000,
            tot_kv_size / tot_time / 1024**3,
            offload_time * 1000,
            put_time * 1000,
        )

        self.stats_monitor.on_store_finished(monitor_req_id, tot_token_num)

    @_lmcache_nvtx_annotate
    @torch.inference_mode()
    def store_layer(
        self,
        tokens: Union[torch.Tensor, list[int]],
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Generator[None, None, None]:
        """
        Store the KV cache in a layerwise manner.

        :param torch.Tensor tokens: The tokens of the corresponding KV caches.

        :param Optional[torch.Tensor] mask: The mask for the tokens. Should
            have the same length as tokens. And the mask should ALWAYS be like
            FFFFFTTTTTTT, where True means the tokens needs to be matched.

        :param **kwargs: The additional arguments for the storage backend which
            will be passed into the gpu_connector.

        return: A generator that yields None. In the first iteration, the
            generator allocates the memory objects for all layers and moves
            the KV cache of the first layer from GPU to CPU. In the next
            iterations, it moves the KV cache of layer i from GPU to the memory
            objects (on CPU) and puts the memory objects of layer i-1 to the
            storage backends. In the last iteration, it puts the memory objects
            of the last layer to the storage backends.
        """

        if mask is not None:
            num_to_store_tokens = torch.sum(mask).item()
        else:
            num_to_store_tokens = len(tokens)
        monitor_req_id = self.stats_monitor.on_store_request(num_to_store_tokens)

        starts = []
        ends = []
        keys = []
        memory_objs = []
        tot_token_num = 0
        kv_dtype = self.metadata.kv_dtype
        request_configs = kwargs.get("request_configs")
        if request_configs is not None and len(request_configs) != 0:
            assert isinstance(request_configs, dict)

        for start, end, key in self.token_database.process_tokens(
            tokens=tokens, mask=mask, request_configs=request_configs
        ):
            assert isinstance(key, CacheEngineKey)

            keys_multi_layer = key.split_layers(self.num_layers)
            # Only check the first layer
            if self.storage_manager.contains(keys_multi_layer[0]):
                continue

            # Allocate the memory object
            num_tokens = end - start
            kv_shape_single_layer = self.gpu_connector.get_shape(num_tokens)

            memory_objs_multi_layer = self.storage_manager.batched_allocate(
                kv_shape_single_layer,
                kv_dtype,
                batch_size=self.num_layers,
                fmt=self.fmt,
                busy_loop=self.force_store_wait,
            )

            if memory_objs_multi_layer is None:
                logger.warning(
                    "Local cpu memory under pressure so"
                    " choosing to not store the KV cache."
                )
                break

            starts.append(start)
            ends.append(end)
            keys.append(keys_multi_layer)
            memory_objs.append(memory_objs_multi_layer)
            tot_token_num += num_tokens

        if keys:
            # Transpose the keys and memory objects into layer major format
            memory_objs = [list(row) for row in zip(*memory_objs, strict=False)]
            keys = [list(row) for row in zip(*keys, strict=False)]

            assert isinstance(
                self.gpu_connector,
                (
                    VLLMPagedMemLayerwiseGPUConnector,
                    VLLMBufferLayerwiseGPUConnector,
                    SGLangLayerwiseGPUConnector,
                ),
            )

            mem_obj_generator = self.gpu_connector.batched_from_gpu(
                memory_objs, starts, ends, **kwargs
            )

            next(mem_obj_generator)

            for layer_id in range(self.num_layers):
                yield
                next(mem_obj_generator)
                self.storage_manager.batched_put(keys[layer_id], memory_objs[layer_id])
        else:
            # If no cache are found, we still need to yield to avoid
            # `StopIteration`
            for layer_id in range(self.num_layers):
                yield

        self.stats_monitor.on_store_finished(monitor_req_id, tot_token_num)
        logger.debug(f"Stored {tot_token_num} out of total {len(tokens)} tokens")
        yield

    @_lmcache_nvtx_annotate
    @torch.inference_mode()
    def retrieve(
        self,
        tokens: Union[torch.Tensor, list[int]],
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Retrieve the KV caches from the cache engine. And put the retrieved
        KV cache to the serving engine via the GPU connector.

        :param torch.Tensor tokens: The tokens of the corresponding KV caches.

        :param Optional[torch.Tensor] mask: The mask for the tokens. Should
            have the same length as tokens. And the mask should ALWAYS be like
            FFFFFTTTTTTT, where True means the tokens needs to be matched,
            and the Falses will ALWAYS be at the PREFIX of the tensor.

        :param **kwargs: The additional arguments for the storage backend which
            will be passed into the gpu_connector.
            Should include KV cache specific information (e.g., paged KV buffer
            and the page tables).

        :return: the boolean mask indicating which tokens are retrieved. The
            length of the mask should be the same as the tokens. On CPU.

        :raises: ValueError if the number of Falses in the mask is not a
            multiple of the chunk size.
        """
        tot_kv_size = 0
        t = time.perf_counter()

        if mask is not None:
            num_required_tokens = torch.sum(mask).item()
        else:
            num_required_tokens = len(tokens)
        monitor_req_id = self.stats_monitor.on_retrieve_request(num_required_tokens)

        ret_mask = torch.zeros(len(tokens), dtype=torch.bool, device="cpu")

        reordered_chunks: List[Tuple[CacheEngineKey, MemoryObj, int, int]] = []
        if not self._is_passive():
            if self.async_loading:
                reordered_chunks, tot_kv_size = self._async_process_tokens_internal(  # noqa: E501
                    tokens,
                    mask,
                    ret_mask,
                    **kwargs,
                )
            else:
                reordered_chunks, tot_kv_size = self._process_tokens_internal(
                    tokens,
                    mask,
                    ret_mask,
                    **kwargs,
                )
        if self.save_only_first_rank:
            with torch.cuda.stream(self.broadcast_stream):
                self._broadcast_or_receive_memory_objs(
                    reordered_chunks,
                    ret_mask,
                )

            # if self.gpu_connector has load_stream, self.broadcast_stream is equals
            # to self.gpu_connector.load_stream, the broadcast and to_gpu operation
            # will execute sequentially within the stream.
            # if self.gpu_connector does not have load_stream, self.broadcast_stream
            # is created by torch.cuda.Stream(), we need to synchronize broadcast
            # operation, and then process to_cpu operation.
            if not hasattr(self.gpu_connector, "load_stream"):
                self.broadcast_stream.synchronize()

        # NOTE(Jiayi): memory_obj doesn't have to be a pinned
        # cpu tensor for the sake of performance.
        # For example, disk->gpu is faster than disk->cpu->gpu.
        # RDMA is another example.
        # Liang: 已将batched_to_gpu移动到_process_tokens_internal中，
        # 在每次batched_get后立即传输，以减少显存占用峰值

        # TODO(Jiayi): Remove the following for loop with batched operations
        # TODO(Jiayi): Need to refactor the `remove_after_retrieve` logic.
        for key, memory_obj, _, _ in reordered_chunks:
            if self.remove_after_retrieve and not self._is_passive():
                self.storage_manager.remove(key)
            memory_obj.ref_count_down()

        onload_time = time.perf_counter() - t

        retrieved_tokens = torch.sum(ret_mask)
        self.stats_monitor.on_retrieve_finished(monitor_req_id, retrieved_tokens)
        logger.info(
            "Retrieved %d out of %d required tokens (from %d total tokens)."
            " size: %.4f gb,"
            " cost %.4f ms, throughput: %.4f GB/s;",
            retrieved_tokens,
            num_required_tokens,
            len(tokens),
            tot_kv_size / 1024**3,
            onload_time * 1000,
            tot_kv_size / onload_time / 1024**3 if onload_time > 0 else 0,
        )
        return ret_mask

    # TODO(Liang): 修改成动态调度，根据当前请求，动态调整worker数量
    def _kvcodec_scheduler(self, num_videos: int) -> int:
        """KVCodec decoding scheduler to determine how many workers to use.
        
        Args:
            num_videos: Total number of videos to decode
            
        Returns:
            Number of workers to use for this request
        """
        # Simple scheduling strategy: use min(num_videos, max_workers)
        # This ensures we don't create more workers than needed
        num_workers = min(num_videos, self.kvcodec_max_workers)
        logger.debug(f"KVCodec scheduler: {num_videos} videos, using {num_workers} workers")
        return num_workers

    # Liang: add kvcodec support for async layerwise retrieval
    @_lmcache_nvtx_annotate
    @torch.inference_mode()
    def retrieve_kvcodec(
        self,
        tokens: Union[torch.Tensor, list[int]],
        mask: Optional[torch.Tensor] = None,
        req_id: Optional[str] = None,
        first_layer_callback: Optional[Callable[[str], None]] = None,
        deserialize_signal: Optional[Any] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Asynchronously retrieve KV caches layer by layer with kvcodec.
        
        This function retrieves complete memory objects (all layers) using the
        standard retrieve logic, then decodes and transfers them to GPU layer
        by layer in a background thread. Returns immediately after starting
        the background loading, and calls the callback after the first layer
        is completed.
        
        :param torch.Tensor tokens: The tokens of the corresponding KV caches.
        :param Optional[torch.Tensor] mask: The mask for the tokens.
        :param Optional[str] req_id: The request ID for tracking.
        :param Optional[Callable[[str], None]] first_layer_callback: Callback 
            function to be called after the first layer is loaded, with req_id 
            as parameter.
        :param deserialize_signal: Optional signal manager for pipeline inference
        :param **kwargs: Additional arguments for the storage backend and GPU connector.
        :return: The boolean mask indicating which tokens are retrieved.
        """
        # Initialize and set deserialize_signal and request_id for pipeline inference
        # These are managed as global state in forward_context module
        from vllm.forward_context import set_signal_for_layer, set_request_id
        
        # Set the signal and request_id for this retrieval
        set_signal_for_layer(deserialize_signal)
        set_request_id(req_id)
        logger.info(f"[PIPELINE] Setting signal for layer: {deserialize_signal}")
        if deserialize_signal is not None and req_id is not None:
            logger.info(f"[PIPELINE] Initialized pipeline signal for request {req_id}")
        
        t = time.perf_counter()
        if mask is not None:
            num_required_tokens = torch.sum(mask).item()
        else:
            num_required_tokens = len(tokens)
        monitor_req_id = self.stats_monitor.on_retrieve_request(num_required_tokens)

        ret_mask = torch.zeros(len(tokens), dtype=torch.bool, device="cpu")

        # Step 1: Process tokens to get keys and locations
        # We'll fetch data layer by layer in the background worker
        block_mapping: dict[str, list[tuple[CacheEngineKey, int, int]]] = defaultdict(list)
        
        if not self._is_passive():
            request_configs = kwargs.get("request_configs")
            if request_configs is not None and len(request_configs) != 0:
                assert isinstance(request_configs, dict)
            
            for start, end, key in self.token_database.process_tokens(
                tokens=tokens,
                mask=mask,
                request_configs=request_configs,
            ):
                assert isinstance(key, CacheEngineKey)
                
                location = self.storage_manager.contains(key)
                if location is None:
                    break
                
                ret_mask[start:end] = True
                block_mapping[location].append((key, start, end))

        if len(block_mapping) == 0:
            # No cache found
            retrieved_tokens = torch.sum(ret_mask)
            self.stats_monitor.on_retrieve_finished(monitor_req_id, retrieved_tokens)
            logger.info(
                f"Retrieved {retrieved_tokens} out of {num_required_tokens} "
                f"tokens (no cache found)"
            )
            return ret_mask

        # Step 2: Get deserializer to decode layers
        # Liang: 使用在__init__中初始化的deserializer，避免每次调用都重新创建
        assert self.remote_deserializer is not None, \
            "remote_deserializer should be initialized in __init__ when remote_serde is set"
        deserializer = self.remote_deserializer
        
        # Create event for first layer completion notification
        # 用于后台线程通知主线程"第一层完成"，主线程在此做TP同步后再通知调度器
        first_layer_ready_event = threading.Event()
        
        # Step 3: Define background worker for layerwise decoding and transfer
        def _layerwise_load_worker():
            try:
                # Since kvcodec packs 3 layers per video, we decode in groups of 3 layers
                layers_per_video = 3
                num_videos = (self.num_layers + layers_per_video - 1) // layers_per_video
                
                # Use scheduler to determine number of workers
                num_workers = self._kvcodec_scheduler(num_videos)
                
                logger.info(f"Starting layerwise decode for request {req_id}, "
                           f"{self.num_layers} layers, {num_videos} videos, "
                           f"using {num_workers} workers")
                
                # 定义处理单个chunk的函数
                def _process_single_chunk(video_idx: int, chunk_idx: int, chunk_data: tuple):
                    """处理单个video的单个chunk：解码并传输到GPU"""
                    try:
                        start_layer = video_idx * layers_per_video
                        end_layer = min(start_layer + layers_per_video, self.num_layers)
                        
                        key, videos_bytes, tensor_shape, max_key_tensor, max_value_tensor, reshape_params, start, end = chunk_data
                        
                        # logger.info(f"Processing chunk {chunk_idx} for video {video_idx}, layers {start_layer} to {end_layer-1} for request {req_id}")
                        
                        # 获取完整的slot_mapping（不能切片，因为token_indices是相对于原始序列的）
                        full_slot_mapping = kwargs.get('slot_mapping', None)
                        if full_slot_mapping is None:
                            logger.error("slot_mapping not found in kwargs")
                            raise ValueError("slot_mapping is required for direct decoding")
                        
                        # 准备直接解码到paged memory的参数
                        kv_cache_pointers = self.gpu_connector._initialize_pointers(
                            self.gpu_connector.kvcaches
                        )
                        page_buffer_size = self.gpu_connector.page_buffer_size
                        
                        # 由于现在是按层存储，每层数据已包含该层的 max tensor
                        # 不需要再切片，直接使用
                        max_key_for_video = max_key_tensor
                        max_value_for_video = max_value_tensor
                        
                        # Deserialize and directly decode to paged memory
                        decoded_mem_obj = deserializer.deserialize(
                            videos_bytes[0],
                            tensor_shape,
                            layer_start_idx=start_layer,
                            req_id=req_id,
                            deserialize_signal=deserialize_signal,
                            kv_cache_pointers=kv_cache_pointers,
                            slot_mapping=full_slot_mapping,
                            page_buffer_size=page_buffer_size,
                            max_key_tensor=max_key_for_video,
                            max_value_tensor=max_value_for_video,
                            reshape_params=reshape_params
                        )
                        
                        # Clean up the decoded memory object
                        if hasattr(decoded_mem_obj, 'ref_count_down'):
                            decoded_mem_obj.ref_count_down()
                        
                        return True
                        
                    except Exception as e:
                        logger.error(f"Error processing chunk {chunk_idx} for video {video_idx}: {e}", exc_info=True)
                        raise
                
                # 异步获取和处理数据
                t_fetch_start = time.perf_counter()
                
                async def _async_fetch_and_process():
                    """异步获取数据并立即提交到线程池处理"""
                    future_to_task = {}  # future -> (video_idx, chunk_idx, memory_obj)
                    chunk_idx = 0
                    num_chunks_per_video = {}  # 统计每个video有多少个chunks
                    
                    for location, blocks in block_mapping.items():
                        keys = [key for key, _, _ in blocks]
                        logger.info(f"[KVCODEC] Fetching data for {len(keys)} keys from {location}")
                        # Get raw serialized data from storage backend
                        backend = self.storage_manager.storage_backends.get(location)
                        
                        # 按顺序遍历每个key的每个layer
                        for key, start, end in blocks:
                            for layer_idx in range(num_videos):
                                # logger.info(f"[KVCODEC] Fetching data for key {key}, layer {layer_idx}")
                                
                                # 在线程池中执行同步的get操作
                                loop = asyncio.get_event_loop()
                                memory_obj = await loop.run_in_executor(
                                    None,  # 使用默认线程池
                                    backend.batched_get_serialized_layer,
                                    key,
                                    layer_idx
                                )
                                
                                if memory_obj is None:
                                    logger.warning(f"Failed to get memory object for key {key}, layer {layer_idx}")
                                    continue
                                
                                # 从 BytesBufferMemoryObj 获取序列化的 bytes 数据
                                serialized_data = memory_obj.raw_data
                                
                                # 反序列化得到视频列表、tensor shape、max tensors 和 reshape参数
                                videos_bytes, tensor_shape, max_key_tensor, max_value_tensor, reshape_params = deserializer._deserialize_videos_with_metadata(serialized_data)
                                
                                chunk_data = (key, videos_bytes, tensor_shape, max_key_tensor, max_value_tensor, reshape_params, start, end)
                                # logger.info(f"Successfully fetched serialized data for key {key} layer {layer_idx}, "
                                        #    f"max_key.shape={max_key_tensor.shape}, max_value.shape={max_value_tensor.shape}, "
                                        #    f"reshape_params={reshape_params}")
                                
                                # 立即提交到线程池进行解压缩
                                video_idx = layer_idx
                                future = self.kvcodec_thread_pool.submit(
                                    _process_single_chunk, 
                                    video_idx, 
                                    chunk_idx, 
                                    chunk_data
                                )
                                future_to_task[future] = (video_idx, chunk_idx, memory_obj)
                                
                                # 统计每个video的chunks数量
                                num_chunks_per_video[video_idx] = num_chunks_per_video.get(video_idx, 0) + 1
                                chunk_idx += 1
                    
                    return future_to_task, num_chunks_per_video
                
                # 运行异步获取和处理
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    future_to_task, num_chunks_per_video = loop.run_until_complete(_async_fetch_and_process())
                finally:
                    loop.close()
                
                t_fetch_end = time.perf_counter()
                logger.info(f"[PROFILE] Async fetch and submit completed, cost {(t_fetch_end - t_fetch_start) * 1000:.2f} ms")
                
                # 收集所有memory_objs用于后续清理
                memory_objs = [mem_obj for _, _, mem_obj in future_to_task.values()]
                
                if len(future_to_task) == 0:
                    logger.warning("No chunks were fetched and submitted")
                    return
                
                # 用于跟踪每个video的chunk完成情况
                from collections import Counter
                video_chunk_counter = Counter()
                video_chunk_lock = threading.Lock()
                completed_videos = set()  # 记录已完成的videos
                
                # 等待所有chunks完成，并按video粒度设置完成信号
                for future in as_completed(future_to_task.keys()):
                    video_idx, chunk_idx, _ = future_to_task[future]
                    try:
                        future.result()
                        
                        # 更新chunk计数器
                        with video_chunk_lock:
                            video_chunk_counter[video_idx] += 1
                            completed_chunks = video_chunk_counter[video_idx]
                            
                            # 如果当前video的所有chunks都完成了，记录到completed_videos
                            expected_chunks = num_chunks_per_video.get(video_idx, 0)
                            if completed_chunks == expected_chunks:
                                completed_videos.add(video_idx)
                            
                    except Exception as e:
                        logger.error(f"Chunk {chunk_idx} processing failed for video {video_idx}: {e}", exc_info=True)
                
                for video_idx in sorted(completed_videos):
                    start_layer = video_idx * layers_per_video
                    end_layer = min(start_layer + layers_per_video, self.num_layers)
                    
                    # 设置layer ready信号
                    for layer_id in range(start_layer, end_layer):
                        if deserialize_signal is not None and req_id is not None:
                            deserialize_signal.set_layer_ready(req_id, layer_id)
                            # logger.info(f"[PIPELINE] Layer {layer_id} ready on GPU (direct decode) for request {req_id}")
                        
                        # 对于第一个video的第一层，通知主线程（而不是直接调用callback）
                        # 主线程会在收到通知后做TP同步，然后再调用callback通知调度器
                        if (layer_id == 0 and video_idx == 0 and req_id is not None):
                            first_layer_ready_event.set()
                            logger.info(f"[PIPELINE] First layer completed, notifying main thread for request {req_id}")
                
                # Clean up serialized memory objects
                for memory_obj in memory_objs:
                    if self.remove_after_retrieve and not self._is_passive():
                        # Only remove after all videos are processed
                        pass
                    memory_obj.ref_count_down()
                
                # Clean up keys after all videos are processed
                if self.remove_after_retrieve and not self._is_passive():
                    for location, blocks in block_mapping.items():
                        keys = [key for key, _, _ in blocks]
                        for key in keys:
                            self.storage_manager.remove(key)
                
                # Log completion
                onload_time = time.perf_counter() - t
                retrieved_tokens = torch.sum(ret_mask)
                self.stats_monitor.on_retrieve_finished(
                    monitor_req_id, retrieved_tokens
                )
                logger.info(
                    "Retrieved %d out of %d required tokens (from %d total tokens)."
                    " cost %.4f ms;",
                    retrieved_tokens,
                    num_required_tokens,
                    len(tokens),
                    onload_time * 1000,
                )
                
            except Exception as e:
                logger.error(
                    f"Error in layerwise loading worker for request {req_id}: {e}",
                    exc_info=True,
                )
            finally:
                # Clean up pipeline signal and request_id after function completes
                from vllm.forward_context import set_signal_for_layer, set_request_id
                set_signal_for_layer(None)
                set_request_id(None)
                logger.info(f"[PIPELINE] Cleaned up pipeline signal and request_id for request {req_id}")
        
        # Step 4: Start background thread
        worker_thread = threading.Thread(
            target=_layerwise_load_worker,
            name=f"lmcache_kvcodec_loader_{req_id}",
            daemon=True,
        )
        worker_thread.start()
        
        # Step 5: Wait for first layer completion and do TP sync in main thread
        # 在主线程等待第一层完成，然后做TP同步，保证所有TP ranks都完成后再通知调度器
        if first_layer_callback is not None and req_id is not None:
            logger.info(f"[TP-SYNC] Main thread waiting for first layer completion for request {req_id}")
            # 等待后台线程完成第一层（设置超时避免无限等待）
            if first_layer_ready_event.wait(timeout=120.0):
                logger.info(f"[TP-SYNC] First layer completed, performing TP barrier for request {req_id}")
                # 在主线程做TP barrier，确保所有TP ranks都完成了第一层
                if _HAS_TP_GROUP:
                    try:
                        tp_size = get_tensor_model_parallel_world_size()
                        if tp_size > 1:
                            tp_group = get_tp_group()
                            logger.info(f"[TP-SYNC] Rank waiting at barrier for first layer (request {req_id})")
                            tp_group.barrier()
                            logger.info(f"[TP-SYNC] All TP ranks completed first layer, notifying scheduler for request {req_id}")
                    except Exception as e:
                        logger.warning(f"[TP-SYNC] Failed to perform TP barrier for request {req_id}: {e}")
                
                # TP同步完成后，调用callback通知调度器
                first_layer_callback(req_id)
                logger.info(f"[PIPELINE] First layer callback triggered after TP sync for request {req_id}")
            else:
                logger.error(f"[TP-SYNC] Timeout waiting for first layer completion for request {req_id}")
        
        return ret_mask

    @_lmcache_nvtx_annotate
    @torch.inference_mode()
    def retrieve_layer(
        self,
        tokens: Union[torch.Tensor, list[int]],
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Generator[Optional[torch.Tensor], None, None]:
        """
        Retrieve the KV cache in a layerwise manner.

        :param torch.Tensor tokens: The tokens of the corresponding KV caches.

        :param Optional[torch.Tensor] mask: The mask for the tokens. Should
            have the same length as tokens. And the mask should ALWAYS be like
            FFFFFTTTTTTT, where True means the tokens needs to be matched.

        :param **kwargs: The additional arguments for the storage backend which
            will be passed into the gpu_connector.

        return: A generator that yields Optional[torch.Tensor]. The tensor will
            be the boolean mask indicating which tokens are retrieved and will
            only be returned in the last iteration. In the first iteration,
            the generator retrieve the memory objects of the first layer from
            the storage backends. In the next iterations, it moves the KV cache
            of layer i from the memory objects (on CPU) to GPU and retrieves
            the memory objects of layer i+1 from the storage backends. In the
            last iteration, it moves the memory objects of the last layer to
            the GPU.
        """

        if mask is not None:
            num_required_tokens = torch.sum(mask).item()
        else:
            num_required_tokens = len(tokens)
        monitor_req_id = self.stats_monitor.on_retrieve_request(num_required_tokens)

        ret_mask = torch.zeros(len(tokens), dtype=torch.bool, device="cpu")

        starts = []
        ends = []
        keys = []

        request_configs = kwargs.get("request_configs")
        if request_configs is not None and len(request_configs) != 0:
            assert isinstance(request_configs, dict)
        for start, end, key in self.token_database.process_tokens(
            tokens=tokens,
            mask=mask,
            request_configs=request_configs,
        ):
            assert isinstance(key, CacheEngineKey)

            keys_multi_layer = key.split_layers(self.num_layers)

            # NOTE: Only check the first layer
            if not self.storage_manager.contains(keys_multi_layer[0]):
                break

            starts.append(start)
            ends.append(end)
            keys.append(keys_multi_layer)

            ret_mask[start:end] = True

        if keys:
            # Transpose the keys into layer major format
            keys_layer_major = [list(row) for row in zip(*keys, strict=False)]

            get_generator = self.storage_manager.layerwise_batched_get(keys_layer_major)

            assert isinstance(
                self.gpu_connector,
                (
                    VLLMPagedMemLayerwiseGPUConnector,
                    VLLMBufferLayerwiseGPUConnector,
                    SGLangLayerwiseGPUConnector,
                ),
            )
            mem_obj_consumer = self.gpu_connector.batched_to_gpu(starts, ends, **kwargs)
            next(mem_obj_consumer)

            to_count_down = []
            for layer_id in range(self.num_layers):
                task = next(get_generator)

                assert task is not None

                if layer_id == 0:
                    # NOTE(Yuwei): For sglang integration we need to provide retrieved
                    # tokens number in the first layer loading since there is no lookup
                    yield torch.sum(ret_mask)
                else:
                    yield None

                mem_objs_layer = task.result()
                mem_obj_consumer.send(mem_objs_layer)
                to_count_down.extend(mem_objs_layer)

            for mem_obj in to_count_down:
                mem_obj.ref_count_down()
        else:
            # If no cache are found, we still need to yield to avoid
            # `StopIteration`
            for layer_id in range(self.num_layers):
                yield None

        yield None

        # synchronize the last layer
        next(mem_obj_consumer)

        retrieved_tokens = torch.sum(ret_mask)
        self.stats_monitor.on_retrieve_finished(monitor_req_id, retrieved_tokens)
        logger.info(
            f"Retrieved {retrieved_tokens} "
            f"out of {num_required_tokens} "
            f"out of total {len(tokens)} tokens"
        )

        yield ret_mask

    @_lmcache_nvtx_annotate
    def lookup(
        self,
        tokens: Optional[Union[torch.Tensor, List[int]]] = None,
        hashes: Optional[List[int]] = None,
        offsets: Optional[List[int]] = None,
        search_range: Optional[List[str]] = None,
        lookup_id: Optional[str] = None,
        pin: bool = False,
        request_configs: Optional[dict] = None,
    ) -> int:
        """
        Checks the existence of KV cache of the tokens from the cache engine.

        :param Optional[Union[torch.Tensor, List[int]]] tokens: the input tokens,
        with shape [seq_len]

        :param Optional[List[int]] hashes: the input hashes, with length [num_chunks]
        :param Optional[List[int]] offsets: the offsets of each chunk,
        with length [num_chunks]

        :param Optional[List[str]] search_range: The range of storage backends
        to search in. Should be a subset of
        ["LocalCPUBackend", "LocalDiskBackend"] for now.
        If None, search in all backends.

        :param Optional[str] lookup_id: The lookup ID to
            associate with the lookup. When pin is true, this argument is
            required to be not None.

        :param bool pin: If True, pin the KV cache in the storage.

        :param Optional[dict] request_configs: the configs of the request.

        :return: An int indicating how many prefix tokens are cached.
        """

        if tokens is not None:
            self.stats_monitor.on_lookup_request(len(tokens))
        else:
            assert offsets is not None
            assert hashes is not None
            self.stats_monitor.on_lookup_request(sum(offsets))

        try:
            end = 0
            prev_end = 0

            if pin:
                assert lookup_id is not None, "lookup_id is required when pin is True"

            for start, end, key in self.token_database.process_tokens(
                tokens=tokens,
                hashes=hashes,
                offsets=offsets,
                request_configs=request_configs,
            ):
                assert isinstance(key, CacheEngineKey)

                if self.use_layerwise:
                    # TODO(Jiayi): Optimize by checking only the existence of the key
                    # of one layer
                    key_all_layers = key.split_layers(self.num_layers)

                    found = False
                    for key_single_layer in key_all_layers:
                        if self.storage_manager.contains(
                            key_single_layer, search_range, pin
                        ):
                            found = True
                    if found:
                        if pin:
                            self.lookup_pins[lookup_id].extend(  # type: ignore
                                key_all_layers
                            )
                        prev_end = end
                        continue
                    end = prev_end
                    return prev_end
                else:
                    if self.storage_manager.contains(key, search_range, pin):
                        if pin:
                            self.lookup_pins[lookup_id].append(  # type: ignore
                                key
                            )
                        prev_end = end
                        continue

                    end = prev_end
                    return prev_end

            # all tokens where found, return the maximal end
            return end
        finally:
            self.stats_monitor.on_lookup_finished(end)
            # vllm lookup sets pin to True
            if pin:
                self.storage_manager.touch_cache()

    @_lmcache_nvtx_annotate
    def move(
        self,
        tokens: Union[torch.Tensor, List[int]],
        old_position: str,
        new_position: tuple[str, str],
        event_id: str,
        do_copy: bool = True,
    ) -> int:
        """
        Perform cross-node move of the KV cache.
        """

        num_tokens = self.lookup(
            tokens,
            search_range=old_position,
            lookup_id=event_id,
            pin=True,
        )

        if not num_tokens:
            logger.debug("Move is not performed as there are no tokens to move.")
            return 0

        keys = self.lookup_pins[event_id]

        memory_objs = self.storage_manager.batched_get(
            keys=keys,
            location=old_position,
        )
        assert memory_objs is not None, "Failed to get memory objects to move"
        logger.debug(
            f"Trying to send {len(memory_objs)} memory objects to {new_position}"
        )

        # TODO: reduce loops
        token_dim = memory_objs[0].meta.fmt.token_dim()  # type: ignore
        offsets = [m.meta.shape[token_dim] for m in memory_objs]  # type: ignore

        transfer_spec = {
            "peer_init_url": new_position[0],
            "offsets": offsets,
        }

        logger.info(self.storage_manager.storage_backends)
        p2p_backend = self.storage_manager.storage_backends["P2PBackend"]

        future = asyncio.run_coroutine_threadsafe(
            p2p_backend.async_batched_submit_put_task(
                keys,
                memory_objs,  # type: ignore
                transfer_spec=transfer_spec,
            ),
            self.storage_manager.loop,
        )

        future.result()

        if not do_copy:
            self.storage_manager.batched_remove(keys, locations=[old_position])

        logger.debug(f"Moving {num_tokens} token from {old_position} to {new_position}")
        return num_tokens

    # TODO(Jiayi): Add layerwise support.
    @_lmcache_nvtx_annotate
    def async_lookup_and_prefetch(
        self,
        lookup_id: str,
        tokens: Optional[Union[torch.Tensor, List[int]]] = None,
        hashes: Optional[List[int]] = None,
        offsets: Optional[List[int]] = None,
        search_range: Optional[List[str]] = None,
        pin: bool = False,
        request_configs: Optional[dict] = None,
    ) -> None:
        """
        An async version of lookup + prefetch.

        There are three categories of backends:
        (1) sync lookup + sync retrieval (e.g., cpu)
        (2) sync lookup + async retrieval (e.g., disk)
        (3) async lookup + async retrieval (e.g., p2p)
        """

        keys: list[CacheEngineKey] = []
        cum_chunk_lengths = [0]

        # TODO(Jiayi): make token database able to return list.
        for start, end, key in self.token_database.process_tokens(
            tokens=tokens,
            hashes=hashes,
            offsets=offsets,
            request_configs=request_configs,
        ):
            assert isinstance(key, CacheEngineKey)
            keys.append(key)
            cum_chunk_lengths.append(end)

        asyncio.run_coroutine_threadsafe(
            self.storage_manager.async_lookup_and_prefetch(
                lookup_id, keys, cum_chunk_lengths, search_range, pin
            ),
            self.storage_manager.loop,
        )

    # TODO(Jiayi): Need to handle the case where `tokens=None`.
    # In this case, we compress all tokens.
    # TODO(Jiayi): support other compression methods.
    @_lmcache_nvtx_annotate
    def compress(
        self,
        tokens: Union[torch.Tensor, List[int]],
        method: str,
        location: str,
        event_id: str,
    ) -> int:
        # Liang: add kvcodec support
        if method not in ["cachegen", "kvcodec"]:
            logger.warning(f"Unsupported compression method: {method}.")
            return 0

        # Liang: 使用缓存的serializer，避免重复创建
        serializer = self._get_serializer(method)

        num_tokens = self.lookup(
            tokens,
            search_range=[location],
            lookup_id=event_id,
            pin=True,
        )

        if not num_tokens:
            logger.debug("Move is not performed as there are no tokens to move.")
            return 0

        keys = self.lookup_pins[event_id]

        memory_objs = self.storage_manager.batched_get(
            keys=keys,
            location=location,
        )
        assert memory_objs is not None, (
            "LMCacheEngine.compress: Failed to get memory objects to compress"
        )

        compressed_memory_objs = []
        for memory_obj in memory_objs:
            assert memory_obj is not None
            compressed_memory_obj = serializer.serialize(memory_obj)
            memory_obj.unpin()
            compressed_memory_objs.append(compressed_memory_obj)

        self.storage_manager.batched_remove(keys, locations=[location])

        self.storage_manager.batched_put(
            keys=keys,
            memory_objs=compressed_memory_objs,
            location=location,
        )

        return num_tokens

    @_lmcache_nvtx_annotate
    def decompress(
        self,
        tokens: Union[torch.Tensor, List[int]],
        method: str,
        location: str,
        event_id: str,
    ) -> int:
        # Liang: add kvcodec support
        if method not in ["cachegen", "kvcodec"]:
            logger.warning(f"Unsupported decompression method: {method}.")
            return 0

        # Liang: 使用缓存的deserializer，避免重复创建
        deserializer = self._get_deserializer(method)

        num_tokens = self.lookup(
            tokens,
            search_range=[location],
            lookup_id=event_id,
            pin=True,
        )

        if not num_tokens:
            logger.debug("there are no tokens to decompress.")
            return 0

        keys = self.lookup_pins[event_id]

        compressed_memory_objs = self.storage_manager.batched_get(
            keys=keys,
            location=location,
        )

        assert compressed_memory_objs is not None, (
            "LMCacheEngine.compress: Failed to get compressed "
            "memory objects to decompress"
        )

        memory_objs = []
        for compressed_memory_obj in compressed_memory_objs:
            assert compressed_memory_obj is not None
            memory_obj = deserializer.deserialize(compressed_memory_obj)
            compressed_memory_obj.unpin()
            memory_objs.append(memory_obj)

        self.storage_manager.batched_remove(keys, locations=[location])

        self.storage_manager.batched_put(
            keys=keys,
            memory_objs=memory_objs,
            location=location,
        )

        return num_tokens

    @_lmcache_nvtx_annotate
    def lookup_unpin(self, lookup_id: str) -> None:
        if lookup_id in self.lookup_pins:
            self.storage_manager.batched_unpin(self.lookup_pins[lookup_id])
            del self.lookup_pins[lookup_id]

    @_lmcache_nvtx_annotate
    def clear(
        self,
        tokens: Optional[Union[torch.Tensor, List[int]]] = None,
        locations: Optional[List[str]] = None,
        request_configs: Optional[dict] = None,
    ) -> int:
        # TODO: need to clear by request_configs
        if self.save_only_first_rank:
            if self.metadata.is_first_rank():
                num_removed = self._clear(tokens, locations, request_configs)
                self.broadcast_object_fn(num_removed, self.metadata.first_rank)
                return num_removed
            else:
                num_removed = self.broadcast_object_fn(None, self.metadata.first_rank)
                return int(num_removed)
        return self._clear(tokens, locations, request_configs)

    def _clear(
        self,
        tokens: Optional[Union[torch.Tensor, List[int]]] = None,
        locations: Optional[List[str]] = None,
        request_configs: Optional[dict] = None,
    ) -> int:
        assert isinstance(self.storage_manager, StorageManager)
        # Clear all caches if tokens is None
        if tokens is None or len(tokens) == 0:
            num_cleared = self.storage_manager.clear(locations)
            return num_cleared

        num_removed = 0
        # Only remove the caches for the given tokens
        for start, end, key in self.token_database.process_tokens(
            tokens=tokens, request_configs=request_configs
        ):
            assert isinstance(key, CacheEngineKey)
            removed = self.storage_manager.remove(key, locations)
            num_removed += removed
        return num_removed

    @_lmcache_nvtx_annotate
    def health(
        self,
    ) -> int:
        """
        Check the health of the cache engine.
        return: 0 if healthy, otherwise the error code
        """
        return 0 if self.storage_manager.memcheck() else -1

    def close(self) -> None:
        """Close the cache engine and free all the resources"""

        if self.lmcache_worker is not None:
            self.lmcache_worker.close()

        self.storage_manager.close()

        logger.info("LMCacheEngine closed.")

    def _async_process_tokens_internal(
        self,
        tokens,
        mask,
        ret_mask,
        **kwargs,
    ) -> tuple[list[tuple[CacheEngineKey, MemoryObj, int, int]], int]:
        """
        This function is used to get the memory objects from the event manager.

        Args:
            tokens: Input tokens to process
            mask: Mask indicating valid token positions
            ret_mask: Output mask updated with cache hit positions
            **kwargs: Additional keyword arguments
        """
        assert "req_id" in kwargs, "req_id is required for async loading"
        request_configs = kwargs.get("request_configs")
        if request_configs is not None and len(request_configs) != 0:
            assert isinstance(request_configs, dict)

        tot_kv_size = 0
        chunks: list[tuple[CacheEngineKey, MemoryObj, int, int]] = []
        future = self.event_manager.pop_event(EventType.LOADING, kwargs["req_id"])

        memory_objs = future.result()
        memory_objs = [mm for m in memory_objs for mm in m]

        # NOTE(Jiayi): here we assume the retrieved memory_objs have
        # the same order as the lookup order.
        # TODO(Jiayi): hashing inside `process_tokens` can be skipped.
        batch_memory_objs = []
        batch_starts = []
        batch_ends = []
        
        for idx, (start, end, key) in enumerate(
            self.token_database.process_tokens(
                tokens=tokens,
                mask=mask,
                request_configs=request_configs,
            )
        ):
            assert isinstance(key, CacheEngineKey)
            memory_obj = memory_objs[idx]
            chunks.append((key, memory_obj, start, end))
            tot_kv_size += memory_obj.get_size()
            ret_mask[start:end] = True
            
            # Liang: 立即传输到GPU以减少显存占用峰值
            batch_memory_objs.append(memory_obj)
            batch_starts.append(start)
            batch_ends.append(end)

        # Liang: 将当前batch的所有memory_objs传输到GPU
        if len(batch_memory_objs) > 0:
            self.gpu_connector.batched_to_gpu(
                batch_memory_objs, batch_starts, batch_ends, **kwargs
            )

        # NOTE: free the memory objects that are not hit.
        for unused_mem_obj in memory_objs[len(chunks) :]:
            unused_mem_obj.ref_count_down()

        return chunks, tot_kv_size

    def _process_tokens_internal(
        self,
        tokens,
        mask,
        ret_mask,
        **kwargs,
    ) -> tuple[list[tuple[CacheEngineKey, MemoryObj, int, int]], int]:
        """Process tokens and populate the reordered lists.

        This function is used to process tokens and populate the reordered lists.

        Args:
            tokens: Input tokens to process
            mask: Mask indicating valid token positions
            ret_mask: Output mask updated with cache hit positions
            **kwargs: Additional keyword arguments
        """

        tot_kv_size = 0
        # location -> [(CacheEngineKey, start, end)]
        block_mapping: dict[str, list[tuple[CacheEngineKey, int, int]]] = defaultdict(
            list
        )

        reordered_chunks: list[tuple[CacheEngineKey, MemoryObj, int, int]] = []

        request_configs = kwargs.get("request_configs")
        if request_configs is not None and len(request_configs) != 0:
            assert isinstance(request_configs, dict)

        for start, end, key in self.token_database.process_tokens(
            tokens=tokens,
            mask=mask,
            request_configs=request_configs,
        ):
            assert isinstance(key, CacheEngineKey)

            if key in self.lookup_cache:
                # TODO(Jiayi): we can reduce the number of `contains` calls
                # by checking the lookup cache first (should be updated in `lookup`)
                pass
            else:
                # NOTE: key should always be in the lookup cache once
                # we support it.
                location = self.storage_manager.contains(key)
                if location is None:
                    break

                # NOTE: Here we make the assumption that the underlying
                # storage backend support pin operation, and the memory
                # object is already pinned in the storage backend.
                ret_mask[start:end] = True

            assert location is not None

            block_mapping[location].append((key, start, end))

        last_failed_block_start = None
        for location, blocks in block_mapping.items():
            keys = [key for key, _, _ in blocks]
            starts = [start for _, start, _ in blocks]
            ends = [end for _, _, end in blocks]
            
            # Liang: 用于收集已传输到GPU的对象大小
            transferred_sizes = []
            kwargs_with_sizes = {**kwargs, 'transferred_sizes': transferred_sizes}
            
            # Liang: 传递gpu_connector和start/end信息，以便在deserialize后立即传输到GPU
            memory_objs = self.storage_manager.batched_get(
                keys=keys,
                location=location,
                gpu_connector=self.gpu_connector,
                starts=starts,
                ends=ends,
                **kwargs_with_sizes
            )
            assert memory_objs is not None, (
                "Failed to get memory objects from storage backend"
            )
            
            for (key, start, end), memory_obj in zip(blocks, memory_objs, strict=False):
                if memory_obj is None:
                    # Liang: None表示数据已在remote_backend中传输到GPU并释放
                    # 这是正常情况，不是错误，跳过即可
                    logger.debug(f"Memory object for key {key} was transferred to GPU and released in remote_backend")
                    continue
                reordered_chunks.append((key, memory_obj, start, end))
                tot_kv_size += memory_obj.get_size()
            
            # Liang: 将已传输对象的大小加入统计
            tot_kv_size += sum(transferred_sizes)

        if last_failed_block_start is not None:
            ret_mask[last_failed_block_start:] = False

            reordered_chunks = [
                (key, memory_obj, start, end)
                for key, memory_obj, start, end in reordered_chunks
                if end < last_failed_block_start
            ]
        return reordered_chunks, tot_kv_size

    def _broadcast_or_receive_memory_objs(
        self,
        reordered_chunks,
        ret_mask,
    ):
        """
        Handles broadcasting or receiving memory objects in a distributed environment.

        This function implements the communication logic where:
        - The first rank (coordinator) broadcasts memory objects and metadata to others
        - Other ranks receive and reconstruct the memory objects

        Parameters:
        reordered_chunks: List of tuples containing [key, memory object, start, end]
        ret_mask: Boolean mask indicating which positions have been processed

        Side Effects:
        - On first rank:
          * Broadcasts chunk count and each chunk's combined metadata
          * Broadcasts tensor data
        - On other ranks:
          * Receives chunk data and populates reordered_chunks
          * Updates ret_mask to mark received positions as True
        """
        if self.metadata.is_first_rank():
            # Broadcast total chunk count
            chunk_count = len(reordered_chunks)
            self.broadcast_object_fn(chunk_count, self.metadata.first_rank)

            # Broadcast each chunk's data
            for key, memory_obj, start, end in reordered_chunks:
                # Combine (start, end) and metadata into single broadcast
                metadata_dict = memory_obj.metadata.to_dict()
                combined_metadata = (start, end, metadata_dict)
                self.broadcast_object_fn(combined_metadata, self.metadata.first_rank)

                # Broadcast tensor data
                tensor_to_broadcast = memory_obj.tensor.to(
                    f"cuda:{self.metadata.worker_id}"
                )
                self.broadcast_fn(tensor_to_broadcast, self.metadata.first_rank)
        else:
            # Receive total chunk count
            chunk_count = self.broadcast_object_fn(None, self.metadata.first_rank)
            if chunk_count is None:
                logger.warning(
                    f"rank={self.metadata.worker_id} received None chunk_count"
                )
                return

            # Fill reordered_chunks with received data
            for _ in range(chunk_count):
                # Receive combined metadata (start, end, metadata_dict)
                combined_metadata = self.broadcast_object_fn(
                    None, self.metadata.first_rank
                )
                if combined_metadata is None:
                    logger.warning(
                        f"rank={self.metadata.worker_id} "
                        "received None combined_metadata"
                    )
                    break
                start, end, metadata_dict = combined_metadata
                ret_mask[start:end] = True

                # Create tensor and receive data
                metadata = MemoryObjMetadata.from_dict(metadata_dict)
                local_rank = self.metadata.worker_id % torch.cuda.device_count()
                tensor = torch.empty(
                    metadata.shape,
                    dtype=metadata.dtype,
                    device=f"cuda:{local_rank}",
                )
                self.broadcast_fn(tensor, self.metadata.first_rank)

                # Create temporary memory object (key not needed for other ranks)
                memory_obj = TensorMemoryObj(
                    raw_data=tensor, metadata=metadata, parent_allocator=None
                )
                reordered_chunks.append((None, memory_obj, start, end))

    def _is_passive(self):
        """
        A 'passive' CacheEngine means that the node itself will not store/retrieve
        the data directly, but from the "active" worker (i.e., rank 0 in MLA)
        """
        return self.save_only_first_rank and not self.metadata.is_first_rank()


class LMCacheEngineBuilder:
    _instances: Dict[str, LMCacheEngine] = {}
    _cfgs: Dict[str, LMCacheEngineConfig] = {}
    _metadatas: Dict[str, LMCacheEngineMetadata] = {}
    _stat_loggers: Dict[str, LMCacheStatsLogger] = {}

    # TODO(Jiayi): Please remove this helper function in the future.
    # Currently, it's only used for testing.
    @staticmethod
    def _Create_memory_allocator(
        config: LMCacheEngineConfig,
        metadata: LMCacheEngineMetadata,
        numa_mapping: Optional[NUMAMapping] = None,
    ) -> MemoryAllocatorInterface:
        # NOTE: should remove this function after fixing the unit tests:
        # raise RuntimeError("_Create_memory_allocator is deprecated!")
        extra_config = config.extra_config
        enable_nixl_storage = extra_config is not None and extra_config.get(
            "enable_nixl_storage"
        )

        if enable_nixl_storage:
            # TODO(Jiayi): weird to import from transfer utils.
            # First Party
            from lmcache.v1.transfer_channel.transfer_utils import (
                get_correct_device,
            )

            corrected_device = get_correct_device(
                config.nixl_buffer_device,
                metadata.worker_id,
            )

            buffer = torch.empty(
                config.nixl_buffer_size,
                dtype=torch.uint8,
                device=corrected_device,
            )

            if corrected_device == "cpu":
                torch.cuda.cudart().cudaHostRegister(
                    buffer.data_ptr(), config.nixl_buffer_size, 0
                )
            else:
                logger.info(f"Setting cuda device to {corrected_device} ")
                torch.cuda.set_device(corrected_device)

            return PagedTensorMemoryAllocator(
                buffer,
                torch.Size(metadata.kv_shape),
                metadata.kv_dtype,
                MemoryFormat.KV_2LTD,
            )

        if config.weka_path is not None or config.gds_path is not None:
            assert config.cufile_buffer_size is not None
            return CuFileMemoryAllocator(config.cufile_buffer_size * 1024**2)

        max_local_cpu_size = config.max_local_cpu_size
        # save_only_first_rank only works when use mla
        save_only_first_rank = (
            config.get_extra_config_value("save_only_first_rank", metadata.use_mla)
            and metadata.use_mla
        )
        if save_only_first_rank and metadata.is_first_rank():
            # Only the first rank will save the cache,
            # so we need to set it lager than other ranks
            first_rank_max_local_cpu_size = (
                config.extra_config.get(
                    "first_rank_max_local_cpu_size", max_local_cpu_size
                )
                if config.extra_config
                else max_local_cpu_size
            )
            return MixedMemoryAllocator(
                int(first_rank_max_local_cpu_size * 1024**3),
                numa_mapping=numa_mapping,
            )
        return MixedMemoryAllocator(
            int(max_local_cpu_size * 1024**3),
            numa_mapping=numa_mapping,
        )

    @staticmethod
    def _Create_token_database(
        config: LMCacheEngineConfig,
        metadata: LMCacheEngineMetadata,
    ) -> TokenDatabase:
        if config.enable_blending:
            return SegmentTokenDatabase(config, metadata)
        return ChunkedTokenDatabase(config, metadata)

    @classmethod
    def get_or_create(
        cls,
        instance_id: str,
        config: LMCacheEngineConfig,
        metadata: LMCacheEngineMetadata,
        gpu_connector: GPUConnectorInterface,
        broadcast_fn: Callable[[torch.Tensor, int], None],
        broadcast_object_fn: Callable[[Any, int], Any],
    ) -> LMCacheEngine:
        """
        Builds a new LMCacheEngine instance if it doesn't already exist for the
        given ID.

        raises: ValueError if the instance already exists with a different
            configuration.
        """
        logger.info(f"Creating LMCacheEngine instance {instance_id}")
        if instance_id not in cls._instances:
            numa_mapping = NUMADetector.get_numa_mapping(config)
            logger.info(f"NUMA mapping for instance {instance_id}: {numa_mapping}")
            token_database = cls._Create_token_database(config, metadata)
            stat_logger = LMCacheStatsLogger(metadata, log_interval=10)

            engine = LMCacheEngine(
                config,
                metadata,
                token_database,
                gpu_connector,
                broadcast_fn,
                broadcast_object_fn,
            )

            cls._instances[instance_id] = engine
            cls._cfgs[instance_id] = config
            cls._metadatas[instance_id] = metadata
            cls._stat_loggers[instance_id] = stat_logger
            return engine
        else:
            if (
                cls._cfgs[instance_id] != config
                or cls._metadatas[instance_id] != metadata
            ):
                raise ValueError(
                    f"Instance {instance_id} already exists with a different "
                    f"configuration or metadata."
                )
            return cls._instances[instance_id]

    @classmethod
    def get(cls, instance_id: str) -> Optional[LMCacheEngine]:
        """Returns the LMCacheEngine instance associated with the instance ID,
        or None if not found."""
        return cls._instances.get(instance_id)

    @classmethod
    def destroy(cls, instance_id: str) -> None:
        """Close and delete the LMCacheEngine instance by the instance ID"""
        # TODO: unit test for this
        if instance_id in cls._instances:
            stat_logger = cls._stat_loggers[instance_id]
            stat_logger.shutdown()
            engine = cls._instances[instance_id]
            engine.close()
            cls._instances.pop(instance_id, None)
            cls._cfgs.pop(instance_id, None)
            cls._metadatas.pop(instance_id, None)
            cls._stat_loggers.pop(instance_id, None)
            LMCStatsMonitor.DestroyInstance()
