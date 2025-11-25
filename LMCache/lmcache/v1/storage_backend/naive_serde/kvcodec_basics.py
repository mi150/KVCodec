# SPDX-License-Identifier: Apache-2.0
# Standard
from dataclasses import dataclass
from typing import Dict, List, Tuple

# Third Party
from transformers import AutoConfig

# First Party
from lmcache.logging import init_logger


logger = init_logger(__name__)

@dataclass
class QuantizationSpec:
    start_layer: int
    end_layer: int
    bins: int

    def __getitem__(self, key: str) -> int:
        return getattr(self, key)
    
    @staticmethod
    def from_layered_config(
        first_layers: int,
        second_layers: int,
        third_layers: int,
        first_bins: int,
        second_bins: int,
        third_bins: int,
    ) -> List["QuantizationSpec"]:
        """
        从分层配置创建 QuantizationSpec 列表
        
        支持三层量化配置：
        - 第一层: [0, first_layers) 使用 first_bins
        - 第二层: [first_layers, second_layers) 使用 second_bins
        - 第三层: [second_layers, third_layers) 使用 third_bins
        
        Args:
            first_layers: 第一层的结束位置
            second_layers: 第二层的结束位置
            third_layers: 第三层的结束位置（总层数）
            first_bins: 第一层的量化 bins 数量
            second_bins: 第二层的量化 bins 数量
            third_bins: 第三层的量化 bins 数量
        
        Returns:
            List[QuantizationSpec]: 量化规格列表
        
        Example:
            >>> # 三层量化：[0-10: 32bins], [10-15: 16bins], [15-20: 16bins]
            >>> QuantizationSpec.from_layered_config(10, 15, 20, 32, 16, 16)
            [
                QuantizationSpec(start_layer=0, end_layer=10, bins=32),
                QuantizationSpec(start_layer=10, end_layer=15, bins=16),
                QuantizationSpec(start_layer=15, end_layer=20, bins=16),
            ]
            
            >>> # 两层量化：[0-10: 32bins], [10-32: 16bins]
            >>> QuantizationSpec.from_layered_config(10, 32, 32, 32, 16, 16)
            [
                QuantizationSpec(start_layer=0, end_layer=10, bins=32),
                QuantizationSpec(start_layer=10, end_layer=32, bins=16),
            ]
        """
        specs = []
        
        # 第一层: [0, first_layers)
        if first_layers > 0:
            specs.append(QuantizationSpec(
                start_layer=0,
                end_layer=first_layers,
                bins=first_bins
            ))
        
        # 第二层: [first_layers, second_layers)
        if second_layers > first_layers:
            specs.append(QuantizationSpec(
                start_layer=first_layers,
                end_layer=second_layers,
                bins=second_bins
            ))
        
        # 第三层: [second_layers, third_layers)
        if third_layers > second_layers:
            specs.append(QuantizationSpec(
                start_layer=second_layers,
                end_layer=third_layers,
                bins=third_bins
            ))
        
        return specs

# Liang: add kvcodec support
@dataclass
class KVCodecConfig:
    # TODO: move this class to another file like "cachegen_basics.py"
    nlayers: int
    kspecs: List[QuantizationSpec]
    vspecs: List[QuantizationSpec]

    def __getitem__(self, key: str) -> int:
        return getattr(self, key)

    @staticmethod
    def from_model_name(model_name: str) -> "KVCodecConfig":
        """
        根据模型名称创建 KVCodecConfig
        
        配置说明：
        - family_7b/8b (32层): 
            Key: [0-10: 32bins], [10-15: 16bins], [15-32: 16bins]
            Value: [0-2: 32bins], [2-10: 16bins], [10-32: 16bins]
        - family_9b (40层):
            Key: [0-10: 32bins], [10-40: 16bins]
            Value: [0-2: 32bins], [2-40: 16bins]
        - family_34b (60层, Yi-34B-200K):
            Key: [0-10: 32bins], [10-20: 16bins], [20-60: 16bins]
            Value: [0-3: 32bins], [3-15: 16bins], [15-60: 16bins]
        - family_70b (80层, Llama-3.3-70B):
            Key: [0-15: 32bins], [15-30: 16bins], [30-80: 16bins]
            Value: [0-5: 32bins], [5-25: 16bins], [25-80: 16bins]
        """
        family_7b = [
            "mistralai/Mistral-7B-Instruct-v0.2",
            "lmsys/longchat-7b-16k",
            "Qwen/Qwen-7B",
            "LargeWorldModel/LWM-Text-Chat-1M",
        ]
        family_8b = ["meta-llama/Llama-3.1-8B-Instruct"]
        family_9b = ["THUDM/glm-4-9b-chat"]
        family_34b = ["01-ai/Yi-34B-200K"]  # Yi-34B has 60 layers
        family_70b = ["meta-llama/Llama-3.3-70B-Instruct"]
        
        if model_name in family_7b or model_name in family_8b or model_name == "test_model":
            # 32层模型三层量化配置：
            # Key: [0-10: 32bins], [10-15: 16bins], [15-32: 16bins]
            # Value: [0-2: 32bins], [2-10: 16bins], [10-32: 16bins]
            logger.info(f"KVCodecConfig: {model_name}")
            return KVCodecConfig(
                nlayers=32,
                kspecs=QuantizationSpec.from_layered_config(
                    first_layers=10,
                    second_layers=15,
                    third_layers=32,  # 第三层覆盖到所有层
                    first_bins=32,
                    second_bins=16,
                    third_bins=16,
                ),
                vspecs=QuantizationSpec.from_layered_config(
                    first_layers=2,
                    second_layers=10,
                    third_layers=32,  # 第三层覆盖到所有层
                    first_bins=32,
                    second_bins=16,
                    third_bins=16,
                ),
            )
        elif model_name in family_9b:
            # 40层模型：Key [0-10: 32bins, 10-40: 16bins], Value [0-2: 32bins, 2-40: 16bins]
            return KVCodecConfig(
                nlayers=40,
                kspecs=QuantizationSpec.from_layered_config(
                    first_layers=10,
                    second_layers=40,
                    third_layers=40,  # 与 second_layers 相同，不生成第三层
                    first_bins=32,
                    second_bins=16,
                    third_bins=16,
                ),
                vspecs=QuantizationSpec.from_layered_config(
                    first_layers=2,
                    second_layers=40,
                    third_layers=40,  # 与 second_layers 相同，不生成第三层
                    first_bins=32,
                    second_bins=16,
                    third_bins=16,
                ),
            )
        elif model_name in family_34b:
            # 60层模型（Yi-34B-200K）三层量化配置：
            # Key: [0-10: 32bins], [10-20: 16bins], [20-60: 16bins]
            # Value: [0-3: 32bins], [3-15: 16bins], [15-60: 16bins]
            logger.info(f"KVCodecConfig: {model_name} (34B model with 60 layers)")
            return KVCodecConfig(
                nlayers=60,
                kspecs=QuantizationSpec.from_layered_config(
                    first_layers=10,
                    second_layers=20,
                    third_layers=60,  # 第三层覆盖到所有层
                    first_bins=32,
                    second_bins=16,
                    third_bins=16,
                ),
                vspecs=QuantizationSpec.from_layered_config(
                    first_layers=3,
                    second_layers=15,
                    third_layers=60,  # 第三层覆盖到所有层
                    first_bins=32,
                    second_bins=16,
                    third_bins=16,
                ),
            )
        elif model_name in family_70b:
            # 80层模型（Llama-3.3-70B）三层量化配置：
            # Key: [0-15: 32bins], [15-30: 16bins], [30-80: 16bins]
            # Value: [0-5: 32bins], [5-25: 16bins], [25-80: 16bins]
            logger.info(f"KVCodecConfig: {model_name} (70B model with 80 layers)")
            return KVCodecConfig(
                nlayers=80,
                kspecs=QuantizationSpec.from_layered_config(
                    first_layers=10,
                    second_layers=15,
                    third_layers=80,  # 第三层覆盖到所有层
                    first_bins=32,
                    second_bins=16,
                    third_bins=16,
                ),
                vspecs=QuantizationSpec.from_layered_config(
                    first_layers=2,
                    second_layers=10,
                    third_layers=80,  # 第三层覆盖到所有层
                    first_bins=32,
                    second_bins=16,
                    third_bins=16,
                ),
            )
        else:
            try:
                config = AutoConfig.from_pretrained(model_name)
                # Default name caught by num_hidden_layers
                if config.num_hidden_layers is None:
                    raise ValueError(
                        f"num_hidden_layers is None for model {model_name}"
                    )
                
                nlayers = config.num_hidden_layers
                
                if nlayers < 10:
                    # 小模型：全部使用 32 bins
                    return KVCodecConfig(
                        nlayers=nlayers,
                        kspecs=QuantizationSpec.from_layered_config(
                            first_layers=nlayers,
                            second_layers=nlayers,
                            third_layers=nlayers,
                            first_bins=32,
                            second_bins=32,
                            third_bins=32,
                        ),
                        vspecs=QuantizationSpec.from_layered_config(
                            first_layers=nlayers,
                            second_layers=nlayers,
                            third_layers=nlayers,
                            first_bins=32,
                            second_bins=32,
                            third_bins=32,
                        ),
                    )
                else:
                    # 默认配置：Key [0-10: 32bins, 10-end: 16bins], Value [0-2: 32bins, 2-end: 16bins]
                    return KVCodecConfig(
                        nlayers=nlayers,
                        kspecs=QuantizationSpec.from_layered_config(
                            first_layers=10,
                            second_layers=nlayers,
                            third_layers=nlayers,
                            first_bins=32,
                            second_bins=16,
                            third_bins=16,
                        ),
                        vspecs=QuantizationSpec.from_layered_config(
                            first_layers=2,
                            second_layers=nlayers,
                            third_layers=nlayers,
                            first_bins=32,
                            second_bins=16,
                            third_bins=16,
                        ),
                    )
            except Exception as e:
                raise ValueError(
                    f"Model {model_name} not supported by KVCodecConfig"
                ) from e
