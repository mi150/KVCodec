class KVCodecConfig:
    def __init__(self, model_name: str):
        self.model_name = model_name

    @staticmethod
    def from_model_name(model_name: str) -> "KVCodecConfig":
        return KVCodecConfig(model_name)