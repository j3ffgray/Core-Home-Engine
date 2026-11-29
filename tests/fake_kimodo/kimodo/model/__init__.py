class LLM2VecEncoder:
    def __init__(self, base_model_name_or_path, peft_model_name_or_path, dtype, llm_dim, device):
        self.base, self.peft, self.dtype, self.llm_dim, self.device = base_model_name_or_path, peft_model_name_or_path, dtype, llm_dim, device
