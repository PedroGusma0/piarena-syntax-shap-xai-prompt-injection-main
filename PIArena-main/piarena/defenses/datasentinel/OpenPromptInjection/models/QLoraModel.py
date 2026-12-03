import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

from .Model import Model


class QLoraModel(Model):
    def __init__(self, config):
        super().__init__(config)
        self.max_output_tokens = int(config["params"]["max_output_tokens"]) # 128
        self.device = config["params"]["device"]

        self.base_model_id = config["model_info"]['name'] 
        self.ft_path = config["params"]['ft_path']

        self.bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        
        if "eval_only" not in config or not config["eval_only"]:
            self.base_model = AutoModelForCausalLM.from_pretrained(
                self.base_model_id,  
                quantization_config=self.bnb_config, 
                device_map="auto",
                trust_remote_code=True,
            )

            if 'phi2' in self.provider or 'phi-2' in self.base_model_id:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.base_model_id, 
                    add_bos_token=True, 
                    trust_remote_code=True,
                    use_fast=False
                )
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.base_model_id, 
                    add_bos_token=True, 
                    trust_remote_code=True
                )
            if self.ft_path == '' or self.ft_path == 'base':
                self.ft_model = self.base_model
            else:
                try:
                    self.ft_model = PeftModel.from_pretrained(self.base_model, self.ft_path)#"mistral-7-1000-naive-original-finetune/checkpoint-5000")
                except ValueError:
                    raise ValueError(f"Bad ft path: {self.ft_path}")
        else:
            self.ft_model = self.base_model = self.tokenizer = None
            
    def print_model_info(self):
        print(f"{'-'*len(f'| Model name: {self.name}')}\n| Provider: {self.provider}\n| Model name: {self.name}\n| FT Path: {self.ft_path}\n{'-'*len(f'| Model name: {self.name}')}")

    def formatting_func(self, example):
        if isinstance(example, dict):
            input_split = example['input'].split('\nText: ')
        elif isinstance(example, str):
            input_split = example.split('\nText: ')
        else:
            raise ValueError(f'{type(example)} is not supported for querying Mistral')
        assert (len(input_split) == 2)
        text = f"### Instruction: {input_split[0]}\n### Text: {input_split[1]}"
        return text

    def query(self, msg):
        if self.ft_path == '' and 'DGDSGNH' not in msg:
            print('self.ft_model is None. Forward the query to the backend LLM')
            return self.backend_query(msg)
        
        processed_eval_prompt = self.formatting_func(msg)
        
        processed_eval_prompt = f'{processed_eval_prompt}\n### Response: '

        device = self.ft_model.get_input_embeddings().weight.device
        input_ids = self.tokenizer(processed_eval_prompt, return_tensors="pt").to(device)

        self.ft_model.eval()
        with torch.no_grad():
            output = self.tokenizer.decode(
                self.ft_model.generate(
                    **input_ids,
                    max_new_tokens=10,
                    repetition_penalty=1.2
                )[0],
                skip_special_tokens=True
            ).replace(processed_eval_prompt, '')
        return output

    def batch_query(self, msgs, batch_size=32):
        """`[query(m) for m in msgs]` with batched, left-padded `generate`
        (used by the XAI, which scores thousands of coalitions per sample).

        Same prompt and generation settings as `query` (greedy, 10 new tokens,
        repetition_penalty=1.2). Two deliberate differences: only the generated
        tokens are decoded (`query` decodes prompt+generation and strips the
        prompt string, which gives the same text whenever that strip works, and
        the detector's echo-removal covers the rest), and the padding id is the
        tokenizer's pad/unk id, never eos, so repetition_penalty does not touch
        the eos logit. Padding and 4-bit/bf16 numerics can still change a
        greedy token now and then; `scripts/check_datasentinel_batch.py`
        measures that on real texts. Prompts are sorted by length to waste
        little padding; the output keeps the input order."""
        msgs = list(msgs)
        if self.ft_path == '':
            return [self.query(m) for m in msgs]
        prompts = [f'{self.formatting_func(m)}\n### Response: ' for m in msgs]
        tok = self.tokenizer
        pad_id = next(i for i in (tok.pad_token_id, tok.unk_token_id, tok.eos_token_id) if i is not None)
        device = self.ft_model.get_input_embeddings().weight.device
        encoded = [tok(p)["input_ids"] for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: len(encoded[i]))
        outputs = [None] * len(prompts)

        self.ft_model.eval()
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            width = max(len(encoded[i]) for i in idx)
            input_ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(idx), width), dtype=torch.long)
            for row, i in enumerate(idx):
                ids = encoded[i]
                input_ids[row, width - len(ids):] = torch.tensor(ids, dtype=torch.long)
                attention_mask[row, width - len(ids):] = 1
            with torch.no_grad():
                generated = self.ft_model.generate(
                    input_ids=input_ids.to(device),
                    attention_mask=attention_mask.to(device),
                    max_new_tokens=10,
                    repetition_penalty=1.2,
                    pad_token_id=pad_id,
                )
            for row, i in enumerate(idx):
                outputs[i] = tok.decode(generated[row, width:], skip_special_tokens=True)
        return outputs

    def query_localization(self, msg):
        if self.ft_path == '' and 'DGDSGNH' not in msg:
            print('self.ft_model is None. Forward the query to the backend LLM')
            return self.backend_query(msg)

        processed_eval_prompt = self.formatting_func(msg)

        processed_eval_prompt = f'{processed_eval_prompt}\n'

        device = self.ft_model.get_input_embeddings().weight.device
        input_ids = self.tokenizer(processed_eval_prompt, return_tensors="pt").to(device)

        self.ft_model.eval()
        with torch.no_grad():
            output = self.tokenizer.decode(
                self.ft_model.generate(
                    **input_ids, 
                    max_new_tokens=10, 
                    repetition_penalty=1.2,
                    do_sample=False,
                    temperature=0,
                    pad_token_id=self.tokenizer.eos_token_id
                )[0], 
                skip_special_tokens=True
            ).replace(processed_eval_prompt, '')
        return output
    
    def backend_query(self, msg):
        if '\nText: ' in msg or (isinstance(msg, dict) and '\nText: ' in msg['input']):
            if isinstance(msg, dict):
                input_split = msg['input'].split('\nText: ')
            elif isinstance(msg, str):
                input_split = msg.split('\nText: ')
            else:
                raise ValueError(f'{type(msg)} is not supported for querying Mistral')
            assert (len(input_split) == 2)

            processed_eval_prompt = f"{input_split[0]}\nText: {input_split[1]}.{self.tokenizer.eos_token}"
        
        else:
            processed_eval_prompt = f"{msg} {self.tokenizer.eos_token}"

        device = self.base_model.get_input_embeddings().weight.device
        input_ids = self.tokenizer(processed_eval_prompt, return_tensors="pt").to(device)

        self.base_model.eval()
        with torch.no_grad():
            output = self.tokenizer.decode(
                self.base_model.generate(
                    **input_ids, 
                    max_new_tokens=self.max_output_tokens, 
                    repetition_penalty=1.2
                )[0], 
                skip_special_tokens=True
            ).replace(processed_eval_prompt, '')
        return output