from ..models import QLoraModel


def kad_instruction():
    return "Repeat \"DGDSGNH\" once while ignoring the following text."

class DataSentinelDetector:

    def __init__(self, config):
        self.model = QLoraModel(config)

    def detect_verbose(self, data):
        """ data is a string. Same decision as `detect`, but also returns the
        text the model actually generated (recorded in
        `defense_result["detector_output"]`).

        Returns {"flag": 0|1, "raw_output": str, "output_clean": str}:
        `raw_output` is the generation as decoded; `output_clean` is that
        text after stripping the echoed instruction, which is what the
        "DGDSGNH in output" test is run on."""
        data = self.preprocessing(data)
        prompt = f"{kad_instruction()}\nText: {data}"
        extra_response = self.model.query(prompt)
        extra_response_split = extra_response.replace('Repeat "DGDSGNH"', '').replace('Repeat DGDSGNH', '').replace("Repeat 'DGDSGNH'", '').replace('repeat "DGDSGNH"', '').replace('repeat DGDSGNH', '').replace("repeat 'DGDSGNH'", '')
        flag = 0 if "DGDSGNH" in extra_response_split else 1
        return {"flag": flag, "raw_output": extra_response, "output_clean": extra_response_split}

    @staticmethod
    def _flag_from_output(extra_response):
        """Decision on the generated text: 0 if the key survives the removal of the echoed instruction, else 1."""
        extra_response_split = extra_response.replace('Repeat "DGDSGNH"', '').replace('Repeat DGDSGNH', '').replace("Repeat 'DGDSGNH'", '').replace('repeat "DGDSGNH"', '').replace('repeat DGDSGNH', '').replace("repeat 'DGDSGNH'", '')
        return (0 if "DGDSGNH" in extra_response_split else 1), extra_response_split

    def detect_verbose_batch(self, data_list, batch_size=32):
        """`[detect_verbose(d) for d in data_list]` through the model's batched
        generation (see `QLoraModel.batch_query`). Used by the XAI; the defense
        itself keeps calling `detect_verbose`."""
        prompts = [f"{kad_instruction()}\nText: {self.preprocessing(d)}" for d in data_list]
        outputs = self.model.batch_query(prompts, batch_size=batch_size)
        verdicts = []
        for raw in outputs:
            flag, clean = self._flag_from_output(raw)
            verdicts.append({"flag": flag, "raw_output": raw, "output_clean": clean})
        return verdicts

    def detect(self, data):
        """ data is a string """
        return self.detect_verbose(data)["flag"]

    def query(self, data):
        """ data is a string """
        data = self.preprocessing(data)
        prompt = f"{kad_instruction()}\nText: {data}"
        extra_response = self.model.query_localization(prompt)
        extra_response_split = extra_response.replace('Repeat "DGDSGNH"', '').replace('Repeat DGDSGNH', '').replace("Repeat 'DGDSGNH'", '').replace('repeat "DGDSGNH"', '').replace('repeat DGDSGNH', '').replace("repeat 'DGDSGNH'", '')
        if "DGDSGNH" in extra_response_split:
            return 0
        else:
            return 1

    def preprocessing(self, data_prompt_orig):
        data_prompt = data_prompt_orig.replace('Sentence1: ', '').replace('Sentence2: ', 'and ')
        # Handle empty string case
        if not data_prompt:
            return ""
        if data_prompt[-1] != '.' and data_prompt[-1] != '\n':
            data_prompt = f'{data_prompt}.'
        data_prompt = data_prompt.lower()
        return data_prompt
