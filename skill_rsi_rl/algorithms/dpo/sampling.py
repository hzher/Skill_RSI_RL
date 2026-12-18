"""Explicit categorical temperature shared by sampling and DPO re-scoring."""
from contextlib import contextmanager
import math
from threading import Thread

from skill_rsi_rl.serve import QwenPolicy, make_server


def temperature_logprobs(logprobs, temperature):
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('sampling temperature must be finite and positive')
    if temperature == 1:
        return logprobs
    return (logprobs / temperature).log_softmax(dim=-1)


class TemperedPolicy(QwenPolicy):
    def __init__(self, *args, temperature=1.0, **kwargs):
        # Validate before loading the base model.
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('sampling temperature must be finite and positive')
        self.temperature = temperature
        super().__init__(*args, **kwargs)

    def _option_logprobs(self, prompt_ids, choices):
        return temperature_logprobs(super()._option_logprobs(prompt_ids, choices), self.temperature)


@contextmanager
def policy_service(config, model, adapter, policy_id):
    policy = TemperedPolicy(model, adapter, config['device'], config['max_prompt_tokens'],
                            temperature=config.get('sampling_temperature', 1.0))
    with make_server('127.0.0.1', 0, config['model_id'], policy_id, policy.decide, sample=policy.sample) as server:
        thread = Thread(target=server.serve_forever, name='frozen-dpo-policy', daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}'
        finally:
            server.shutdown()
            thread.join()
