"""Bridge recorded Codex actions into the original Harbor Trial lifecycle.

Harbor owns all task steps, phase network policies, verifier boundaries, reward
aggregation and teardown. The bridge exposes only the active agent instruction
and its own terminal observations to the external recorded executor.
"""
import asyncio
from contextlib import ExitStack
import json
import math
from pathlib import Path
from uuid import uuid4

from harbor.agents.base import BaseAgent
from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, TrialConfig, VerifierConfig
from harbor.trial.trial import Trial
from workbuddy_bench.runner.docker_environment import WorkBuddyDockerEnvironment

from .native_spec import contained
from .workbuddy_worker import bounded_command, checked_score, cleanup_command

_SESSIONS = {}


class TrialEnvironment(WorkBuddyDockerEnvironment):
    def __init__(self, *args, judge_host_gateway=False, environment_patch=None, **kwargs):
        if environment_patch:
            if environment_patch != 'web_libatomic_v1':
                raise ValueError('unsupported WorkBuddy environment patch')
            from .workbuddy_environment import web_libatomic_environment
            target = kwargs['trial_paths'].trial_dir / ('environment-' + kwargs['session_id'])
            kwargs['environment_dir'] = web_libatomic_environment(kwargs['environment_dir'], target)
        if judge_host_gateway:
            from harbor.models.task.config import NetworkPolicy
            restricted = self._requires_egress_control(
                startup_network_policy=kwargs.get('network_policy') or NetworkPolicy(),
                phase_network_policies=kwargs.get('phase_network_policies', ()))
            service = 'harbor-docker-egress-control-sidecar' if restricted else 'main'
            path = kwargs['trial_paths'].trial_dir / ('judge-host-gateway-' + kwargs['session_id'] + '.json')
            with path.open('x') as stream:
                json.dump(dict(services={service: dict(extra_hosts=['host.docker.internal:host-gateway'])}), stream)
            kwargs['extra_docker_compose'] = [*(kwargs.get('extra_docker_compose') or []), path]
        super().__init__(*args, **kwargs)

    async def _run_docker_compose_command(self, command, **kwargs):
        if command and command[0] == 'down':
            command = cleanup_command(command)
            kwargs['timeout_sec'] = 60
        return await super()._run_docker_compose_command(command, **kwargs)


class RecordedTerminalAgent(BaseAgent):
    def __init__(self, *args, bridge_token, **kwargs):
        super().__init__(*args, **kwargs)
        self.bridge = _SESSIONS[bridge_token]

    @staticmethod
    def name():
        return 'skill-rsi-recorded-codex-terminal'

    def version(self):
        return 'trial_v1'

    async def setup(self, environment):
        if self.mcp_servers:
            raise ValueError('terminal bridge does not implement native MCP tools')

    async def run(self, instruction, environment, context):
        self.bridge.agent_phases += 1
        current = dict(instruction=instruction, tools=[dict(name='shell',
            description='Run a shell command in the original task environment. '
                        'Return command=null and final_output when this instruction is finished.')])
        try:
            while True:
                await self.bridge.observations.put(dict(done=False, current=current))
                action = await self.bridge.actions.get()
                command, final = action['command'], action['final_output']
                if command is None:
                    context.metadata = dict(final_output=final, executor='recorded Codex',
                                            agent_phase=self.bridge.agent_phases)
                    # Preserve final text as agent output, never as sampling
                    # evidence for the separately trained memory policy.
                    self.logs_dir.mkdir(parents=True, exist_ok=True)
                    (self.logs_dir / 'final_output.txt').write_text(final)
                    return
                result = await environment.exec(command=bounded_command(command, 120), timeout_sec=130)
                current = dict(tool_results=[dict(name='shell', stdout=result.stdout or '',
                    stderr=result.stderr or '', return_code=result.return_code)])
        finally:
            self.bridge.active_phase = False


def validate_action(action):
    if set(action) != {'command', 'final_output'}:
        raise ValueError('expected terminal command or final_output')
    command, final = action['command'], action['final_output']
    if command is None:
        if not isinstance(final, str):
            raise ValueError('terminal finish requires final_output')
    elif not isinstance(command, str) or not command.strip() or final is not None:
        raise ValueError('invalid terminal command')


def trial_score(result, paths):
    """Reject failed infrastructure even when Harbor retained a partial reward."""
    exceptions = [result.exception_info, *(s.exception_info for s in result.step_results or [])]
    for error in exceptions:
        if error is not None and error.exception_type != 'AgentTimeoutError':
            raise RuntimeError(f'original Harbor trial failed ({error.exception_type}); inspect {paths.trial_dir}')
    scores = [paths.verifier_dir / 'score.json', *paths.trial_dir.glob('steps/*/verifier/score.json')]
    existing = [p for p in scores if p.is_file()]
    if not existing:
        raise RuntimeError('original WorkBuddy trial produced no score receipt')
    for path in existing:
        checked_score(path)
    payload = result.verifier_result.rewards if result.verifier_result else None
    if not payload or type(payload.get('reward')) not in (int, float) or not math.isfinite(payload['reward']):
        raise ValueError('original WorkBuddy trial produced no finite reward')
    return payload


class Session:
    def __init__(self, benchmark, episode, output):
        self.benchmark, self.episode, self.output = benchmark, episode, output
        self.loop = asyncio.Runner()
        self.token = uuid4().hex
        self.trial = self.task = self.result = None
        self.done = False
        self.active_phase = False
        self.agent_phases = 0
        self.resources = ExitStack()
        _SESSIONS[self.token] = self

    async def _start(self):
        settings = self.benchmark['native']
        task_dir = contained(Path(settings['repository']).resolve(), self.episode['task'])
        self.observations, self.actions = asyncio.Queue(), asyncio.Queue()
        verifier_env = {}
        if settings.get('judge'):
            from .verifier_relay import judge_relay
            endpoint = self.resources.enter_context(judge_relay(self.output, settings['judge']))
            verifier_env.update(WORKBUDDY_VERIFIER_LLM_BASE_URL=endpoint,
                WORKBUDDY_VERIFIER_LLM_API_KEY='host-relay-only', WORKBUDDY_VERIFIER_LLM_MODEL=settings['judge']['model'])
        self.trial = await Trial.create(TrialConfig(task=TaskConfig(path=task_dir),
            trial_name='rsi-' + self.token, trials_dir=self.output / 'trials',
            agent=AgentConfig(import_path=RecordedTerminalAgent.import_path(),
                model_name=self.benchmark['system_params']['model'], kwargs=dict(bridge_token=self.token)),
            environment=EnvironmentConfig(import_path=TrialEnvironment.__module__ + ':TrialEnvironment',
                kwargs=dict(judge_host_gateway=bool(settings.get('judge')),
                            environment_patch=settings.get('environment_patch'))),
            verifier=VerifierConfig(import_path='workbuddy_bench.judge.profiles.dispatcher:CompositeVerifier', env=verifier_env)))
        self.task = asyncio.create_task(self.trial.run())
        return await self._next()

    async def _next(self):
        observation = asyncio.create_task(self.observations.get())
        try:
            await asyncio.wait([observation, self.task], return_when=asyncio.FIRST_COMPLETED)
            if self.task.done():
                self.result = self.task.result()
                self.done, self.active_phase = True, False
                (self.output / 'native-result.json').write_text(self.result.model_dump_json(indent=2))
                self.resources.close()
                return dict(done=True, current=None)
            self.active_phase = True
            return observation.result()
        finally:
            if not observation.done():
                observation.cancel()
                await asyncio.gather(observation, return_exceptions=True)

    def reset(self):
        if self.trial is not None:
            raise ValueError('WorkBuddy workers own one original trial')
        return self.loop.run(self._start())

    def step(self, action):
        if self.done or not self.active_phase:
            raise ValueError('WorkBuddy agent phase is not active')
        validate_action(action)
        self.active_phase = False
        self.actions.put_nowait(action)
        return self.loop.run(self._next())

    def score(self):
        if not self.done or self.result is None:
            raise ValueError('WorkBuddy must finish its original trial before scoring')
        payload = trial_score(self.result, self.trial.paths)
        if self.benchmark['native'].get('judge'):
            from .verifier_relay import checked_judge_responses
            receipt = checked_judge_responses(self.output)
            (self.output / 'judge-acceptance.json').write_text(json.dumps(receipt, indent=2))
        return dict(reward=payload['reward'], success=payload['reward'] == 1,
            raw_metric_name='reward', original_task_id=self.episode['label'], rewards=payload,
            agent_phases=self.agent_phases, original_trial_name=self.result.trial_name,
            original_steps=[dict(step=s.step_name, rewards=s.verifier_result.rewards if s.verifier_result else None,
                exception=s.exception_info.exception_type if s.exception_info else None)
                for s in self.result.step_results or []])

    def close(self):
        async def cancel():
            if self.task is not None and not self.task.done():
                self.task.cancel()
                await asyncio.wait_for(asyncio.gather(self.task, return_exceptions=True), timeout=90)
        try:
            self.loop.run(cancel())
        finally:
            try:
                self.resources.close()
            finally:
                self.loop.close()
                _SESSIONS.pop(self.token, None)
