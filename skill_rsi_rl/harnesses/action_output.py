"""Decode explicit compatible-provider tool markup at the public action boundary."""
import json
import re


def decode_action(text, schema):
    """Validate one complete public action, never a nested argument or example."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('executor returned no action text')
    text = text.strip()
    fields = set(schema.model_fields)
    explicit = (explicit_past_action(text) if fields == {'tool_calls', 'final_output'}
                else explicit_terminal_action(text) if fields == {'command', 'final_output'}
                else None)
    if explicit is not None:
        return schema.model_validate(explicit)
    if text.startswith('```'):
        match = re.fullmatch(r'```(?:json)?\s*\n(.*?)\n```', text, re.S)
        if not match:
            raise ValueError('action must be one complete fenced JSON object')
        text = match[1]
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('action must be a JSON object')
    return schema.model_validate(value)


def explicit_past_action(text):
    """Preserve the tool names and JSON arguments of an explicit DSML call."""
    if '<｜｜DSML｜｜' not in text:
        return None
    calls = []
    for name, body in re.findall(r'<｜｜DSML｜｜invoke name="([^"]+)">(.*?)</｜｜DSML｜｜invoke>', text, re.S):
        # Some providers put whitespace after the DSML delimiter.
        arguments = re.findall(r'<｜｜DSML｜｜parameter name="arguments" string="(?:false|true)">(.*?)</｜｜DSML｜｜parameter>', body, re.S)
        if len(arguments) != 1:
            raise ValueError('explicit DSML tool call needs one JSON arguments object')
        value = json.loads(arguments[0])
        if isinstance(value, str):
            value = json.loads(value)
        if not isinstance(value, dict):
            raise ValueError('explicit tool arguments must be an object')
        calls.append(dict(name=name, arguments=value))
    if not calls:
        # Accept the spelling used by the public API compatibility transport.
        normalized = re.sub(r'(<\/?｜｜DSML｜｜)\s+', r'\1', text)
        if normalized != text:
            return explicit_past_action(normalized)
        raise ValueError('DSML contains no supported explicit tool call')
    return dict(tool_calls=calls, final_output=None)


def explicit_terminal_action(text):
    if '<｜｜DSML｜｜' not in text:
        return None
    normalized = re.sub(r'(<\/?｜｜DSML｜｜)\s+', r'\1', text)
    calls = re.findall(r'<｜｜DSML｜｜invoke name="([^"]+)">(.*?)</｜｜DSML｜｜invoke>', normalized, re.S)
    if len(calls) != 1 or calls[0][0] != 'shell':
        raise ValueError('terminal output requires exactly one explicit shell action')
    values = {}
    for name, string, body in re.findall(r'<｜｜DSML｜｜parameter name="([^"]+)" string="(true|false)">(.*?)</｜｜DSML｜｜parameter>', calls[0][1], re.S):
        # Codex's shell transport may include execution metadata. The original
        # benchmark worker owns timeouts; only the explicit command is relayed.
        if name in {'justification', 'timeout_ms'}:
            continue
        if name not in {'command', 'final_output'}:
            raise ValueError('unsupported explicit terminal parameter')
        if name in values:
            raise ValueError('duplicate explicit terminal parameter')
        values[name] = body if string == 'true' else json.loads(body)
    if 'command' not in values:
        raise ValueError('terminal action is missing its command')
    values.setdefault('final_output', None)
    return values
