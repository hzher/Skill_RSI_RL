"""Verifier-only Chat relay; upstream credentials remain in the host worker."""
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import socket
from threading import Lock, Thread
import time
from urllib.parse import urlsplit
from uuid import uuid4


def checked_judge_responses(root):
    """Require a completed visible answer for each verifier input, including fallbacks."""
    import hashlib
    groups, count, images, completed_tools = {}, 0, 0, 0
    for directory in sorted((Path(root) / 'judge-relay').iterdir()):
        request = json.loads((directory / 'request.raw').read_text())
        receipt = json.loads((directory / 'receipt.json').read_text())
        if receipt.get('http_status') != 200 or receipt.get('error_type') or not receipt.get('finished_at'):
            raise RuntimeError('original verifier API request failed; inspect retained judge-relay receipts')
        key = hashlib.sha256(json.dumps([request['model'], request['messages']], sort_keys=True).encode()).hexdigest()
        images += sum(part.get('type') == 'image_url' for message in request['messages']
                      if isinstance(message.get('content'), list) for part in message['content'])
        body = (directory / 'response.raw').read_text()
        if request.get('stream'):
            events = [json.loads(line[5:].strip()) for line in body.splitlines()
                      if line.startswith('data:') and line[5:].strip() != '[DONE]']
            completed = '[DONE]' in body
        else:
            events, completed = [json.loads(body)], True
        visible, finished, tool_finish, tool_calls = '', False, False, {}
        for event in events:
            for choice in event.get('choices') or []:
                message = choice.get('delta') or choice.get('message') or {}
                value = message.get('content')
                if isinstance(value, str):
                    visible += value
                elif isinstance(value, list):
                    visible += ''.join(p.get('text','') for p in value if isinstance(p, dict))
                if choice.get('finish_reason') == 'stop':
                    finished = True
                if choice.get('finish_reason') == 'tool_calls':
                    tool_finish = True
                for index, call in enumerate(message.get('tool_calls') or []):
                    item = tool_calls.setdefault(call.get('index', index), dict(name='', arguments=''))
                    function = call.get('function') or {}
                    item['name'] += function.get('name') or ''
                    item['arguments'] += function.get('arguments') or ''
        offered = {tool.get('function', {}).get('name') for tool in request.get('tools', [])}
        valid_tools = bool(completed and tool_finish and tool_calls)
        for call in tool_calls.values():
            try:
                valid_tools = valid_tools and call['name'] in offered and isinstance(json.loads(call['arguments']), dict)
            except (ValueError, TypeError):
                valid_tools = False
        completed_tools += bool(valid_tools)
        groups[key] = groups.get(key, False) or bool((visible.strip() and completed and finished) or valid_tools)
        count += 1
    if not groups or not all(groups.values()):
        raise RuntimeError('original verifier input has no completed visible answer or valid offered tool call; cannot use a fallback zero as reward')
    return dict(requests=count, distinct_inputs=len(groups), image_inputs=images,
                completed_tool_requests=completed_tools, all_inputs_completed=True)


@contextmanager
def judge_relay(root, settings):
    from skill_rsi.adapters.gateway import upstream_connection

    if set(settings) != {'model', 'upstream', 'credential_env'}:
        raise ValueError('judge routing requires model, upstream and credential_env')
    parsed = urlsplit(settings['upstream'])
    if (parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise ValueError('invalid verifier upstream URL')
    model, variable = settings['model'], settings['credential_env']
    if not isinstance(model, str) or not model.strip() or not isinstance(variable, str):
        raise ValueError('invalid verifier model or credential variable')
    credential = os.environ.get(variable, '').strip()
    if not credential or any(c.isspace() for c in credential):
        raise ValueError('verifier upstream credential is unavailable')
    output = Path(root) / 'judge-relay'
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    token = secrets.token_urlsafe(24)
    active, guard = set(), Lock()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(15)

        def log_message(self, *_):
            pass

        def do_POST(self):
            if self.path != '/' + token + '/v1/chat/completions':
                self.send_error(404)
                return
            directory = output / uuid4().hex
            directory.mkdir(mode=0o700)
            receipt = dict(started_at=datetime.now(timezone.utc).isoformat(), role='original_verifier', model=model)
            connection, started = None, False
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 32 * 1024 * 1024:
                    raise ValueError('invalid verifier request size')
                raw = self.rfile.read(length)
                if json.loads(raw).get('model') != model:
                    raise ValueError('verifier model differs from the frozen recipe')
                (directory / 'request.raw').write_bytes(raw)
                connection, absolute, proxy_headers = upstream_connection(parsed, 300)
                with guard:
                    active.add(connection)
                path = parsed.path.rstrip('/') + '/chat/completions'
                if absolute:
                    path = parsed.scheme + '://' + parsed.netloc + path
                connection.request('POST', path, body=raw, headers={**proxy_headers,
                    'Content-Type': 'application/json', 'Authorization': 'Bearer ' + credential})
                response = connection.getresponse()
                receipt['http_status'] = response.status
                self.send_response(response.status)
                self.send_header('Content-Type', response.getheader('Content-Type', 'application/json'))
                self.end_headers()
                started = True
                with (directory / 'response.raw').open('xb') as stream:
                    while chunk := response.read1(65536):
                        stream.write(chunk)
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except Exception as error:
                receipt['error_type'] = type(error).__name__
                if not started:
                    self.send_error(502)
            finally:
                if connection:
                    connection.close()
                    with guard:
                        active.discard(connection)
                receipt['finished_at'] = datetime.now(timezone.utc).isoformat()
                (directory / 'receipt.json').write_text(json.dumps(receipt, indent=2))

    server = ThreadingHTTPServer(('0.0.0.0', 0), Handler)
    server.daemon_threads, server.block_on_close = False, True
    thread = Thread(target=server.serve_forever, name='original-verifier-relay', daemon=True)
    thread.start()
    try:
        yield f'http://host.docker.internal:{server.server_port}/{token}/v1'
    finally:
        server.shutdown()
        thread.join(timeout=10)
        # Normal completed verification drains immediately. On trial cancellation
        # stop only this relay's unfinished upstream sockets, then join handlers
        # and preserve their incomplete/error receipts within worker cleanup.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with guard:
                if not active:
                    break
            time.sleep(.02)
        with guard:
            for connection in active:
                upstream_socket = connection.sock
                if upstream_socket:
                    try:
                        upstream_socket.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
        server.server_close()
