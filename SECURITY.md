# Security

## Report a vulnerability

Report a vulnerability **privately** through GitHub's private reporting:

1. Open the repository's **Security** tab.
2. Choose **Report a vulnerability**.
3. State what you found, how to reproduce it, and what an attacker gains.

Repository: [github.com/theacidblack/HyperStrata](https://github.com/theacidblack/HyperStrata).

We answer in the advisory, fix the problem in the next build, and credit you unless you ask us
not to.

Small hardening ideas that are safe to discuss in public can go in a normal issue.

Supported: the latest build from this repository. Fixes go into the next build, not into older
copies.

## What the program exposes

The engine, `hyper`, opens no network port. It reads a model file and writes tokens. The Python
server in `serve/` is the only network part.

The server listens on `127.0.0.1` by default. Every setting below is in the run config, which the
lab writes, or in an environment variable.

- **Where it listens.** `127.0.0.1` by default. `--host 0.0.0.0` or `"host"` in the config opens
  it to your network. The server warns when it does that without an API key.
- **API key.** `"api_key"` in the config, or `STRATA_API_KEY`, is required on `/v1/*` and on every
  endpoint that shows the model's state, requests or answers (`/status`, `/metrics`, `/settings`,
  `/mcp`, `/props`, `/slots`, `/api/requests`, `/config`) and on every `POST`. The key is compared
  in constant time. Set one before you open the server to a network or put a tunnel in front of
  it.
- **Host check.** Without an API key, the server answers only requests whose `Host` is a name it
  knows: `localhost`, an IP address, the address it listens on, and, when it listens beyond this
  PC, this PC's name. Other names get 403. `"allowed_hosts"` adds names.
- **Origin check.** Without an API key, a browser `POST` to `/v1/*` from another web site gets
  403 unless that origin is the server's own page, `localhost`, an allowed host, or listed in
  `"trusted_origins"` or `"cors_origins"`. Settings changes, `/load`, `/unload` and MCP tools are
  accepted only as JSON from the server's own page or a trusted origin. A page elsewhere cannot
  change settings or run tools.
- **CORS** is off unless `"cors_origins"` lists origins. It applies only to `/v1/*`.
- **MCP tools** are opt-in. Only the servers named in the run config are available, and only to
  requests from the server's own page. The tools run with your user's rights, and the model
  decides when to call them.
- **The request monitor** (`/api-monitor`, which keeps the last prompts and answers in memory) is
  off unless `"api_monitor": true` is set. Apart from it, the server keeps the text and tokens of
  its last few prompts in process memory to encode the next turn faster. No endpoint shows them,
  and they are gone when the server stops.

The lab makes no network request except to `127.0.0.1` for the server's `/metrics` and to the
model folders you name.

## What to do before you open the server

1. Set `"api_key"` to a long random value.
2. Keep the server on `127.0.0.1` unless a client on another machine needs it.
3. Set `"cors_origins"` only when a web page must call it.
4. Leave MCP servers out of the config unless you use them.

This project has not had an outside security audit.
