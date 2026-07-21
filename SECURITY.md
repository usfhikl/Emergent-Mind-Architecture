# Security Policy

## Scope

Emergent Mind Architecture is a research prototype intended for local,
offline experimentation. It does not open network ports, does not make
outbound network calls in its default (classical or null-backend
hybrid) configuration, and does not process untrusted user-supplied
code.

If you configure a real quantum hardware backend (see
`docs/quantum_layer.md`, "Real hardware"), you are responsible for
securing your own cloud-provider credentials; this project does not
store, transmit, or manage any such credentials itself.

## Reporting a vulnerability

If you find a security issue (e.g. unsafe deserialization of
`core.snapshot()` output, or an unsafe `eval`/`exec` path), please open
a private security advisory on the repository rather than a public
issue, and include:

- A description of the issue and its potential impact.
- Steps to reproduce.
- The version/commit affected.

We aim to acknowledge reports within 5 business days.

## Known limitations relevant to security

- `EMAConfig.from_yaml` uses `yaml.safe_load`, not `yaml.load`, to avoid
  arbitrary object deserialization from untrusted YAML files.
- `core.snapshot()` / `core.restore()` serialize NumPy arrays via plain
  Python dicts (no `pickle` is used); if you persist snapshots to disk
  with a serialization layer of your own choosing (e.g. `pickle`,
  `joblib`), be aware that `pickle`-based formats are unsafe to load
  from untrusted sources, independent of anything in this project.
