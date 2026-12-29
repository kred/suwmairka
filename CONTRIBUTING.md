# Contributing

Thanks for considering a contribution to PCB Rebuild.

## Development setup

```bash
uv sync --extra desktop --extra dev
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q
```

The test suite covers the geometry pipeline, exports, CLI, desktop state/canvases, and offscreen Qt flows. Some local-only photo regression tests are skipped when their camera photos are not present.

## Pull requests

- Keep changes focused and include tests for behavior changes.
- Run the full test suite before opening a pull request.
- Follow the existing code style and avoid adding generated binaries, model weights, local caches, or personal photos.
- Update documentation when changing user-facing behavior or output formats.

## Reporting issues

Include the command or UI steps you used, the expected and actual result, your OS/Python version, and a minimal sample image or project description when geometry is involved. Do not attach private photos or personal data.
