# Install the local synthetic demo

The verified native setup is Windows x64 with Python 3.11.9. Plan for an internet connection to download packages and the encoder once. Normal indexing and matching use the cached model locally. The development, lightweight CI, and security scanner environments have separate dependency profiles. [Engineering checks](engineering-checks.md)

## Windows PowerShell

During branch review, use `git clone --branch feat/portfolio-release https://github.com/kamakshimathu/Intelligent_Talent_Matching.git` in place of the clone command below.

```powershell
git clone https://github.com/kamakshimathu/Intelligent_Talent_Matching.git
Set-Location Intelligent_Talent_Matching
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python --version
& $python -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: pip==26.3.1 setuptools==84.2.1
& $python -m pip --isolated install --index-url https://download.pytorch.org/whl/cpu --only-binary=:all: --no-deps "torch==2.15.0+cpu"
& $python -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: --no-deps -r requirements-runtime-windows.txt -c constraints-runtime.txt
& $python -m pip check
```

The [Windows runtime inventory](../requirements-runtime-windows.txt) pins the complete application closure. The CPU Torch wheel comes from the PyTorch CPU index. All other application packages come from PyPI. The original [direct constraints](../constraints-runtime.txt) remain in force. The Windows file pins versions, and does not independently pin every wheel's bytes. [PyTorch installation](https://docs.pytorch.org/get-started/locally/)

Acquire the exact encoder snapshot in this environment. The dedicated cache under `.venv` keeps the demo independent of other Hugging Face caches.

```powershell
$env:HF_HUB_CACHE = "$PWD\.venv\hub"
$revision = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
& $python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='$revision', token=False, allow_patterns=['*.json', 'vocab.txt', 'model.safetensors'])"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
& $python resume_rag.py --model-revision $revision
& $python -m streamlit run app.py --server.address 127.0.0.1
```

The builder accepts the full local revision even when the cache has no `main` reference. The generation manifest records the exact encoder revision. Startup leaves model acquisition and index creation to the operator. A fresh build should finish with **36 processed documents and 180 chunks**. Open `http://127.0.0.1:8501` or the local URL printed by Streamlit. Versioned index generations are written under the ignored `faiss_index/` directory of this clone. [Hugging Face cache layout](https://huggingface.co/docs/hub/local-cache) · [FAISS operations](faiss-migration.md)

## Linux x64 reference commands

The merged release base passed the hosted Linux engineering and security checks, including native FAISS/SQLite fixture tests. A full Linux application-runtime installation, fresh encoder run, and browser smoke were unavailable locally. These reference steps preserve the CPU wheel selection and direct pins, and let pip resolve Linux transitive dependencies. Use the Windows inventory only on Windows x64. macOS application setup remains unverified.

```sh
git clone https://github.com/kamakshimathu/Intelligent_Talent_Matching.git
cd Intelligent_Talent_Matching
python3.11 -m venv .venv
python=.venv/bin/python
"$python" -m pip --isolated install --index-url https://download.pytorch.org/whl/cpu --only-binary=:all: --no-deps 'torch==2.15.0+cpu'
"$python" -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: -r requirements.txt -c constraints-runtime.txt 'torch==2.15.0+cpu'
"$python" -m pip check
export HF_HUB_CACHE="$PWD/.venv/hub"
revision=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
"$python" -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='$revision', token=False, allow_patterns=['*.json', 'vocab.txt', 'model.safetensors'])"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$python" resume_rag.py --model-revision "$revision"
"$python" -m streamlit run app.py --server.address 127.0.0.1
```

## Troubleshooting

| Issue | Check |
| --- | --- |
| Wrong Python or activation policy | Use the virtual environment executable shown above. Activation is optional. Confirm Python 3.11 before installing packages. |
| Dependency installation error | Check OS and architecture, the CPU index command, and then `pip check`. A missing wheel may indicate that the platform does not match the inventory. Avoid replacing the locked versions with unverified ones. |
| Missing model or first download fails | Check that `HF_HUB_CACHE` points to the same directory in acquisition, ingestion, and launch. Clear the offline environment flags for the one-time acquisition, then restore them. The exact revision must be present. |
| Missing or invalid index | Run the documented ingestion command from the clone or restore a known validated generation. The app never rebuilds the index on a search. |
| Port already in use | Add `--server.port 8502` and open the address shown at startup. |

The optional OpenAI file assistant is [a separate restricted integration](agent_architecture.md#model-directed-tool-safety). Leave it disabled for this walkthrough. Docker is deferred for V2. Use the native setup for the portfolio demonstration.
