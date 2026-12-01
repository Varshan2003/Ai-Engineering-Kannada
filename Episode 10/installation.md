python3.14 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -qU langchain-unstructured unstructured-client "unstructured[pdf]" python-magic
