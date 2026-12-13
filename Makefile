PYTHON := .venv/bin/python
PIN := 263734d63c2e3c63a2252b646429c9a2d11f3e5a
.PHONY: setup build check test export
setup:
	uv venv --python 3.14 --allow-existing
	uv pip install --python $(PYTHON) websockets==17.4
	test -d .pyncd || git clone https://github.com/mit-zardini-lab/pyncd.git .pyncd
	git -C .pyncd checkout --detach $(PIN)

build:
	$(PYTHON) build.py

check: build
	$(PYTHON) verify.py

test: check
	node test.cjs

export: check
	node render.cjs
	pdfunite out/pdf/[0-9][0-9]-*.pdf out/circuits.pdf
