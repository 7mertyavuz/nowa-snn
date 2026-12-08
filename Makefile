PYTHON ?= python3

.PHONY: lint test gates demos cpp clean

lint:
	$(PYTHON) -W error::SyntaxWarning -m compileall -q benchmarks demos docs tests .

test:
	$(PYTHON) -m pytest tests/ -q

gates:
	$(PYTHON) nowa_env.py
	$(PYTHON) core.py
	cd benchmarks && NOWA_GPU=0 $(PYTHON) tests_equiv.py
	cd benchmarks && NOWA_GPU=0 $(PYTHON) test_locality_certificate.py
	cd benchmarks && NOWA_GPU=0 $(PYTHON) test_grow_er_isolation.py
	cd benchmarks && NOWA_GPU=0 $(PYTHON) test_ssm_bridge.py
	cd benchmarks && NOWA_GPU=0 $(PYTHON) test_bptt_gate.py

demos:
	MPLBACKEND=Agg $(PYTHON) demos/apoptosis_demo.py
	MPLBACKEND=Agg $(PYTHON) demos/homeostasis_demo.py
	$(PYTHON) merge.py

cpp:
	$(PYTHON) -m pip install pybind11
	c++ -O3 -Wall -shared -std=c++17 -fPIC $$($(PYTHON) -m pybind11 --includes) nowacore.cpp -o nowacore$$($(PYTHON)-config --extension-suffix)

clean:
	rm -rf .pytest_cache build dist *.egg-info .ruff_cache *.so
	find . -name "__pycache__" -type d -exec rm -rf {} +
