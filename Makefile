.PHONY: demo test

demo:
	python3 run_demo.py

test:
	python3 -m unittest discover -s tests -p "test_*.py" -v
