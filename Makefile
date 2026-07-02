.PHONY: setup run clean

setup:
	chmod +x setup.sh run.sh
	./setup.sh

run:
	chmod +x run.sh
	./run.sh

clean:
	rm -rf .venv __pycache__ src/**/__pycache__
	rm -rf outputs data/raw data/processed
