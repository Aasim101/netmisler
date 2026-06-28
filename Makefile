.PHONY: setup index start demo precompute train benchmark clean docker-up docker-down test

setup:
	pip install -r requirements.txt
	bash scripts/download_models.sh
	python scripts/build_kb_index.py

index:
	python scripts/build_kb_index.py

start:
	bash scripts/start_all.sh

demo:
	NOVA_MODE=demo python ui/dashboard.py

precompute:
	python scripts/precompute_demo.py

train-screener:
	python scripts/collect_teacher_labels.py
	python scripts/train_screener_script.py

benchmark:
	python eval/metrics.py --dataset eval/dataset/ --output eval/results/

test:
	pytest tests/ -v

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf /tmp/nova_uploads/* 2>/dev/null || true

docker-up:
	docker compose up -d

docker-down:
	docker compose down
