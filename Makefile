.PHONY: setup train resume visualize infer test-unit test-integration test-all clean generate-data help looped looped-train looped-eval looped-render

setup:
	pip install -e .
	pip install -e ".[dev]"

generate-data:
	python -m data.processor

train:
	python -m scripts.train --config config/base.toml

resume:
	python -m scripts.train --config config/base.toml --ckpt_path last

visualize:
	python -m scripts.visual_attn --checkpoint outputs/checkpoints/last.ckpt

infer:
	@if [ -z "$(IMG)" ] || [ -z "$(CKPT)" ]; then \
		echo "Usage: make infer IMG=path/to/img.png CKPT=path/to/model.ckpt"; \
	else \
		python -m scripts.infer --image_path $(IMG) --checkpoint_path $(CKPT); \
	fi

test-unit:
	pytest tests -m "not integration and not slow"

test-slow:
	pytest tests -m "slow"

test-integration:
	pytest tests -m "integration"

test-all:
	pytest tests

	
# --- v1.0: looped solver (trains on <= 15x15, tested up to 61x61) ---
looped: looped-train looped-eval looped-render

looped-train:
	python -m scripts.train_looped --config config/looped.toml

looped-eval:
	python -m scripts.eval_extrapolation --checkpoint outputs/looped/best.pt

looped-render:
	python -m scripts.render_looped --checkpoint outputs/looped/best.pt --video
