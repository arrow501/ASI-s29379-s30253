FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    MODEL_PACKAGE_PATH=/opt/asi/models/production \
    PERSISTENCE_MODE=disabled PORT=8000 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /opt/asi
COPY constraints.txt ./
COPY requirements/api-runtime.txt requirements/
RUN python -m pip install --no-cache-dir -r requirements/api-runtime.txt
COPY pyproject.toml README.md ./
COPY src/asi_project/ src/asi_project/
RUN python -m pip install --no-cache-dir --no-deps . && python -m pip check \
    && groupadd --gid 10001 asi && useradd --uid 10001 --gid 10001 --no-create-home asi \
    && install -d -o asi -g asi /var/lib/asi
COPY data/06_models/production/ models/production/
COPY data/06_models/production.wandb.json models/production.wandb.json
RUN chmod -R a+rX models && python -c "from pathlib import Path; from asi_project.api.app import _read_model_receipt; from asi_project.model_package import load_model_package; p=Path('/opt/asi/models/production'); r=_read_model_receipt(p); assert r['artifact_ref']=='wnukdominika-polish-japanese-academy-of-information-tec/ASI-s29379-s30253/bank-marketing-model:v0'; load_model_package(p)"
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "asi_project.api"]
