FROM python:3.12-slim

WORKDIR /usr/app

# Install pinned dependencies (CPU-only torch), then download the TabICL
# checkpoint at build time so the container does not need the internet later
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -c "from tabicl import TabICLClassifier; X=[[i, i % 3] for i in range(20)]; y=[i % 2 for i in range(20)]; TabICLClassifier(checkpoint_version='tabicl-classifier-v2-20260212.ckpt', device='cpu').fit(X, y)"

COPY setup.cfg pyproject.toml ./
RUN mkdir src
COPY src src/

RUN pip install --no-cache-dir .

ENTRYPOINT [ "penguin_predict" ]
