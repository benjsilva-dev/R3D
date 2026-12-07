# Núcleo Python

O pacote `recon3d` fica em `src/recon3d` e não depende da interface Streamlit. Inclui persistência de projetos/importações, seleção por hashes e parâmetros, execução versionada de COLMAP/OpenMVS por worker e subprocessos canceláveis em grupo, validação de PLY por Open3D, prévia de recorte sem escrita, filtros, limpeza de componentes de malha Poisson e transferência de cor por vizinho. Saídas registram origem, revisão e parâmetros; invalidações e falhas mantêm o último artefato bem-sucedido. Locks por projeto bloqueiam alterações incompatíveis. Os testes cobrem contratos, cancelamento real, recuperação e geometrias sintéticas. Poetry gerencia o pacote e dependências dentro do Docker Compose; não há venv Python nativo.

Na raiz do repositório, inicie o contêiner padrão:

```sh
docker compose up --build -d
docker compose exec recon3d-dev bash
```

Dentro do shell, na raiz do núcleo (`/workspace/core`):

```sh
poetry run python -c 'import recon3d; print(recon3d.environment_status())'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 poetry run pytest -q
```

O [guia de uso](../docs/README.md) descreve workspace, montagens, formatos, limites e limitações. O [README principal](../README.md) registra versões, testes e limitações do contêiner.
