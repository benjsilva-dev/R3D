# Reconstrução 3D Lab

Aplicação local para ilustrar técnicas de reconstrução 3D de objetos a partir de um conjunto de imagens. **Docker Compose é o ambiente padrão e necessário.** O núcleo Python em `core/` permanece independente da interface; `ui/` contém a aplicação web; `docs/` guarda a documentação de uso. O fluxo atual integra seleção, SfM com COLMAP CPU, densificação OpenMVS CPU, recorte/filtros, malha PLY e exportação versionada. Ele não promete precisão, escala métrica ou cobertura de superfícies não observadas.

## Host diagnosticado

Ambiente observado em 2026-12-05:

| Item | Detecção |
|---|---|
| Sistema/arquitetura | Ubuntu 26.04.1 LTS, x86_64 |
| CPU/memória | Intel Core i7-1355U, 12 CPUs lógicas; 30 GiB RAM |
| Docker/Compose | Docker 29.10.1, Compose 5.8.1; daemon acessível |
| Docker host graphics | Intel Iris Xe; sem `nvidia-smi`/`nvcc`, sem CUDA detectada |
| Host Python | Python 3.14.4; não usado para o ambiente do projeto |
| Host COLMAP | ausente no diagnóstico; fica dentro do contêiner |

O ambiente Poetry que havia sido criado no host para este repositório foi removido. Python e Poetry globais do sistema não foram alterados. O Dockerfile fixa o digest da imagem base; o lock Poetry fixa as dependências Python. Pacotes de sistema são obtidos dos repositórios Debian 13 (Trixie) durante o build.

## Iniciar o ambiente

Na raiz do repositório:

```sh
docker compose up --build -d
docker compose ps
```

Abra <http://localhost:8501>. A publicação é limitada a `127.0.0.1`. A imagem medida neste host tem aproximadamente 8,0 GiB; o primeiro build baixa e instala as dependências.

O código do repositório é montado em `/workspace`. O Dockerfile usa Python 3.14 sobre Debian 13, COLMAP dos repositórios Debian e OpenMVS v2.4.0 oficial pré-compilado. O build verifica o SHA-256 do pacote antes de extrair `InterfaceCOLMAP` e `DensifyPointCloud` em `/opt/openmvs-2.4.0/bin`. Se os IDs do usuário host forem diferentes, recrie a imagem assim:

```sh
DEV_UID="$(id -u)" DEV_GID="$(id -g)" docker compose up --build -d
```

Para trabalhar num shell dentro do contêiner:

```sh
docker compose exec recon3d-dev bash
```

Para rodar os testes:

```sh
docker compose exec recon3d-dev bash -c 'cd /workspace/core && poetry run pytest -q'
```

Depois de alterar dependências em `core/pyproject.toml`, atualize `core/poetry.lock` dentro do contêiner e reconstrua a imagem:

```sh
docker compose exec recon3d-dev bash -lc 'cd /workspace/core && poetry lock'
docker compose up --build -d
```

Para parar o ambiente:

```sh
docker compose down
```

## Projetos, importação e diagnóstico

Em <http://localhost:8501>, crie um projeto ou selecione um existente. Os dados persistem em `workspace/<id>` dentro do repositório, montado em `/workspace` no contêiner; eles permanecem após reinício. Não exclua essa pasta se precisar dos dados. IDs aceitam letras, números, `_` e `-`; projeto existente não é sobrescrito. Configuração e manifest são JSON UTF-8, schema versionado, caminhos relativos e timestamps UTC, gravados atomicamente.

Importe um diretório JPG/JPEG/PNG já disponível no contêiner. Por exemplo, use `/workspace/workspace/datasets/thu_mvs_dog/imagens/dog_images`. A importação é não recursiva; selecione a pasta que contém as imagens. O limite padrão por conjunto é 2 GiB, configurável via `RECON3D_MAX_IMPORT_GIB`. A aplicação preserva os originais e registra SHA-256, metadados e rejeições. Veja o [guia de uso](docs/README.md).

O download de dados públicos é uma etapa externa e explícita. Os dados locais em `workspace/` são preservados e ignorados pelo Git.

## Avaliar e selecionar imagens

A aba **Seleção de imagens** analisa o conjunto importado com variância do Laplaciano, galeria paginada, miniaturas, gráfico de distribuição, filtros e decisões manuais. O limite padrão da dimensão maior de análise é 1024 px; o parâmetro pode ser alterado e precisa ser reaplicado por análise explícita. A regra de nitidez é um indicativo, não comprova correspondência, pose, cobertura ou qualidade geométrica.

Limiar absoluto, relativo à mediana dos escores atuais e limite de quantidade geram uma prévia explícita. O limiar relativo usa a mediana global do conjunto analisado; limites confirmados persistidos podem ter valores por sessão. O histograma posiciona limiares confirmados/propostos pelo escore efetivo, não pelo multiplicador. Decisões manuais são preservadas. Uma regra confirmada é invalidada na reanálise e precisa ser revisada novamente; a galeria continua disponível no estado vazio. A lista com hash exato fica em `workspace/<id>/image_selection.json`. A nitidez não mede correspondência, cobertura ou qualidade geométrica.

## Reconstruir, tratar e exportar

1. A visão geral do projeto resume **Imagens → Câmeras e pontos → Nuvem densa → Tratamento → Malha → Resultados**. Botões abrem cada etapa pelo seletor acessível por teclado. A tela permanece útil antes de executar uma reconstrução; miniaturas 3D pesadas carregam apenas quando solicitadas.
2. Em **Reconstrução esparsa**, use pelo menos três imagens aceitas e atuais. A execução cria uma versão isolada, valida hashes, copia somente as entradas aceitas e executa extração, matching e mapper COLMAP em CPU. Matching exaustivo é o padrão para conjuntos moderados; sequencial exige ordem de captura conhecida. Modelos desconectados são listados e somente o maior avança, com aviso. O estado de registro vem dos nomes em `images.txt`, independentemente de haver centro de câmera calculável; projetos legados sem essa lista mostram estado desconhecido onde não há evidência. Quando os arquivos existem, a interface mostra a distribuição de `ERROR` por ponto 3D em pixels e desenha uma amostra determinística de pares de `two_view_geometries` sobre as imagens locais. `points2D` e `POINT3D_ID` em `images.txt` descrevem observações do modelo esparso e seus vínculos a pontos 3D, separados de matches brutos/verificados no banco. O erro por ponto não é erro por observação/imagem.
3. Em **Nuvem densa**, execute `image_undistorter`, `InterfaceCOLMAP` e `DensifyPointCloud` OpenMVS em CPU. O PatchMatch denso do COLMAP não é usado porque esta imagem foi compilada sem CUDA. As nuvens esparsa e densa são mostradas em escala de eixos compartilhada, com amostragem indicada; mais pontos não significa maior precisão.
4. **Tratamento da nuvem** permite pré-visualizar a caixa espacial antes de salvar nova versão. As contagens vêm do PLY completo; a figura diferencia amostras mantidas e removidas e mostra a caixa. Voxel e remoção estatística são opcionais.
5. **Malha** gera PLY por Poisson; normais são estimadas/orientadas quando faltam. Suavização Taubin é opcional e desativada por padrão. A limpeza remove faces degeneradas/duplicadas e componentes pequenas. Cores são transferidas ao vértice mais próximo; vértices sem suporte em novas saídas usam magenta como marcador, não textura nem cor observada.
6. **Resultados** lista estados, proveniência, métricas, avisos, prévia de malha simplificada por decimação QEM e downloads integrais. A prévia mantém conectividade durante a redução e usa cache limitado por arquivo/identidade/parâmetros; pode eliminar detalhes pequenos. A comparação compartilha limites dos eixos e vista inicial; rotação/zoom são independentes. Derivados antigos ficam marcados como desatualizados; falhas/cancelamentos preservam o último resultado válido.

Cada etapa apresenta uma explicação curta dos conceitos e limitações. As nuvens e malhas exibidas são resultados do projeto. A pontuação Laplaciana não mede correspondência nem qualidade 3D. Cor por vértice não é textura UV nem albedo.

O pipeline usa unidades arbitrárias até que uma referência métrica seja implementada. THU-MVS Dog tem três grupos de elevação visualmente identificáveis nos arquivos, mas o produto não infere poses de nomes; matching exaustivo não garante conectividade entre esses grupos. Um modelo desconectado ou uma taxa alta de registro não prova que o objeto inteiro foi coberto. A interface requer somente imagens, não vídeos ou uma segunda sessão. Origem/licenseamento continuam opcionais para o uso pessoal.

## Componentes e verificações

Neste host, Docker 29.10.1/Compose 5.8.1 construiu e iniciou a imagem Debian 13/Trixie com Python 3.14.10, Poetry 2.4.0, Open3D 0.20.0, COLMAP `3.10-2` e OpenMVS v2.4.0. Open3D requer `libusb-1.0-0` para importação nesta distribuição. O tamanho foi medido em execução anterior; versões dos pacotes de sistema podem mudar porque não estão todas fixadas.

### OpenMVS pré-compilado

A candidata é o asset oficial [`OpenMVS_Ubuntu_x64.zip`, release v2.4.0](https://github.com/cdcseacave/openMVS/releases/tag/v2.4.0), SHA-256 `7104ae1ddd6ca38fbca9e0e4a70b20af59e21e0b497eb7181c864fbf38ca8d00`. A API da release publicou o mesmo digest. O pacote contém 11 executáveis (474 MB extraídos); a imagem instala somente `InterfaceCOLMAP` e `DensifyPointCloud` (cerca de 78 MB extraídos). O código OpenMVS usa AGPL-3.0; a release e os avisos de dependências devem ser consultados antes de redistribuir a imagem. O OpenMVS não substitui SfM: executar COLMAP para reconstrução esparsa e `image_undistorter`, importar o diretório denso COLMAP com `InterfaceCOLMAP`, e então densificar com `DensifyPointCloud`.

A release Ubuntu x64 não é compatível com Debian 12: em contêiner baseado em Bookworm ambos os executáveis exigiram `GLIBC_2.38`, `GLIBCXX_3.4.31` e `GLIBCXX_3.4.32`, não encontrados. Debian 13 (Trixie), com `libgomp1`, resolveu essas dependências. O Dockerfile fixa o digest da base Trixie e confere o hash do arquivo no build. A imagem Trixie de base observada tinha 178.298.961 bytes; a imagem anterior do projeto tinha 8.413.732.266 bytes. A primeira exportação ficou sem progresso e foi interrompida; a retomada completou em 253,6 s. Os caches BuildKit foram preservados.

O fluxo foi validado em um contêiner descartável Debian 13 com o conjunto ETH3D “door” (7 fotos, 75 MiB compactados), obtido de <https://www.eth3d.net/data/door_dslr_undistorted.7z>. O site ETH3D declara licença CC BY-NC-SA 4.0. COLMAP 3.10 (`without CUDA`) registrou 7/7 imagens; o analisador reportou 3.000 pontos, 12.325 observações, erro médio de reprojeção 0,610932 px. `InterfaceCOLMAP` importou 7 imagens/3.000 pontos. `DensifyPointCloud` usou `--max-threads 4`, em contêiner limitado a 4 CPUs e sem GPU, e concluiu em 50,755 s com 195.311 pontos densos. O PLY denso (14.363.082 bytes) foi reaberto com Open3D; a nuvem esparsa (45.178 bytes) também foi reaberta. Contagens observadas: 3.000 esparsos versus 195.311 densos, ambos com cor. A contagem confirma que a saída não é cópia da esparsa, mas não mede precisão.

O serviço Compose responde em `127.0.0.1:8501`; a validação integrada em THU-MVS Dog está registrada abaixo.

Para diagnosticar os executáveis no contêiner ativo:

```sh
docker compose exec recon3d-dev InterfaceCOLMAP --help
docker compose exec recon3d-dev DensifyPointCloud --help
```

Ambos executáveis imprimem a ajuda completa, mas retornam código 1 quando chamados com `--help`; nessa condição, o log identifica OpenMVS v2.4.0 e não indica falha de carregamento.

`DensifyPointCloud --max-threads N` limita o uso de CPU; a ajuda observada não lista opções CUDA/GPU. Os logs ETH3D acima registram OpenMVS 2.4.0 em CPU. COLMAP informa `without CUDA`; `patch_match_stereo -h` falha com `Dense stereo reconstruction requires CUDA, which is not available on your system.`

Verificações executadas no contêiner:

- `poetry check --lock`: `All set!`.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 poetry run pytest -q`: suíte atual registrada na tarefa M0; incluiu AppTest, transações, recuperação, limites, falhas e jobs assíncronos.
- Importação de `open3d` 0.20.0 e do pacote `recon3d` 0.1.0.
- `colmap -h`, `feature_extractor -h` e `exhaustive_matcher -h` executados; extração/matching SIFT expõem opção CPU.
- `patch_match_stereo -h` retorna `Dense stereo reconstruction requires CUDA, which is not available on your system.`
- Aplicação acessível pelo host em `127.0.0.1:8501`, HTTP 200.

Na imagem padrão atual (Debian 13), SfM COLMAP e OpenMVS denso usam CPU. A etapa densa aplica limites de threads e resolução.

### Execução integrada — THU-MVS Dog

O projeto separado `workspace/fluxo3d_dog_20261206` importou 60 imagens 1280 × 1024. Foram aceitas 23 imagens do maior modelo previamente registrado no conjunto; as outras 37 ficaram importadas e rejeitadas somente nesse projeto. A escolha foi baseada em câmeras que já estavam registradas, sem inferir poses pelos nomes. Na validação mais recente, o fluxo foi acionado nas abas do navegador: COLMAP registrou 23/23 em um modelo, com 6.196 pontos, 23 centros de câmera e reprojeção média de 0,333 px em 157,01 s (matching exaustivo, 4 threads, dimensão máxima 1.600 px e até 8.192 características por imagem).

OpenMVS v2.4.0 densificou em CPU com quatro threads, resolução máxima de 1.200 px e três vistas por estimativa em 127,49 s. O PLY exportado e reaberto pelo produto contém 539.140 pontos RGB (27.496.406 bytes), com propriedades padrão de vértice XYZ/RGB; o arquivo intermediário bruto OpenMVS (38.572.819 bytes, incluindo listas adicionais) também foi preservado. Um recorte XYZ aplicado na interface preservou 530.824 pontos coloridos. A malha Poisson, profundidade 8 e sem suavização, reabriu com 135.135 vértices e 270.040 faces; a transferência por vizinho suportou 129.218 vértices e deixou 5.917 sem suporte próximo. O arquivo PLY tem 10.402.731 bytes. Os workers registraram ainda 4,41 s para tratamento e 9,42 s para malha. A aba Resultados, após reiniciar o contêiner, voltou a exibir as versões e os downloads; foi conferido um download PLY no navegador. Escala e referencial são desconhecidos; os números e a aparência não certificam precisão ou cobertura. A execução e suas versões estão preservadas no projeto de validação. A verificação complementar de importação no Blender Flatpak e da diferença de faces está descrita no [guia](docs/README.md).

Consulte a [documentação e os experimentos](docs/README.md).
