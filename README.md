# Luz & Sombra · Nível I

Caracterização de padrões de luz e sombra por processamento de imagens, para apoiar futuros ensaios de protótipos agrivoltaicos. Projeto **EEL7815 / Nível I**, independente do monitor STS do Nível II.

**Estado inicial:** métodos implementados, experimento sintético reproduzível e testes de software. Fotografias, treinamento com capturas reais, calibração radiométrica e validação física permanecem pendentes. Não há resultados agrícolas ou de PAR/DLI.

## Abrir no navegador

No GitHub, escolha **Code → Codespaces → Create codespace on main**. Aguarde instalação, testes e treino sintético. Abra **Ports → Luz e Sombra (8000) → Open in Browser**, mantendo a porta privada. Dependências e programa são executados no seu próprio Codespace; não exigem login em outra ferramenta ou chave de API.

O servidor inicia automaticamente. Se necessário, no terminal:

```bash
python -m uvicorn webapp:app --host 0.0.0.0 --port 8000
```

## Executar localmente

Python 3.11 ou 3.12, ambiente virtual recomendado:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m luzsombra.demo
python -m uvicorn webapp:app --host 127.0.0.1 --port 8000
```

Abra http://127.0.0.1:8000. No Windows, ative o ambiente virtual antes dos comandos. A câmera é acessada pelo navegador, não pelo servidor. Em Codespaces a conexão HTTPS permite solicitar sua câmera local. A captura só começa ao clicar em Abrir webcam; não há áudio.

## Primeira experiência

1. A tela carrega uma cena **DEMO SINTÉTICA**, com referência geométrica. Escolha faixas, blocos ou círculo.
2. Compare Original, Sinal preservado, filtros, espectro, máscara e bordas.
3. Modifique uma etapa de cada vez. Compare o resultado com a referência, observando IoU e erro de área.
4. Selecione Centroide, kNN, LDA ou Naive Bayes na lista de métodos. Esses modelos foram treinados em outras cenas artificiais; o pré-processamento fica fixado no treino.
5. Veja o teste reservado em Experimento reservado. A cena interativa não é necessariamente uma cena reservada: os números da tabela vêm do experimento separado.
6. Baixe o ZIP de resultados para guardar PNGs, CSV, configuração e proveniência.

Para uma foto real, use upload ou webcam, recorte ROI em porcentagem e declare a origem. O servidor não grava automaticamente as fotos. Ele recebe os quadros de análise em memória; registros do serviço/infraestrutura são independentes da aplicação. O conjunto anotado fica na memória do navegador até ser exportado por sua ação.

## Conteúdos implementados

| Conteúdo | Implementação e limite |
|---|---|
| Aquisição/amostragem | Upload, webcam, ROI, redução com área ou vizinho; lado máximo 640 px antes da redução adicional |
| Linearização | Inversa sRGB opcional, sob hipótese explícita; não é calibração do sensor |
| Processamento pontual | Gamma; sinal anterior preservado |
| Equalização | Global e CLAHE, apenas na ramificação de processamento |
| Filtragem espacial | Gaussiana e mediana |
| Fourier 2D | `fft2`, potência logarítmica, média removida, janela Hann para diagnóstico |
| Frequência | Passa-baixas, passa-altas e notch gaussiano em pares simétricos; padding refletido |
| Limiarização/segmentação | Manual, Otsu e adaptativa gaussiana; máscara de regiões escuras |
| Morfologia | Abertura, fechamento e combinação com elemento elíptico |
| Bordas | Canny e magnitude de Sobel |
| Descritores | Componentes/áreas, frequência dominante, orientação e atributos locais de intensidade |
| Distância | Centroide e kNN ponderado pela distância |
| Estatística/supervisionado | LDA com regularização automática e Gaussian Naive Bayes |

Pico espectral não prova periodicidade: bordas isoladas também geram picos. A orientação indicada é a das faixas, a 90 graus do vetor de frequência, no plano da imagem. Frequências em ciclos/pixel da imagem analisada; espaçamento em pixels, sem conversão automática para mm. Sob perspectiva, não representam diretamente espaçamento físico.

## Treinamento sintético

```bash
python -m luzsombra.demo
```

Gera 18 cenas: 10 de treino, 4 de validação, 4 de teste. Cada cena pertence a um grupo separado; não há divisão aleatória de pixels de uma imagem entre conjuntos. Treino amostra classes de forma balanceada por cena. StandardScaler é ajustado somente no treino. A validação escolhe k em 3, 7 e 15; os demais modelos usam configuração pré-fixada. O teste é avaliado após a seleção. As métricas são médias por cena, sem tratar pixels como réplicas independentes. Penumbra gerada é excluída da referência (128). Essa exclusão deve ser considerada ao interpretar os números.

Os modelos são JSON numéricos, sem pickle. Inferência foi comparada com os estimadores scikit-learn nos testes. Os resultados, parâmetros efetivos, divisões e metadados ficam em `models/demo/evaluation.json`. Esses arquivos são gerados localmente e não precisam ser versionados.

## Capturas e treinamento reais

Em **Anotar referência**, pinte sombra, iluminado ou ignorado. Faça máscaras independentes do método que pretende avaliar. Uma máscara criada por Otsu e usada como verdade para avaliar Otsu não demonstra acurácia independente.

As referências devem ser PNG: **0 iluminado, 255 sombra, 128 ignorar**. Branco significa sombra, não objeto iluminado. Não use JPEG para rótulos. Imagem e referência devem ter a mesma dimensão original.

Adicione pares, grupo e divisão ao conjunto. Repetições da mesma montagem/alvo devem ficar no mesmo grupo; rótulos do conjunto de teste não devem orientar ajuste dos métodos. Exporte e extraia o ZIP em `data/` (não é necessário enviar fotos ao GitHub).

```bash
python -m luzsombra.demo --manifest data/manifest.json
```

O manifesto deve conter pelo menos dois grupos independentes em cada divisão. Essa é uma barreira mínima de software, não um tamanho amostral cientificamente suficiente. O exemplo estrutural está em `docs/manifest.example.json`. Os modelos reais ficam em `models/real/` e aparecem após recarregar a página. A CLI padrão usa o mesmo pré-processamento base da demonstração; parâmetros customizados podem ser fornecidos à função Python `train_experiment` com protocolo documentado.

Baixe suas anotações antes de recarregar/fechar a página. A tela de experimento mostra o benchmark sintético; para dados reais, leia `models/real/evaluation.json`. Ainda não há validação real nesta versão.

## O que o programa não mede

Fração de área classificada como sombra não é redução de PAR. A intensidade e seu CV são sinal de imagem sem calibração e não são automaticamente irradiância, PPFD, potência transmitida ou uniformidade física. Não converter para DLI. A inversa sRGB só é apropriada quando a codificação corresponde a essa hipótese; câmera automática, JPEG, exposição e balanço podem alterar as medidas.

Equalização e filtros podem melhorar a segmentação e simultaneamente apagar informação física. Por isso as estatísticas do sinal anterior ficam separadas. A região de interesse e a grade precisam ser equivalentes para futura comparação com simulação; não ler intensidades de um mapa colorido do FreeCAD como potência numérica.

Captura real exige alvo fosco, geometria conhecida, exposição e iluminação controladas, escala quando houver medidas em mm e referência independente. Calibração de escuro/campo plano, retificação por quatro pontos, importação numérica do FreeCAD e medição física ainda são expansões previstas, **não funcionalidades implementadas**.

## Organização

- `luzsombra/core.py`: aquisição numérica e processamento.
- `luzsombra/learning.py`: treino, seleção, avaliação e inferência JSON.
- `luzsombra/demo.py`: cenas artificiais e CLI de treino sintético/real.
- `webapp.py`, `web/`: interface web, análise, anotação e exportação.
- `tests/`: verificações matemáticas, de dados e de integração.
- `docs/`: protocolo inicial e fontes; não substituem proposta/relatório acadêmicos.
- `.devcontainer/`, `.github/`: execução no Codespaces e CI.

## Autoria e etapa seguinte

Implementação própria inicial para Luiz Felipe Steinck e equipe a definir. Não foi clonado nem incorporado código de repositórios acadêmicos de terceiros. As bibliotecas mantêm suas respectivas licenças; consulte `REFERENCIAS.md`. Não é atribuída automaticamente uma licença ampla às fotos, documentos ou código autoral.

A etapa 2 será elaborar a proposta do Nível I a partir do escopo testado e, posteriormente, o relatório com evidências reais disponíveis. STS e seu relatório de Nível II não foram alterados.
