# Bases e níveis de evidência

Projeto individual: **Luiz Felipe Steinck**. Professor: **Joceli Mayer**. EEL7815.

| Base | Conteúdo útil | Situação neste projeto | Limite |
|---|---|---|---|
| [SBU Shadow](https://www3.cs.stonybrook.edu/~minhhoai/projects/shadow.html) | Fotografias variadas e máscaras; teste anotado manualmente pelos autores | Pacote oficial recuperado; piloto determinístico de 80/20/80 implementado | Não representa bancada agrivoltaica; rótulos de treino recuperados automaticamente |
| [ISTD](https://github.com/DeepInsight-PCALab/ST-CGAN) | Triplas: imagem com sombra, máscara e imagem sem sombra | Fonte e licença identificadas; pacote não analisado | Imagem sem sombra não é medida radiométrica calibrada |
| Captura própria | Alvo fosco, anteparo e condições controladas | Aquisição/anotação implementadas; coleta pendente | Exige controlar exposição, refletância, geometria e agrupamento por sessão |

SBU permite uso não comercial e solicita citação no README do pacote. ISTD limita o uso a pesquisa e fins não comerciais. Dados e créditos permanecem com seus autores. A licença de bibliotecas não cobre automaticamente fotografias.

## O que cada evidência permite concluir

1. **30 testes automatizados** verificam operações e contratos de software. Não estimam precisão numa população de fotografias.
2. **Cenas artificiais** verificam recuperação de padrões e integração. Geometria, contraste e penumbra foram construídos; alto acerto não comprova generalização.
3. **Piloto SBU** mede segmentação numa amostra de fotografias com máscaras externas. Não é o teste SBU completo nem mede desempenho numa nova bancada.
4. **Bancada própria futura** permitirá avaliar transferência para o alvo e a câmera escolhidos, com teste reservado por sessão.
5. **Validação radiométrica** requer instrumentos, calibração e grandezas físicas. Não foi realizada e não pode ser substituída por fração de pixels escuros.

## Protocolo congelado do piloto

- Seleção por SHA256 de 20261022:stem, sem ordenar por resultado.
- 80 imagens de treino e 20 de validação do treino oficial; 80 do teste oficial.
- Máscaras convertidas por regra fixa: valor maior ou igual a 128 indica sombra; penumbra não removida.
- Grupos são imagens inteiras, com verificação de duplicação exata. Sem metadados de sessão não se garante independência semântica entre fotos similares.
- Mesmo pré-processamento para os quatro modelos: Gaussiano 3×3, sem gamma adicional, equalização, linearização, filtro espectral ou morfologia.
- Até 160 pixels por classe e imagem; StandardScaler ajustado somente no treino.
- kNN escolhe k em 3, 7 ou 15 na validação. Demais modelos usam configuração pré-fixada.
- F1 macro, IoU, BER e erro de área nos pixels das imagens de teste na resolução efetiva.
- Médias por imagem; IC exploratório de F1 por 2.000 reamostragens de imagens, condicionado à independência entre elas.
- Lista, hashes, configurações e versões na pasta evidence/sbu; sem corrigir rótulos a partir dos erros do modelo.

## Conteúdo e continuidade

Ensaios de frequência, aliasing, preservação do sinal e morfologia verificam etapas que não precisam ser aplicadas simultaneamente ao benchmark. Uma técnica pode piorar a segmentação. Escolher um filtro após observar o teste exigiria nova avaliação independente para sustentar sua vantagem.

Para a coleta própria, usar alvo claro fosco, câmera fixa preferencialmente perpendicular e referência geométrica. Registrar exposição, balanço, iluminação, distância e anteparo; incluir material escuro iluminado como controle. Separar sessões inteiras antes dos ajustes. Anotar referências independentemente da saída avaliada. Repetições de uma montagem não são experimentos independentes.

Retificação, escala em milímetros, campo plano/escuro, importação numérica de simulação e medição PAR/DLI não estão implementadas.
