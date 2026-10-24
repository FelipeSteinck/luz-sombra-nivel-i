# Primeiro piloto: software e geometria, antes de radiometria

Este é um roteiro de execução técnica, não a proposta acadêmica final. Nenhuma aquisição real foi realizada pelo assistente.

1. Montar alvo plano fosco, câmera fixa e fonte estável. Registrar câmera, resolução, exposição/ISO/balanço disponíveis, distância, orientação e iluminação ambiente. Não presumir que uma webcam oferece controles manuais.
2. Produzir padrões com máscaras opacas: faixas com duas larguras, blocos e abertura circular. Registrar geometria e imagem de referência sem máscara. Incluir desafios reais de penumbra e contraste, sem rótulos retrospectivos escolhidos para favorecer o método.
3. Repetir capturas com reposicionamento e organizar grupos por montagem, não por arquivo. Reservar grupos de validação e teste antes de ajustar parâmetros. Pixels não são réplicas independentes.
4. Delimitar ROI no plano do alvo; para mm, primeiro calibrar geometria/escala. A versão inicial calcula em pixels, com ROI retangular. Não há retificação automática.
5. Anotar manualmente regiões iluminadas/sombreadas e ignoradas; fazer revisão cruzada em parte das imagens. Documentar o significado da penumbra e a cobertura anotada. Máscara parcial só avalia os pixels cobertos.
6. Comparar resolução/antialias, processamento pontual/contraste, filtro espacial/espectral, morfologia e métodos de segmentação. Alterar um fator de cada vez no desenvolvimento; manter teste fechado para seleção.
7. Treinar Centroide/kNN/LDA/Naive Bayes com dados próprios. Os modelos da primeira demonstração foram treinados apenas em cenas artificiais; não são modelos reais.
8. Reportar IoU da sombra, macro-F1/BA com classes fixas, erro de área em pontos percentuais e variação por cena. Relacionar erros a padrões específicos. Quando a máscara for parcial, o erro de área é restrito aos pixels rotulados.
9. Examinar o pico espectral com a imagem: uma borda isolada também tem energia em frequência. A orientação é da faixa, não a direção do vetor de frequência. Não interpretar filtragem de faixas verdadeiras como melhoria de iluminação.
10. Somente depois de caracterizar sensor/alvo/iluminação, decidir se sinal relativo pode apoiar comparação quantitativa de uniformidade. PAR/DLI e captura de potência continuam exigindo referência física apropriada. Importar dados numéricos, não cores das figuras, para futura comparação com FreeCAD.

Conclusão desta etapa: software executável, exemplos sintéticos e roteiro de coleta. Não há medição de material, validação física ou resposta de plantas. Proposta e relatório serão elaborados na etapa seguinte com esse estado documentado.
