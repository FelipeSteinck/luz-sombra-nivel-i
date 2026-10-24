# Referências técnicas e leituras complementares

Documentação técnica consultada em 22/10/2026; bibliografia complementar ampliada e registros conferidos em 24/10/2026. A organização do programa, o gerador, o servidor, a interface e o protocolo de avaliação foram desenvolvidos neste projeto. Os algoritmos clássicos são implementados explicitamente ou executados pelas bibliotecas identificadas. As fontes de bases de imagens identificam a procedência dos dados e das máscaras.

## Documentação técnica e fontes dos dados

- OpenCV, Fourier 2D: https://docs.opencv.org/4.13.0/de/dbc/tutorial_py_fourier_transform.html
- OpenCV, equalização/CLAHE: https://docs.opencv.org/4.13.0/d5/daf/tutorial_py_histogram_equalization.html
- OpenCV, limiarização: https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html
- OpenCV, morfologia: https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
- scikit-learn, LDA: https://scikit-learn.org/stable/modules/lda_qda.html
- scikit-learn, vizinhos: https://scikit-learn.org/stable/modules/neighbors.html
- scikit-learn, Naive Bayes: https://scikit-learn.org/stable/modules/naive_bayes.html
- SBU, fonte das fotografias e máscaras usadas no piloto: https://www3.cs.stonybrook.edu/~minhhoai/projects/shadow.html
- ISTD, base alternativa identificada e ainda não empregada nos ensaios: https://github.com/DeepInsight-PCALab/ST-CGAN

## Leituras complementares para aprofundamento

Estas obras são sugestões adicionais para o leitor. Não se atribui a elas uma consulta integral durante o desenvolvimento nem se apresentam seus resultados como experimentos deste projeto. A numeração C1-C12 coincide com a proposta e o relatório.

| Item | Obra | Tema e acesso |
|---|---|---|
| C1 | R. C. Gonzalez e R. E. Woods, *Digital Image Processing*, 4ª ed., Pearson, 2018. ISBN 9780133356724. | Amostragem, realce, filtros, segmentação e descritores. [Página dos autores](https://www.imageprocessingplace.com/DIP-4E/dip4e_main_page.htm). |
| C2 | R. Szeliski, *Computer Vision: Algorithms and Applications*, 2ª ed., Springer, 2022. | Formação de imagem e geometria. [Página do autor](https://szeliski.org/Book/). |
| C3 | J. W. Cooley e J. W. Tukey, “An algorithm for the machine calculation of complex Fourier series”, *Mathematics of Computation*, 19(90), 297-301, 1965. | FFT. [DOI](https://doi.org/10.1090/S0025-5718-1965-0178586-1). |
| C4 | S. M. Pizer et al., “Adaptive histogram equalization and its variations”, *Computer Vision, Graphics, and Image Processing*, 39(3), 355-368, 1987. | Equalização adaptativa e limitação de contraste. [DOI](https://doi.org/10.1016/S0734-189X(87)80186-X). |
| C5 | N. Otsu, “A threshold selection method from gray-level histograms”, *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62-66, 1979. | Limiarização automática. [DOI](https://doi.org/10.1109/TSMC.1979.4310076). |
| C6 | P. Soille, *Morphological Image Analysis: Principles and Applications*, 2ª ed., Springer, 2003. | Morfologia e análise de regiões. [DOI](https://doi.org/10.1007/978-3-662-05088-0). |
| C7 | J. Canny, “A computational approach to edge detection”, *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-8(6), 679-698, 1986. | Detecção e localização de bordas. [DOI](https://doi.org/10.1109/TPAMI.1986.4767851). |
| C8 | T. M. Cover e P. E. Hart, “Nearest neighbor pattern classification”, *IEEE Transactions on Information Theory*, 13(1), 21-27, 1967. | Classificação por proximidade. [DOI](https://doi.org/10.1109/TIT.1967.1053964). |
| C9 | T. Hastie, R. Tibshirani e J. Friedman, *The Elements of Statistical Learning*, 2ª ed., Springer, 2009. | Classificadores e avaliação supervisionada. [Página dos autores](https://hastie.su.domains/ElemStatLearn/). |
| C10 | B. Efron, “Bootstrap methods: Another look at the jackknife”, *The Annals of Statistics*, 7(1), 1-26, 1979. | Reamostragem e incerteza. [DOI](https://doi.org/10.1214/aos/1176344552). |
| C11 | S. Varma e R. Simon, “Bias in error estimation when using cross-validation for model selection”, *BMC Bioinformatics*, 7, art. 91, 2006. | Separação entre seleção de modelos e avaliação. [DOI](https://doi.org/10.1186/1471-2105-7-91). |
| C12 | O. Burggraaff et al., “Standardized spectral and radiometric calibration of consumer cameras”, *Optics Express*, 27(14), 19075-19101, 2019. | Calibração e limites radiométricos. [DOI](https://doi.org/10.1364/OE.27.019075). |

SPECTACLE, associado à leitura C12, é uma possibilidade para uma futura etapa de calibração; a calibração radiométrica permanece pendente neste projeto.
