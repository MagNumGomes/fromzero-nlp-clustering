# FromZero — agrupamento de trilhas de aprendizagem

Aplicacao didatica de agrupamento hierarquico aglomerativo com o criterio de Ward. A interface permite comparar duas representacoes textuais — TF-IDF e Word2Vec — e visualizar os grupos em um dendrograma e em uma projecao PCA.

## Executar

Requer Python 3.10 ou superior.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Escolha a representacao e o numero de grupos na barra lateral. Para analisar outra base, envie um JSON com os campos `titulo` e `conteudo`; o campo opcional `area_referencia` pode ser exibido para apoiar a interpretacao, mas nao participa do agrupamento. Sao necessarios pelo menos tres documentos validos. A base incluida em `dados/trilhas_aprendizagem.json` e demonstrativa e contem 24 descricoes preparadas para a atividade, distribuidas por temas de programacao, web, dados, IA, nuvem e seguranca. Os resultados tambem podem ser baixados em JSON.

O JSON deve conter uma lista de objetos, por exemplo:

```json
[
  {"titulo": "Python", "conteudo": "Variaveis e funcoes"},
  {"titulo": "Web", "conteudo": "HTML e CSS"},
  {"titulo": "Dados", "conteudo": "Analise de dados"}
]
```

## Metodo

1. Normaliza caixa e acentos, separa tokens e remove palavras funcionais comuns em portugues.
2. Concatena titulo e conteudo de cada documento.
3. Cria vetores TF-IDF ou calcula a media dos vetores Word2Vec das palavras do documento.
4. Aplica `scipy.cluster.hierarchy.linkage` com `method="ward"` e distancia euclidiana; corta a arvore no numero de grupos escolhido.
5. Exibe uma silhouette euclidiana, o dendrograma, uma projecao PCA e os documentos de cada grupo.

Ward une os grupos cuja fusao causa o menor aumento da variancia intragrupo. A silhouette e uma medida indicativa de coesao e separacao, nao uma validacao semantica. A projecao PCA e apenas visual: as coordenadas em duas dimensoes nao sao as distancias usadas na clusterizacao. O Word2Vec aqui e treinado na propria base; em um corpus pequeno, seus vetores sao demonstrativos e nao devem ser tratados como representacoes semanticas gerais.

## Testes

```powershell
python -m unittest -v
```

## Referencia didatica

O fluxo de linkage Ward, visualizacao do dendrograma e corte em clusters foi adaptado conceitualmente do notebook [hierarchical_document_clustering.ipynb](https://github.com/fabriciogmc/natural_language_processing/blob/main/python/applications/hierarchical_document_clustering.ipynb). Esta implementacao e independente e direcionada ao tema de trilhas de aprendizagem.
