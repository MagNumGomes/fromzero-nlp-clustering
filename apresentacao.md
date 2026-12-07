# FromZero — agrupamento de trilhas de aprendizagem

## Slide 1 — Problema

**Como organizar documentos de trilhas de aprendizagem por semelhanca de conteudo?**

- Catalogos de cursos e trilhas podem conter textos extensos e variados.
- A proposta agrupa descricoes sem usar as categorias de referencia como entrada.
- Aplicacao: explorar proximidade tematica e apoiar a descoberta de trilhas relacionadas.

## Slide 2 — Dados

- 24 descricoes didaticas criadas para demonstracao: programacao, desenvolvimento web, dados, inteligencia artificial, nuvem/operacoes e seguranca.
- Cada documento combina titulo e descricao.
- A coluna `area_referencia` serve apenas para apoiar a leitura posterior; nao e usada para formar os grupos.
- A base pode ser substituida por CSV proprio com `titulo` e `conteudo`.

## Slide 3 — Preparacao e representacao

- Normalizacao de caixa e acentos, tokenizacao e remocao de palavras funcionais comuns.
- **TF-IDF:** atribui peso maior a termos distintivos nos documentos.
- **Word2Vec:** aprende vetores de palavras no corpus e representa o documento pela media dos vetores de seus tokens.
- No exemplo, Word2Vec e treinado na propria base pequena; isso demonstra o pipeline, mas nao produz embeddings gerais de alta qualidade.

## Slide 4 — Agrupamento hierarquico Ward

- Cada documento vira um vetor numerico.
- O algoritmo comeca com um grupo por documento e une grupos sucessivamente.
- Ward escolhe a fusao que minimiza o aumento da variancia intragrupo.
- A distancia usada e euclidiana; o dendrograma mostra a ordem e a altura das fusoes.

## Slide 5 — Interface e resultados

- Selecionar TF-IDF ou Word2Vec e o numero de grupos.
- Ler o dendrograma e observar os documentos na projecao PCA.
- Consultar termos frequentes e textos de cada grupo.
- Exportar resultados como CSV.
- A silhouette indica coesao/separacao relativa, mas nao certifica que os grupos estejam semanticamente corretos.

## Slide 6 — Como demonstrar

1. Executar `python -m streamlit run app.py`.
2. Mostrar a base demonstrativa e as colunas de entrada.
3. Escolher TF-IDF e comparar resultados com Word2Vec mantendo o numero de grupos.
4. Alterar o numero de grupos e explicar como o dendrograma e o corte se relacionam.
5. Abrir os documentos e termos frequentes de cada grupo; baixar o CSV.

## Slide 7 — Conclusoes e limitacoes

- O agrupamento hierarquico oferece uma visao exploratoria da organizacao dos textos.
- TF-IDF tende a destacar sobreposicao de termos; Word2Vec pode refletir proximidade entre palavras, mas depende de um corpus representativo.
- Resultados dependem do corpus, pre-processamento, representacao e numero de grupos escolhido.
- Proximidade no mapa PCA e aproximada; avaliar qualitativamente os textos e comparar configuracoes continua essencial.

## Referencia

Notebook didatico de agrupamento hierarquico: [fabriciogmc/natural_language_processing — hierarchical_document_clustering.ipynb](https://github.com/fabriciogmc/natural_language_processing/blob/main/python/applications/hierarchical_document_clustering.ipynb).
