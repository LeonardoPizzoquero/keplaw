# keplaw

[![ci](https://github.com/LeonardoPizzoquero/keplaw/actions/workflows/ci.yml/badge.svg)](https://github.com/LeonardoPizzoquero/keplaw/actions/workflows/ci.yml)

**Descobre a fórmula por trás de uma tabela de números. Leis exatas costumam levar poucos segundos. Escrito em
Rust, para terminal, Python e agentes de IA.**

[English](README.md)

Oito planetas, a distância deles até o Sol e a duração do ano de cada um:

```
$ keplaw examples/planets.csv
  size     R2  R2 on new rows  formula
     1  -0.001          -0.307  13000
     3  0.961           0.883  1810*distance_au
     4  0.981           0.888  69.5*distance_au**2
*    5  0.999           0.999  365.064*distance_au**1.5
...
period_days = 365.064*distance_au**1.5
```

Essa é a terceira lei de Kepler. Outros programas para essa tarefa (*regressão simbólica*) fazem fórmulas aleatórias
competirem e sofrerem mutações. O keplaw calcula: testa todos os pares de milhares de expressões curtas com álgebra
linear.

## Resultados

Comparação com o [PySR](https://github.com/MilesCranmer/PySR) 2.7.3 nos mesmos dados e no mesmo computador (Ryzen 5 3500X), com 4 threads
e 30 segundos por problema. Cada prova foi aberta **uma única vez**, com o código congelado e a meta escrita antes.

**Achar uma lei conhecida.** 112 equações das aulas de Feynman, resolvidas para outra variável para que nenhum programa
as conheça de cor, e 14 equações diferenciais. A lei só conta se também valer em faixas duas vezes mais largas.

| 126 leis | keplaw | PySR |
|---|---|---|
| números exatos | **104** | 65 |
| números com 1% de erro | **108** | 88 |
| tempo mediano, números exatos | **1,1 s** | 30 s |

**Prever linhas de tabelas reais.** 27 tabelas sem lei conhecida, de vinhedos a concreto. Vitória é um R² mediano em
linhas escondidas maior por mais de 0,01.

| 27 tabelas | vitórias | derrotas | empates |
|---|---|---|---|
| keplaw contra PySR | **14** | 5 | 8 |
| keplaw contra regressão linear | **14** | 8 | 5 |
| keplaw contra LightGBM (19 tabelas maiores) | 6 | **7** | 6 |

As fórmulas tiveram 20 símbolos na mediana; as do PySR, 31.

**A versão publicada.** Depois das provas, o código foi reescrito para ficar legível, e alguns defeitos foram corrigidos. A
versão 0.1.0 repetiu as mesmas provas: 112 leis com números exatos (mediana de 3 segundos), 115 com 1% de erro, e 15
vitórias, 4 derrotas e 8 empates contra o PySR nas tabelas, com 13 símbolos na mediana. Esses dados já eram conhecidos,
então isso só mostra que nada piorou.

### Limites

- **Em tabelas bagunçadas, a vantagem sobre o PySR pode ser sorte.** Com 14 vitórias e 5 derrotas, só o acaso daria uma
  diferença dessas em cerca de 6% dos casos. Uma versão anterior perdeu do PySR em outras 21 tabelas, por 1 a 8.
- **30 segundos é pouco para o PySR.** Ele continua melhorando com o tempo; rodadas mais longas não foram comparadas.
- **Fórmula nem sempre é a melhor ferramenta.** Em 8 das 27 tabelas, uma regressão linear simples previu melhor.
- Leis longas, com várias funções umas dentro das outras, muitas vezes não são encontradas.
- Funciona bem com até cerca de 10 colunas de entrada. Com mais, escolha as prováveis com `--inputs`.
- Tabelas maiores são pesquisadas em 2.000 linhas sorteadas.

## Instalação

```bash
pip install keplaw            # Python 3.11 ou mais novo; traz o comando junto
```

Programas que não precisam de Python estão na [página de versões](https://github.com/LeonardoPizzoquero/keplaw/releases). Com Rust:
`cargo install --git https://github.com/LeonardoPizzoquero/keplaw`.

## Uso

```bash
keplaw tabela.csv --target forca --inputs massa,distancia --seconds 30
```

A tabela precisa de uma linha de cabeçalho. Pode ter vírgulas, tabulações ou ponto e vírgula (nesse caso, com vírgula
decimal). `--json` devolve JSON.

```python
import keplaw

found = keplaw.discover(X, y, seconds=30)  # NumPy, pandas, Polars, listas ou dicionário de colunas
found.best.text  # "9.8*massa/distancia**2"
found.is_exact  # vale em todas as linhas?
found.predict(X_new)
for formula in found.formulas:  # da mais curta à mais precisa
    print(formula.size, formula.error_on_new_rows, formula.text)
```

Em Rust: [`keplaw::discover`](src/lib.rs).

### Com agentes de IA

```bash
pip install "keplaw[mcp]"
claude mcp add keplaw -- keplaw mcp
```

As ferramentas `find_formula_in_file` e `find_formula` devolvem fórmulas com o erro delas em linhas novas. Há também um
[`llms.txt`](llms.txt) e uma [skill](skills/keplaw/SKILL.md).

## Como funciona

1. **Busca direta.** Uma biblioteca guarda milhares de expressões curtas das entradas: potências, diferenças, senos,
   exponenciais. Se `f` e `g` são duas delas, a álgebra linear dá os melhores `a`, `b` e `c` de `y = a + b·f + c·g` sem
   tentar valores, e poucos produtos de matrizes fazem isso para todos os pares de uma vez. Com logaritmos, o mesmo
   passo acha produtos como `y = a · x₁^p · x₂^q · f^r`. A busca roda de novo depois de desfazer uma raiz, um inverso ou
   um logaritmo em volta da fórmula.
2. **Crescimento guiado**, se nada serve exatamente. A derivada do resultado em relação a cada parte da fórmula mostra
   onde um termo novo explicaria mais do erro que sobra. As melhores mudanças ficam, e todos os números são ajustados
   de novo.
3. **Escolha.** Cada fórmula da lista precisa merecer o seu tamanho, em linhas que ficaram fora do próprio ajuste.
   Fórmulas que dariam saltos ou divisões por zero entre as linhas conhecidas são descartadas.

## Repetir as provas

```bash
python benchmarks/laws.py                    # e com --noise 0.01, --program pysr
python benchmarks/tables.py                  # depois --program pysr, depois --compare
```

Os scripts baixam as tabelas do [PMLB](https://github.com/EpistasisLab/pmlb) e do
[repositório da UCI](https://archive.ics.uci.edu). As equações vêm da base
[AI Feynman](https://arxiv.org/abs/1905.11481).

## Licença

[MIT](LICENSE)
