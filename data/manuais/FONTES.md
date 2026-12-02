# Manuais usados nas respostas (RAG)

Os PDFs têm direitos de autor e **não vão para o Git** (`data/manuais/*.pdf` está no `.gitignore`).
Para reconstruir a base vectorial, descarrega cada PDF do link indicado, põe-no nesta pasta e corre
`python -m app.rag.ingest`.

A coluna **Título** é a que aparece nas respostas ao agricultor ("Fonte: <título>, página N").
O título e os autores foram tirados do próprio PDF; o que o PDF não indica está marcado "a confirmar".

| Ficheiro | Título | Autor / editor | Ano | Língua | Link |
|---|---|---|---|---|---|
| `2culturadotomate.pdf` | A cultura do tomate (Agrodok 17) | Shankara Naika, Joep van Lidt de Jeude, Marja de Goffau, Martin Hilmi, Barbara van Dam — Fundação Agromisa e CTA, Wageningen | 2006 | português | por indicar |
| `FCC-002-oidio-antracnose.pdf` | Saiba diferenciar os sintomas do oídio e da antracnose em cajueiro | Embrapa (autor a confirmar; fotos de Marlon Vagner Valentim Martins) | 2020 | português (Brasil) | por indicar |
| `Invasive-pests-and-CASI-1.pdf` | Invasive pests and CASI: a manual for extension | Carvalho Carlos Ecole (IIAM), Rafael Massinga (ISPM), António Chamuene (IIAM) | 2019 | inglês | por indicar |
| `Lagarta-do-funil.pdf` | Lagarta do funil do milho em África: guia para o manejo integrado de pragas | B.M. Prasanna, Joseph E. Huesing, Regina Eddy, Virginia M. Peschke (eds.) — CIMMYT, USAID; versão portuguesa de Ivan Cruz e Sidney Netto Parentoni | 2018 | português | por indicar |
| `MozaCaju_ManualdeCampo2016.pdf` | Manual de campo do caju (MozaCaju) | TechnoServe / programa MozaCaju (autor a confirmar) | 2016 | português | por indicar |
| `R7563RootsPort.pdf` | Doenças do vírus do mosaico e do vírus listrado castanho da mandioca em África | R.J. Hillocks e J.M. Thresh — Natural Resources Institute, University of Greenwich | 2006 | português | por indicar |

Notas:
- O manual `Invasive-pests-and-CASI-1.pdf` está em inglês: os seus excertos só são usados quando não há
  nenhum excerto em português acima do limite de semelhança.
- `MozaCaju_ManualdeCampo2016.pdf` tem 1 página sem texto (imagem), que não entra na pesquisa.
