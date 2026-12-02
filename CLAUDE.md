# Machamba IA — Instruções para o Claude Code

## O que é este projecto
Assistente agrícola com IA para pequenos produtores de Moçambique, acessível por um bot de Telegram (WhatsApp numa fase futura).

**Problema:** os pequenos agricultores perdem colheitas porque não identificam pragas e doenças a tempo, há poucos técnicos agrícolas (extensionistas) para muitas famílias, e a informação meteorológica não lhes chega de forma simples.

**Solução:** o agricultor envia uma foto ou uma pergunta e recebe em segundos um diagnóstico e uma recomendação baseados em manuais técnicos. Os casos incertos vão para um técnico humano através de um painel web. O sistema envia também alertas meteorológicos diários.

**Objectivo:** construir um sistema útil de verdade para os agricultores. O autor quer perceber e dominar cada parte do sistema. **Por isso, explica sempre as decisões técnicas que tomares, em linguagem simples.**

## Funcionalidades do MVP (por esta ordem)
1. Diagnóstico por foto: classificador de imagens com nível de confiança
2. Perguntas e respostas com RAG sobre manuais da FAO e do IIAM, sempre com a fonte indicada
3. Encaminhamento dos casos incertos para um painel do técnico (human-in-the-loop)
4. Alertas meteorológicos diários por distrito

Fora do MVP (não implementar sem pedido): áudio/Whisper, mapa de pragas, WhatsApp, pagamentos M-Pesa.

## Stack
- Python 3.11+, FastAPI, Pydantic, Uvicorn
- Visão: PyTorch + timm (EfficientNet-B0), treinado no Google Colab
- LLM: API do Claude (SDK `anthropic`), atrás de uma interface para permitir trocar de fornecedor
- Embeddings: sentence-transformers `intfloat/multilingual-e5-small`
- Base vectorial: ChromaDB (persistente em disco)
- PDFs: pymupdf
- Base de dados: SQLite + SQLAlchemy
- Bot: python-telegram-bot
- Meteorologia: Open-Meteo (sem chave)
- Agendamento: APScheduler
- Painel: Streamlit
- Testes: pytest
- Deploy: Docker + docker-compose

## Estrutura de pastas
```
machamba-ia/
├── CLAUDE.md
├── README.md
├── .env.example
├── requirements.txt
├── docker-compose.yml
├── notebooks/        # treino do modelo (corre no Colab)
├── models/           # modelo treinado (.pt) — NÃO vai para o Git
├── data/
│   ├── manuais/      # PDFs para o RAG
│   └── chroma/       # base vectorial — NÃO vai para o Git
├── app/
│   ├── main.py       # app FastAPI
│   ├── config.py     # lê variáveis do .env
│   ├── api/          # endpoints
│   ├── vision/       # carregar modelo e prever
│   ├── rag/          # ingestão e pesquisa
│   ├── llm/          # cliente do LLM (interface + implementação Claude)
│   ├── bot/          # bot do Telegram
│   ├── alerts/       # meteorologia e agendamento
│   └── db/           # modelos e sessão SQLAlchemy
├── dashboard/        # painel Streamlit do técnico
└── tests/
```

## Regras de design importantes
- **Limites de confiança da visão:** ≥ 0.80 responde normalmente; 0.50–0.80 responde com cautela e pede outra foto; < 0.50 não diagnostica e encaminha para o técnico. Os valores ficam em `config.py`.
- **Filtro de entrada:** antes de classificar, verificar se a imagem é de uma das culturas suportadas (milho, mandioca, caju, tomate). Se não for, dizer que ainda não é suportada.
- **RAG sem alucinações:** o LLM só responde com base nos trechos encontrados. Se a semelhança máxima ficar abaixo do limite configurado, responder que não há informação confiável e encaminhar o caso. Indicar sempre o documento de origem.
- **Human-in-the-loop:** cada caso encaminhado fica na tabela `casos` com o estado `pendente`. A resposta do técnico é enviada ao agricultor, e a etiqueta corrigida fica guardada para voltar a treinar o modelo.
- **Separação de camadas:** a lógica (vision, rag, llm) não depende do Telegram. O bot só chama serviços, para que adicionar o WhatsApp seja apenas uma nova camada.
- **Linguagem para o agricultor:** português simples, frases curtas, sem jargão técnico.

## Regras de trabalho
1. **Antes de escrever código, apresenta um plano curto** e espera pela aprovação.
2. Trabalha **uma fase de cada vez** (ver PROMPTS.md). Não avances para a fase seguinte sem pedido.
3. Código com type hints e docstrings curtas. Nomes de variáveis e funções em inglês; comentários, mensagens ao utilizador e documentação em português.
4. Escreve testes pytest para cada endpoint e serviço. Corre os testes antes de dar a fase por concluída.
5. **Nunca coloques segredos no código.** Tudo vem do `.env`, e mantém o `.env.example` actualizado. Garante que `.env`, `models/`, `data/chroma/` e os datasets estão no `.gitignore`.
6. No fim de cada fase:
   - resume o que foi feito e porquê
   - explica os 2–3 conceitos mais importantes da fase
   - sugere uma mensagem de commit
7. Quando algo tiver de ser feito manualmente pelo autor (criar o bot no BotFather, correr o notebook no Colab, descarregar o dataset), diz exactamente o que fazer, passo a passo.
8. Prefere soluções simples e legíveis a soluções "espertas".

## Dataset
Crop Pest and Disease Detection (Gana): https://data.mendeley.com/datasets/bwh3zbpkpv
4 culturas (caju, mandioca, milho, tomate), 22 classes. O autor descarrega-o manualmente para o Google Drive e o treino é feito no Colab.

## Ideias para fases futuras
- **Fase 4:** o bot pergunta primeiro ao agricultor qual é a cultura; se o modelo discordar, o caso vai para o técnico.
- **Fase 4:** se o agricultor enviar uma segunda foto e o resultado voltar a ser `media`, encaminhar para o técnico (evitar o ciclo "envie outra foto").
- **Futuro:** classe "outra coisa" (filtro de entrada, opção C) treinada com as fotos que o técnico marcar como não suportadas. Basta uma nova implementação de `CropGate` em `app/vision/gate.py`.
- **Validação:** os nomes das doenças em português (`app/vision/messages.py`) têm de ser validados por um extensionista.

## Limitações conhecidas e lições
- **Filtro CLIP (prompts, `CLIP_MIN_SCORE=0.50`):** rejeita bem fotos que não são plantas (0/27), mas deixa passar ~30% de folhas de outras culturas (feijão, mangueira, batata-doce).
- **Linear probe testado e rejeitado:** no teste "deixar um dataset de fora" aceitou 100% da mangueira e do feijão nunca vistos. Aprendeu o estilo do dataset (fundo, câmara), não a espécie. Fica em `prompts`.
- **A opção C tem o mesmo risco.** Qualquer filtro novo tem de ser avaliado com datasets deixados de fora e com fotos externas (`python scripts/avaliar_filtro.py --modo comparar`).
- **Mitigação actual:** perguntar a cultura ao agricultor (Fase 4), técnico nos casos incertos, e usar as fotos corrigidas pelo técnico como futuro dataset moçambicano.
- **Licença:** a MangoLeafBD é CC BY-NC; os `.pt` treinados com ela (ex.: `models/clip_probe.pt`) não podem ter uso comercial.
- **RAG — semelhanças apertadas:** o `multilingual-e5-small` dá semelhanças entre ~0.79 e 0.92 a tudo (até "o meu filho tem febre" fica com 0.857). O limite sozinho não separa perguntas com e sem resposta, por isso usamos **limite (0.87) + regra das palavras importantes** (`app/rag/keywords.py`).
- **RAG — custo:** ~27% das perguntas com resposta vão para o técnico. Um reranker local fica para depois, só se o técnico ficar sobrecarregado (atenção à RAM na Fase 7).
- **RAG — critério de títulos:** pedaços com < 25 palavras e sem frase completa são descartados; isto também descarta 2 conselhos curtos do MozaCaju (p38 "Apanhar do chão e não colher da árvore", p41 armazenamento).

## Estado actual
(Actualiza esta secção no fim de cada fase.)
- [x] Fase 0 — Estrutura do projecto
- [x] Fase 1 — Notebook de treino do modelo
  - EfficientNet-B0, Raw Data CCMT: 25 126 imagens válidas (94 corrompidas excluídas), divisão 70/15/15, melhor época 9 de 13 (early stopping).
  - Teste: **accuracy 0.914**, **F1 macro 0.910**.
  - Accuracy por cultura: caju 0.975, mandioca 0.954, milho 0.871, tomate 0.832.
  - Confusões principais: Maize leaf blight ↔ leaf spot (68 no total, nos dois sentidos); doenças do tomate entre si (septoria leaf spot → leaf blight, leaf curl, verticillium wilt; leaf blight → verticillium wilt); Cassava bacterial blight → brown spot (21).
  - Ficheiros em `models/`: `machamba_efficientnet_b0.pt`, `labels.json`, `metrics.json`, `confusion_matrix.png`.
- [x] Fase 2 — Serviço de diagnóstico
  - `app/vision/` (labels, pré-processamento, modelo, filtro de entrada, decisão) e `POST /diagnose`; 34 testes a passar (2 com o modelo real).
  - Níveis: `alta`, `media`, `so_cultura`, `baixa`, `nao_suportado`; confiança da cultura = soma das probabilidades das suas classes.
  - PyTorch só-CPU (torch 2.15.0+cpu) a funcionar em Python 3.13 / Windows; ~1 s por foto em CPU.
  - O filtro A sozinho não rejeitava imagens que não são plantas (céu, papel, ruído → "milho — vírus do estriado", 0.89–0.95).
  - **Filtro de entrada B (CLIP)** adicionado: `ViT-B-32` / `datacomp_xl_s13b_b90k` (LAION, licença MIT), combinado com o filtro A. MobileCLIP excluído: licença Apple só para investigação.
    - Medido em CPU: ~105–145 ms por foto, ~880 MB de RAM no carregamento (~530 MB depois de libertar a parte de texto), 605 MB em disco (`models/clip/`).
    - Teste rápido: imagens sintéticas todas rejeitadas (pontuação ≤ 0.13); em 66 fotos reais do CCMT, 13 ficaram abaixo de 0.50, sobretudo confundidas com "folha de mangueira" e "folha de batata-doce".
    - Se o CLIP falhar ou estiver desligado → nível `nao_verificado` (tudo para o técnico); `/health` mostra `degradado`.
    - ⚠️ `CLIP_MIN_SCORE=0.50` é provisório: afinar com `scripts/avaliar_filtro.py` e fotos em `data/filtro/` (regra: falsos aceites ≤ 5%).
  - **Linear probe (experimental, NÃO activo):** `CLIP_FILTER_MODE=probe` usa `models/clip_probe.pt` (treinado com `scripts/treinar_probe.py`). Por omissão o modo é `prompts`.
    - ⚠️ **Licença:** `models/clip_probe.pt` foi treinado com fotos da MangoLeafBD (**CC BY-NC 3.0**) e herda a restrição **não comercial**. `models/clip_probe_sem_manga.pt` não usa essas fotos.
    - `data/filtro/` e `data/filtro_externo/` são só para avaliação; o treino usa `data/probe_treino/` (nunca as mesmas fotos).
- [x] Fase 3 — RAG (gratuito, sem LLM por omissão)
  - 6 manuais (`data/manuais/FONTES.md`; PDFs fora do Git) → 728 chunks em ChromaDB, embeddings `intfloat/multilingual-e5-small` locais; 15 pedaços só de título descartados.
  - `POST /ask`: modo extractivo por omissão (2–3 frases mais relevantes de cada excerto, com a fonte); `openai_compat` (Groq/OpenRouter) e `claude` opcionais, com o mesmo prompt anti-invenção, um só pedido e recurso ao extractivo em qualquer erro ou resposta sem citação.
  - Excertos em português primeiro (o manual CASI está em inglês); aviso de segurança quando a pergunta ou os excertos falam de pesticidas/doses.
  - `scripts/avaliar_rag.py` (26+26 perguntas): `RAG_MIN_SIMILARITY=0.87` + `RAG_REQUIRE_KEYWORD=true` → 0/26 perguntas sem resposta passam; 7/26 com resposta vão para o técnico; manual certo nos 3 primeiros em 25/26.
- [ ] Fase 4 — Bot do Telegram
- [ ] Fase 5 — Painel do técnico
- [ ] Fase 6 — Alertas meteorológicos
- [ ] Fase 7 — Docker, deploy e README
