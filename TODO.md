# Astro-Exo — Scientific Stress-Testing & Resilience Roadmap (`TODO`)

Este documento consolida o backlog técnico-científico para blindar o pipeline **Astro-Exo** contra testes de estresse rigorosos e revisões por pares em periódicos Q1 (*AJ*, *ApJ*, *A&A*, *MNRAS*, *JOSS*).

---

## Prioridade 1 — Curto Prazo (Baixo Esforço / Alto Impacto Científico)

### 1. Supersampling Temporal de Cadência Finita (*Exposure-Time Smearing*)
- [ ] Implementar integração numérica sub-cadência (quadratura de Gauss-Legendre ou supersampling uniforme de 5–11 sub-pontos por cadência) nos modelos fotométricos (`emcee_sampler.py`, `jax_nuts.py`, `joint_rv.py`).
- [ ] Ativar supersampling automaticamente quando a cadência observacional exceder $\Delta t_{\text{cad}} > 120\,\text{s}$ (ex.: FFIs do TESS de 10 min e 30 min, ou Kepler Long Cadence), prevenindo distorções sistemáticas em $b$, $a/R_\star$ e $\rho_\star$ (efeito Kipping 2010).
- [ ] Adicionar teste unitário comparando curva instantânea vs. integrada em cadência de 30 min.

### 2. Novos Testes Automáticos de Falsos Positivos no Vetting
- [ ] **Teste Par/Ímpar (*Odd-Even Transit Depth Test*):** Ajustar profundidades independentes para trânsitos pares ($\delta_{\text{even}}$) e ímpares ($\delta_{\text{odd}}$) e rejeitar candidatos com discrepância estatística $\Delta \delta / \sigma > 3$ (binárias eclipsantes com $P_{\text{real}} = 2 P_{\text{obs}}$).
- [ ] **Varredura de Eclipse Secundário e Modulação Fora do Trânsito:** Testar ocultação secundária em $\phi \approx 0.5$ (e em fase geral para órbitas excêntricas) e verificar consistência física com o limite termodinâmico/albedo geométrico planetário ($A_g \le 1$), barrando binárias eclipsantes auto-luminosas.
- [ ] **Teste de Profundidade vs. Abertura (*Aperture-Size Depth Test*):** Medir $\delta(r_{\text{ap}})$ em aberturas concêntricas crescentes no TPF para detectar contaminantes vizinhos mesmo em regime de baixo SNR astrométrico.

### 3. Travas Estritas de Convergência Bayesiana
- [ ] Alterar o padrão de `JaxNutsTransitFitter.run_nuts` (`src/astro_exo/models/jax_nuts.py`) de `num_chains=1` para `num_chains=4` paralelas.
- [ ] Calcular e exigir automaticamente diagnósticos formais no schema de saída (`src/astro_exo/pipeline/schemas.py`):
  - Split Gelman-Rubin $\hat{R} < 1.01$
  - Tamanho Efetivo de Amostra $\text{ESS}_{\text{bulk}}, \text{ESS}_{\text{tail}} > 400$
  - Contagem zero de transições divergentes no integrador Leapfrog (NUTS)
  - Tempo integrado de autocorrelação $\tau_{\text{autocorr}} < N_{\text{steps}} / 50$ no `emcee`
- [ ] Emitir flag explícita `CONVERGENCE_WARNING` no catálogo caso qualquer limiar falhe.

---

## Prioridade 2 — Médio Prazo (Blindagem Física e Estatística Completa)

### 4. Modelo Analítico Exato Mandel & Agol no Backend JAX/NUTS
- [ ] Substituir a aproximação logística (`jax.nn.sigmoid`) de ingresso/egresso em `src/astro_exo/models/jax_nuts.py` por integrais elípticas exatas e diferenciáveis de ocultação quadrática (ex.: via `jaxoplanet` / Agol, Luger & Foreman-Mackey 2020).
- [ ] Expandir o prior de parâmetro de impacto de $b \in [0, 0.95]$ para $b \in [0, 1 + R_p/R_\star]$, permitindo modelagem física exata de trânsitos rasantes (*grazing transits*).
- [ ] Acoplar a parametrização excêntrica $(h, k) = (\sqrt{e}\cos\omega, \sqrt{e}\sin\omega)$ e o kernel de Processos Gaussianos (`celerite2` JAX backend) diretamente no grafo probabilístico do NumPyro, garantindo equivalência física 1:1 entre CPU (`emcee`) e GPU (`jax_nuts`).

### 5. PRF Tabulada Empírica Oficial do TESS (STScI)
- [ ] Implementar interpolação sub-pixel dos modelos empíricos oficiais **STScI TESS PRF** em `src/astro_exo/vetting/prf_fit.py` parametrizados por `(sector, camera, ccd, column, row)`.
- [ ] Mitigar *pixel-phase bias* e assimetrias comáticas nas bordas das câmeras do TESS ($21''/\text{px}$), mantendo o modelo analítico Gaussiano Elíptico 2D atual como *fallback* rápido/offline.

### 6. Modelagem de Atividade Estelar Correlacionada em Velocidade Radial (`joint_rv.py`)
- [ ] Adicionar suporte opcional a Processos Gaussianos (kernel Quasi-Periódico ou SHO acoplado ao período de rotação fotométrico $P_{\text{rot}}$ extraído da curva de luz do TESS) em `src/astro_exo/models/joint_rv.py`.
- [ ] Prevenir subestimação das incertezas na massa real ($M_p$) e excentricidades espúrias induzidas por manchas/faculae em estrelas magneticamente ativas.

---

## Prioridade 3 — Benchmarks de Validação Estatística e Controles Adversários

### 7. Calibração Baseada em Simulação (SBC) & Matriz de *Injection-Recovery*
- [ ] **Simulation-Based Calibration (Talts et al. 2018):** Criar script de benchmark sorteando parâmetros diretamente das priors $\theta_{\text{true}} \sim \pi(\theta)$, simulando curvas com ruído real do TESS e validando a uniformidade dos *ranks* posteriores via teste de Kolmogorov-Smirnov (comprovando ausência de viés nas barras de erro de $1\sigma$/$2\sigma$).
- [ ] **Injection-Recovery em TPFs Reais:** Injetar trânsitos sintéticos e binárias eclipsantes diluídas ($0.2\text{--}2.0\,\text{px}$ de separação) diretamente em cubos de pixels brutos do TESS para quantificar a completude de busca (TLS) e a curva ROC (`TPR` vs. `FPR`) do módulo de Vetting.

### 8. Suíte Expandida de Controles Negativos Reais (TFOP SG1)
- [ ] Expandir o conjunto de controles negativos reais além de `TOI-1009.01` em uma suíte `tests/test_adversarial_false_positives.py` contendo ~10 falsos positivos confirmados pelo TESS Follow-up Observing Program (TFOP):
  - Binárias eclipsantes no alvo com período dobrado (*EBx2P*)
  - Binárias eclipsantes hierárquicas triplas (*HEB*)
  - Binárias eclipsantes de fundo sub-pixel ($< 5''$, *close BEBs*)
  - Rotores rápidos jovens / variáveis estelares manchadas que mimetizam trânsitos rasos
  - Sistemas multi-planetários com fortes Variações de Tempo de Trânsito (*TTVs*), garantindo que o detrending (`wotan`) preserve os trânsitos.

---

## Otimização Opcional de Repositório
- [ ] Converter as figuras diagnósticas estáticas do portal web (`docs/assets/figures/*.png`, ~83 MB) para formato **WebP** lossless/high-quality para reduzir o peso do repositório Git e acelerar o carregamento do GitHub Pages.
