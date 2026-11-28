"""
Case Indústria Minerva Foods: 7.200 cabeças/semana na escala 5x2.

Três blocos:
  1. Tabela de cenários: horas de linha necessárias por combinação de ritmo e OEE.
  2. Programação linear (SciPy, solver HiGHS): menor quantidade de horas de linha além dos dois
     turnos de 8h, sujeita a higienização, manutenção e câmara de resfriamento.
  3. Simulação hora a hora da câmara, para conferir a ocupação máxima.

Premissas (todas declaradas no artigo):
  - Produção = ritmo x horas de linha x OEE. Hoje: 75 cabeças por hora programada,
    16 h/dia, OEE 85%, 1.200 cabeças/dia.
  - Higienização: 4 h ininterruptas por dia de abate.
  - Manutenção: 24 h de acesso por semana (hoje 6 x 4 h), no mínimo 1 h por dia útil.
  - Câmara: 2.500 carcaças, permanência mínima de 24 h.
  - Dois turnos de 8 h cobrem 16 h de linha por dia sem hora extra.

Uso:  pip install numpy scipy  &&  python modelo_abate_5x2.py
"""
from collections import deque

import numpy as np
from scipy.optimize import linprog

META_SEMANAL = 7200
RITMO_BASE = 75.0        # cabeças por hora programada (1.200 / 16 h)
OEE_BASE = 0.85
HORAS_BASE = 16.0        # dois turnos de 8 h
HIGIENE = 4.0
MANUT_SEMANAL = 24.0     # igual ao acesso atual: 6 dias x 4 h
MANUT_MIN_DIA = 1.0
CAP_CAMARA = 2500
DIAS = ["seg", "ter", "qua", "qui", "sex"]


def ritmo_efetivo(delta_ritmo: float, oee: float) -> float:
    """Cabeças por hora programada após mudar ritmo nominal e OEE."""
    return RITMO_BASE * (1 + delta_ritmo) * (oee / OEE_BASE)


# ---------------------------------------------------------------- 1. cenários
def horas_necessarias(delta_ritmo: float, oee: float) -> float:
    return (META_SEMANAL / 5) / ritmo_efetivo(delta_ritmo, oee)


def tabela_cenarios():
    print("\n1. Horas de linha por dia para 1.440 cabeças")
    ritmos = [0.0, 0.025, 0.03, 0.05, 0.10, 0.20]
    oees = [0.85, 0.86, 0.87, 0.88, 0.89, 0.90]
    print("OEE   " + "".join(f"{'+' + format(r * 100, '.1f') + '%':>9}" for r in ritmos))
    for o in oees:
        print(f"{o:.0%}   " + "".join(f"{horas_necessarias(r, o):9.2f}" for r in ritmos))


# -------------------------------------------------------------- 2. otimização
def otimizar(delta_ritmo, oee, lam=0.0, desossa_sabado=True, max_extra=4.0,
             cap=CAP_CAMARA, higiene=HIGIENE):
    """
    Minimiza as horas de linha além de 16 h/dia (cada hora custa hora extra ou reforço).

    lam: fração do abate do dia anterior ainda na câmara no pico do dia.
         0 = desossa em FIFO sincronizada com o abate; 1 = lote liberado só no fim do dia.

    Variáveis (21): abate[5], horas[5], extra[5], manut[5], manut_sab.
    """
    e = ritmo_efetivo(delta_ritmo, oee)
    n = 5
    X, H, E, M, MS = 0, n, 2 * n, 3 * n, 4 * n
    nv = 4 * n + 1
    c = np.zeros(nv)
    c[E:E + n] = 1.0

    A, b, nomes = [], [], []

    def restr(coefs, rhs, nome):
        linha = np.zeros(nv)
        for idx, v in coefs.items():
            linha[idx] = v
        A.append(linha)
        b.append(rhs)
        nomes.append(nome)

    # manutenção semanal: -(soma manut + manut_sab) <= -24
    restr({**{M + i: -1 for i in range(n)}, MS: -1}, -MANUT_SEMANAL, "manut_semana")
    for i, d in enumerate(DIAS):
        restr({X + i: 1, H + i: -e}, 0, f"cap_linha_{d}")
        restr({H + i: 1, E + i: -1}, HORAS_BASE, f"turnos_{d}")
        restr({H + i: 1, M + i: 1}, 24 - higiene, f"relogio_{d}")
        coefs = {X + i: 1}
        if i > 0:
            coefs[X + i - 1] = lam
        elif not desossa_sabado:
            # segunda sem desossa no sábado: o abate de sexta ainda está na câmara
            coefs[X + n - 1] = lam
        restr(coefs, cap, f"camara_{d}")

    A_eq = np.zeros((1, nv))
    A_eq[0, X:X + n] = 1
    limites = ([(0, None)] * n + [(0, None)] * n + [(0, max_extra)] * n
               + [(MANUT_MIN_DIA, None)] * n + [(0, 16)])
    r = linprog(c, A_ub=np.array(A), b_ub=np.array(b), A_eq=A_eq, b_eq=[META_SEMANAL],
                bounds=limites, method="highs")
    res = {"status": "Optimal" if r.status == 0 else "Infeasible", "ritmo_efetivo": e}
    if r.status == 0:
        v = r.x
        res.update(
            extra_semana=float(v[E:E + n].sum()),
            abate={d: round(v[X + i]) for i, d in enumerate(DIAS)},
            horas={d: round(v[H + i], 2) for i, d in enumerate(DIAS)},
            manut={d: round(v[M + i], 2) for i, d in enumerate(DIAS)},
            manut_sab=round(v[MS], 2),
            duais={nm: round(float(mg), 4) for nm, mg in zip(nomes, r.ineqlin.marginals)
                   if abs(mg) > 1e-9},
            dual_meta=round(float(r.eqlin.marginals[0]), 5),
        )
    return res


def custo(extra_semana):
    """Custo adicional em % da folha da linha (base: 80 h de linha por semana)."""
    frac = extra_semana / 80.0
    return frac * 100, frac * 1.5 * 100   # reforço em hora normal, hora extra a +50%


def bloco_otimizacao():
    print("\n2. Otimização: horas de linha além de 80 h/semana")
    casos = [
        ("A. Só ritmo (+20%)", 0.20, 0.85),
        ("B. Só horas", 0.00, 0.85),
        ("C. Fase 1: OEE 86%", 0.00, 0.86),
        ("D. Proposta: +3% e OEE 88%", 0.03, 0.88),
        ("E. Evolução: +5% e OEE 90%", 0.05, 0.90),
    ]
    for nome, dr, oee in casos:
        r = otimizar(dr, oee)
        if r["status"] != "Optimal":
            print(f"{nome:32s} inviável")
            continue
        ref, he = custo(r["extra_semana"])
        hdia = 16 + r["extra_semana"] / 5
        print(f"{nome:32s} ritmo efetivo {r['ritmo_efetivo']:6.2f}/h  "
              f"horas/dia {hdia:5.2f}  extra/sem {r['extra_semana']:5.2f} h  "
              f"custo reforço +{ref:4.1f}%  hora extra +{he:4.1f}%")

    r = otimizar(0.03, 0.88)
    print("\nProposta: mínimo de", round(r["extra_semana"], 2), "h de linha além dos turnos por semana")
    print("  (qualquer distribuição do abate entre os dias com esse total é ótima;")
    print("   a proposta usa a nivelada: 1.440 por dia, 18 h de linha, 2 h de manutenção)")
    print("  Custo marginal de uma cabeça a mais na meta:", r["dual_meta"], "h de linha")
    print("  Preço-sombra de cada hora coberta pelos turnos regulares:",
          r["duais"].get("turnos_seg"), "h extra")

    print("\nSó ritmo (+20%, 16 h/dia): produção semanal se o OEE cair")
    for oee in [0.85, 0.84, 0.83, 0.82, 0.80]:
        sem = ritmo_efetivo(0.20, oee) * 16 * 5
        print(f"  OEE {oee:.0%}: {sem:7.0f} cabeças  (diferença {sem - META_SEMANAL:+.0f})")

    print("\nCusto das alternativas (% sobre a folha dos turnos de linha em 5x2):")
    print("  Manter 6 dias com equipes em rodízio: 96 h / 80 h - 1 = +20,0% de quadro")
    for nome, dr, oee in [("Proposta (+3%, OEE 88%)", .03, .88), ("Evolução (+5%, OEE 90%)", .05, .90)]:
        ex = otimizar(dr, oee)["extra_semana"]
        ref, he = custo(ex)
        print(f"  {nome}: reforço +{ref:.1f}%  ou hora extra +{he:.1f}%")
    print("  Ritmo para zerar o custo com OEE 90%: +",
          round((90 / (75 * 0.90 / 0.85) - 1) * 100, 1), "%")

    print("\nSensibilidade da proposta (+3%, OEE 88%):")
    base = otimizar(0.03, 0.88)["extra_semana"]
    for rot, kw in [("OEE 89% (+1 ponto)", dict(oee=0.89)),
                    ("OEE 87% (-1 ponto)", dict(oee=0.87)),
                    ("Ritmo +4% (+1 ponto)", dict(delta_ritmo=0.04)),
                    ("Ritmo +2% (-1 ponto)", dict(delta_ritmo=0.02))]:
        args = dict(delta_ritmo=0.03, oee=0.88)
        args.update(kw)
        v = otimizar(**args)["extra_semana"]
        print(f"  {rot:22s} extra/sem {v:5.2f} h  (variação {v - base:+.2f} h)")


# ---------------------------------------------------------------- 3. simulação
def simular_camara(ritmo, ini, fim, dias_abate, dias_desossa, atraso=0.0,
                   ritmo_desossa=None, fim_desossa=None, passo=0.25, semanas=4,
                   serie=False):
    """
    Simula a câmara em passos de 15 min. A carcaça entra no abate e só pode sair
    após 24 h, em FIFO. 'atraso' desloca o relógio da desossa em horas.
    Retorna o pico da última semana (e a série horária, se serie=True).
    Dia 0 = segunda-feira.
    """
    ritmo_desossa = ritmo_desossa or ritmo
    fim_desossa = fim_desossa or fim
    fila = deque()             # [hora de entrada, quantidade]
    ocup, pico = 0.0, 0.0
    pontos = []
    inicio_ultima = (semanas - 1) * 7 * 24
    for k in range(int(semanas * 7 * 24 / passo)):
        t = k * passo
        dia, hora = int(t // 24) % 7, t % 24
        if dia in dias_abate and ini <= hora < fim:
            q = ritmo * passo
            fila.append([t, q])
            ocup += q
        hd = t - atraso
        dia_d, hora_d = int(hd // 24) % 7, hd % 24
        if hd >= 0 and dia_d in dias_desossa and ini <= hora_d < fim_desossa:
            cap = ritmo_desossa * passo
            while cap > 1e-9 and fila and fila[0][0] <= t - 24:
                tirar = min(cap, fila[0][1])
                fila[0][1] -= tirar
                cap -= tirar
                ocup -= tirar
                if fila[0][1] <= 1e-9:
                    fila.popleft()
        if t >= inicio_ultima:
            pico = max(pico, ocup)
            if serie and abs(hora % 1) < 1e-9:
                pontos.append((round(t - inicio_ultima), round(ocup)))
    return (round(pico), pontos) if serie else round(pico)


SEG_SEX, SEG_SAB, TER_SAB = range(0, 5), range(0, 6), range(1, 6)


def bloco_simulacao():
    print("\n3. Simulação da câmara (pico de ocupação, capacidade 2.500)")
    print("  Hoje 6x1, 75/h, 05h-21h, desossa seg-sáb sincronizada:",
          simular_camara(75, 5, 21, SEG_SAB, SEG_SAB))
    print("  5x2, 80/h, 05h-23h, desossa seg-sex sincronizada:",
          simular_camara(80, 5, 23, SEG_SEX, SEG_SEX))
    print("  5x2, 80/h, 05h-23h, desossa ter-sáb sincronizada (proposta):",
          simular_camara(80, 5, 23, SEG_SEX, TER_SAB))
    print("  Proposta com a desossa deslocada em relação ao abate (h) -> pico:")
    for a in [0, 4, 8, 12, 13, 14, 16]:
        p = simular_camara(80, 5, 23, SEG_SEX, TER_SAB, atraso=a)
        print(f"    {a:2d} h: {p}  {'cabe' if p <= CAP_CAMARA else 'ESTOURA'}")
    print("  Hoje (6x1) com a desossa deslocada (h) -> pico:")
    for a in [0, 8, 12, 16]:
        p = simular_camara(75, 5, 21, SEG_SAB, SEG_SAB, atraso=a)
        print(f"    {a:2d} h: {p}  {'cabe' if p <= CAP_CAMARA else 'ESTOURA'}")
    print("  Pior caso (liberação em lote): hoje 1.200 + 1.200 =", 2400,
          "| 5x2: 1.440 + 1.440 =", 2880)
    print("  5x2 com desossa no ritmo de hoje (1.200/dia, 05h-21h):")
    print("    seg-sex (6.000/semana < 7.200): acumula, pico após 4 semanas =",
          simular_camara(80, 5, 23, SEG_SEX, SEG_SEX, ritmo_desossa=75, fim_desossa=21))
    print("    seg-sáb (7.200/semana): pico =",
          simular_camara(80, 5, 23, SEG_SEX, SEG_SAB, ritmo_desossa=75, fim_desossa=21))


def exportar_series(caminho="camara_series.csv"):
    """Série horária da câmara na semana, para o gráfico do artigo."""
    _, a = simular_camara(75, 5, 21, SEG_SAB, SEG_SAB, serie=True)
    _, b = simular_camara(80, 5, 23, SEG_SEX, TER_SAB, serie=True)
    _, c = simular_camara(80, 5, 23, SEG_SEX, TER_SAB, atraso=14, serie=True)
    with open(caminho, "w") as f:
        f.write("hora,hoje_6x1,proposta_sincronizada,proposta_desossa_14h_deslocada\n")
        for (t, va), (_, vb), (_, vc) in zip(a, b, c):
            f.write(f"{t},{va},{vb},{vc}\n")


if __name__ == "__main__":
    tabela_cenarios()
    bloco_otimizacao()
    bloco_simulacao()
    exportar_series()
