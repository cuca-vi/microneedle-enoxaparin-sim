import csv
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.widgets import Button, RadioButtons, Slider
import numpy as np

# =====================================================================
# 1. PARÂMETROS GEOMÉTRICOS DA MICROAGULHA E DO HIDROGEL (PVA/PEG + PCL)
# =====================================================================
H = 600e-4               # Altura da microagulha: 600 um -> cm
R_base = 160e-4          # Raio da base: 160 um -> cm
R_tip = 20e-4            # Raio da ponta: 20 um -> cm
densidade_agulhas = 100  # agulhas/cm²
H_res = 600e-4           # Espessura do reservatório PVA/PEG: 600 um -> cm

F_bio_patch = 0.90       # Biodisponibilidade dérmica média do patch (90%)
F_bio_sc = 0.95          # Biodisponibilidade da injeção subcutânea (95%)
ka_sc = 0.55 / 3600.0    # Constante de absorção SC (pico em ~3h)
UI_por_mg = 100.0        # 1 mg Enoxaparina ≈ 100 UI anti-Xa

N_PONTOS_24H = 720
T_FIXO_24H = np.linspace(0.0, 24.0, N_PONTOS_24H, endpoint=False)
DT_PK = 120.0            # Passo farmacocinético fixo: 120 s (2 min)

# =====================================================================
# 2. AMOSTRAGEM ESTOCÁSTICA DE MONTE CARLO (N = 250 PACIENTES VIRTUAIS)
# =====================================================================
N_MC = 250
rng = np.random.default_rng(42)

# Sorteio gaussiano truncado em +-20% (CV = 10%) para variabilidade interindividual
MC_PELE = np.clip(rng.normal(1.0, 0.10, N_MC), 0.80, 1.20)   # Espessura/resistência da pele
MC_VD = np.clip(rng.normal(1.0, 0.10, N_MC), 0.80, 1.20)     # Volume de distribuição (Vd)
MC_CL = np.clip(rng.normal(1.0, 0.10, N_MC), 0.80, 1.20)     # Clearance renal (k_el)
MC_BIO = np.clip(rng.normal(1.0, 0.08, N_MC), 0.82, 1.18)    # Permeabilidade dérmica

# =====================================================================
# 3. MALHA 2D CILÍNDRICA (r, z)
# =====================================================================
Nr, Nz = 10, 16
dr = R_base / (Nr - 1)
dz = H / (Nz - 1)

r_malha = np.linspace(0, R_base, Nr)
z_malha = np.linspace(0, H, Nz)
R_grid, Z_grid = np.meshgrid(r_malha, z_malha, indexing="ij")

R_cone_z = R_base - (R_base - R_tip) * (Z_grid / H)
mask_agulha = (R_grid <= R_cone_z) & (Z_grid < H)
mask_casca_peg = mask_agulha & (R_grid >= 0.72 * R_cone_z)

V_cell = np.zeros((Nr, Nz))
area_anel = np.zeros(Nr)
for i in range(Nr):
    r_in = 0.0 if i == 0 else r_malha[i] - 0.5 * dr
    r_out = r_malha[i] + 0.5 * dr
    area_anel[i] = np.pi * (r_out**2 - r_in**2)
    V_cell[i, :] = area_anel[i] * dz
V_cell[:, 0] *= 0.5

V_1_agulha = float(np.sum(V_cell[mask_agulha]))
V_casca_1_agulha = float(np.sum(V_cell[mask_casca_peg]))
V_nucleo_1_agulha = V_1_agulha - V_casca_1_agulha

r_plus = (r_malha[1:-1] + 0.5 * dr)[:, None]
r_minus = (r_malha[1:-1] - 0.5 * dr)[:, None]
r_center_dr2 = (r_malha[1:-1] * (dr**2))[:, None]
inv_dr2 = 1.0 / (dr**2)
inv_dz2 = 1.0 / (dz**2)


# =====================================================================
# 4. PRÉ-CÁLCULO 2D (PERCOLAÇÃO PCL/PEG) + KORSMEYER-PEPPAS
# =====================================================================
def ajustar_korsmeyer_peppas(tempo_h, lib_pct):
    frac = lib_pct / 100.0
    mask = (tempo_h >= 0.25) & (frac >= 0.03) & (frac <= 0.65)
    if np.sum(mask) < 5:
        mask = (tempo_h >= 0.25) & (frac > 0.005)
    log_t = np.log(tempo_h[mask])
    log_f = np.log(frac[mask])
    n_kp, log_k = np.polyfit(log_t, log_f, 1)
    k_kp = float(np.exp(log_k))
    pred = n_kp * log_t + log_k
    ss_res = float(np.sum((log_f - pred) ** 2))
    ss_tot = float(np.sum((log_f - np.mean(log_f)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.99

    if n_kp <= 0.45:
        mecanismo = "Fickiano (Matriz Densa)"
    elif n_kp < 0.89:
        mecanismo = "Anômalo (Difusão+Swelling)"
    else:
        mecanismo = "Caso II (Relaxação)"
    return float(n_kp), k_kp, r2, mecanismo


def precalcular_difusao_2d(pct_peg):
    phi = pct_peg / 100.0
    E_eff_MPa = 400.0 * ((1.0 - phi) ** 1.85)

    Rb_mm, Rt_mm, H_mm, K = R_base * 10.0, R_tip * 10.0, H * 10.0, 0.7
    F_buckling_N = (np.pi**3 * E_eff_MPa * (Rb_mm**2) * (Rt_mm**2)) / (4.0 * (K * H_mm) ** 2)

    if pct_peg == 0:
        D_agulha_0 = 6.0e-10
        D_agulha_max = 1.8e-9
        D_gel_0 = 8.0e-9
        D_gel_max = 2.2e-8
        k_swell = 6.0e-5
    else:
        f_perc = phi ** 1.25
        D_agulha_0 = 1.2e-8 + 2.5e-7 * f_perc
        D_agulha_max = 6.5e-8 + 1.2e-6 * f_perc
        D_gel_0 = 2.5e-8 + 3.5e-7 * f_perc
        D_gel_max = 1.1e-7 + 1.4e-6 * f_perc
        k_swell = 1.5e-4 + 1.8e-3 * f_perc

    frac_agulha, frac_res = 0.08, 0.92
    razao_casca = 1.0 + 4.5 * phi

    C_nucleo = frac_agulha / (densidade_agulhas * (V_nucleo_1_agulha + razao_casca * V_casca_1_agulha))
    C = np.zeros((Nr, Nz))
    C[mask_agulha] = C_nucleo
    C[mask_casca_peg] = C_nucleo * razao_casca

    massa_res = frac_res
    V_res_1cm2 = 1.0 * H_res

    D_max = max(D_agulha_max, D_gel_max)
    dt = min(15.0, 0.24 / (D_max * (inv_dr2 + inv_dz2)))
    Nt = int((24 * 3600) / dt)
    save_step = max(1, int(120.0 / dt))
    step_6h = int((6 * 3600) / dt)

    d2C_dz2 = np.zeros_like(C)
    d2C_dr2 = np.zeros_like(C)
    tempo_bruto, lib_bruta, taxa_bruta = [], [], []
    snap_6h = C.copy()
    massa_ant = float(np.sum(C * V_cell)) * densidade_agulhas + massa_res

    for step in range(Nt):
        t = step * dt
        swell = 1.0 - np.exp(-k_swell * t)
        D_gel = D_gel_0 + (D_gel_max - D_gel_0) * swell
        D_needle = D_agulha_0 + (D_agulha_max - D_agulha_0) * swell
        C_res = massa_res / V_res_1cm2

        d2C_dz2[:, 1:-1] = (C[:, 2:] - 2.0 * C[:, 1:-1] + C[:, :-2]) * inv_dz2
        if massa_res > 0.0:
            d2C_dz2[:, 0] = (2.0 * D_needle * (C[:, 1] - C[:, 0]) + 2.0 * D_gel * (C_res - C[:, 0])) / (D_needle * (dz**2))
            fluxo = densidade_agulhas * float(np.sum(area_anel * D_gel * (C_res - C[:, 0]) / dz))
            dm_res = min(massa_res, max(-frac_agulha, fluxo * dt))
            massa_res -= dm_res
        else:
            d2C_dz2[:, 0] = 2.0 * (C[:, 1] - C[:, 0]) * inv_dz2

        d2C_dr2[0, :] = 4.0 * (C[1, :] - C[0, :]) * inv_dr2
        d2C_dr2[1:-1, :] = (r_plus * (C[2:, :] - C[1:-1, :]) - r_minus * (C[1:-1, :] - C[:-2, :])) / r_center_dr2

        C += dt * D_needle * (d2C_dr2 + d2C_dz2)
        C[~mask_agulha] = 0.0
        C[C < 0.0] = 0.0

        massa_atual = float(np.sum(C * V_cell)) * densidade_agulhas + massa_res
        dm_derme = max(0.0, massa_ant - massa_atual)
        massa_ant = massa_atual

        if step == step_6h:
            snap_6h = C.copy()
        if step % save_step == 0:
            tempo_bruto.append(t / 3600.0)
            lib_bruta.append(1.0 - massa_atual)
            taxa_bruta.append(dm_derme / dt)

    lib_pct_24h = np.interp(T_FIXO_24H, tempo_bruto, lib_bruta) * 100.0
    taxa_lib_24h = np.interp(T_FIXO_24H, tempo_bruto, taxa_bruta)
    n_kp, k_kp, r2_kp, mec_kp = ajustar_korsmeyer_peppas(T_FIXO_24H, lib_pct_24h)

    return {
        "pct_peg": pct_peg,
        "E_eff": E_eff_MPa,
        "F_buck": F_buckling_N,
        "tempo_24h": T_FIXO_24H,
        "lib_pct_24h": lib_pct_24h,
        "taxa_lib_24h": taxa_lib_24h,
        "snap_6h_norm": snap_6h,
        "n_kp": n_kp,
        "k_kp": k_kp,
        "r2_kp": r2_kp,
        "mec_kp": mec_kp,
    }


lista_peg = [0, 10, 20, 30, 40]
base_2d = []
for idx, p in enumerate(lista_peg, 1):
    print(f"[{idx}/5] Calculando malha 2D e cinética de Peppas para {p}% PEG...")
    base_2d.append(precalcular_difusao_2d(p))


# =====================================================================
# 5. SOLVER CLÍNICO 72H + SIMULAÇÃO DE MONTE CARLO (IC 95%)
# =====================================================================
def avaliar_cenario_72h(idade, peso, renal_pct, dose_patch_mg, area_cm2, regime):
    fator_pele = np.clip(0.78 + 0.015 * idade, 0.78, 1.0)
    A_tip_mm2 = np.pi * ((R_tip * 10.0) ** 2)
    F_ins = (0.042 + 12.0 * A_tip_mm2) * fator_pele
    F_ins_mc_p975 = float(np.percentile(F_ins * MC_PELE, 97.5))

    Vd = (0.10 + 0.04 * np.exp(-idade / 5.0)) * peso * 1000.0
    fator_cl = 0.30 + 0.70 * (renal_pct / 100.0)
    k_el = np.log(2) / ((4.5 * 3600.0) / fator_cl)

    if regime == "Tratamento":
        j_min, j_max = 0.5, 1.0
        dose_sc_12h = 1.0 * peso
    else:
        j_min, j_max = 0.2, 0.4
        dose_sc_12h = 0.5 * peso

    N_agulhas = int(area_cm2 * densidade_agulhas)
    conc_hidrogel = (0.92 * dose_patch_mg) / (area_cm2 * H_res)
    conc_agulha = (0.08 * dose_patch_mg) / (V_1_agulha * N_agulhas)
    viavel = (conc_hidrogel <= 250.0) and (conc_agulha <= 250.0)

    tempo_72h = np.concatenate([T_FIXO_24H, T_FIXO_24H + 24.0, T_FIXO_24H + 48.0])
    n_72 = len(tempo_72h)
    decay_el = np.exp(-k_el * DT_PK)

    # Injeção Subcutânea Padrão (12/12h - 6 aplicações)
    Cp_sc = np.zeros(n_72)
    massa_depot_sc = 0.0
    indices_inj_sc = {int(round(h * 3600.0 / DT_PK)) for h in (0, 12, 24, 36, 48, 60)}
    decay_ka = np.exp(-ka_sc * DT_PK)

    for k in range(n_72):
        if k in indices_inj_sc:
            massa_depot_sc += dose_sc_12h * F_bio_sc
        if k > 0:
            absorvido_dt = massa_depot_sc * (1.0 - decay_ka)
            massa_depot_sc -= absorvido_dt
            taxa_in_sc = absorvido_dt / DT_PK
            Cp_sc[k] = Cp_sc[k - 1] * decay_el + (taxa_in_sc / (Vd * k_el)) * (1.0 - decay_el)

    anti_xa_sc = Cp_sc * UI_por_mg
    t_alvo_sc = float(np.sum((anti_xa_sc >= j_min) & (anti_xa_sc <= j_max))) * (DT_PK / 3600.0)
    pico_sc = float(np.max(anti_xa_sc))

    # Simulação determinística das 5 formulações de PEG
    resultados = []
    for item in base_2d:
        SF = item["F_buck"] / F_ins
        aprovado = SF >= 1.5
        eficiencia_24h = float(item["lib_pct_24h"][-1]) / 100.0

        taxa_72h_unit = np.tile(item["taxa_lib_24h"], 3) * F_bio_patch
        Cp_unit = np.zeros(n_72)
        for k in range(1, n_72):
            Cp_unit[k] = Cp_unit[k - 1] * decay_el + (taxa_72h_unit[k] / (Vd * k_el)) * (1.0 - decay_el)

        anti_xa_unit = Cp_unit * UI_por_mg
        anti_xa = anti_xa_unit * dose_patch_mg
        t_alvo = float(np.sum((anti_xa >= j_min) & (anti_xa <= j_max))) * (DT_PK / 3600.0)
        t_over = float(np.sum(anti_xa > j_max)) * (DT_PK / 3600.0)
        pico = float(np.max(anti_xa))

        score_clinico = (t_alvo * eficiencia_24h) - 2.5 * t_over - max(0.0, pico - j_max) * 80.0

        resultados.append({
            "pct_peg": item["pct_peg"],
            "E_eff": item["E_eff"],
            "F_buck": item["F_buck"],
            "SF": SF,
            "aprovado": aprovado,
            "eficiencia_24h": eficiencia_24h,
            "tempo_24h": item["tempo_24h"],
            "lib_pct_24h": item["lib_pct_24h"],
            "tempo_72h": tempo_72h,
            "taxa_72h_raw": np.tile(item["taxa_lib_24h"], 3),
            "anti_xa_unit": anti_xa_unit,
            "anti_xa_72h": anti_xa,
            "t_alvo_72h": t_alvo,
            "pico_72h": pico,
            "score_clinico": score_clinico,
            "snap_6h": item["snap_6h_norm"] * (dose_patch_mg / area_cm2),
            "n_kp": item["n_kp"],
            "k_kp": item["k_kp"],
            "r2_kp": item["r2_kp"],
            "mec_kp": item["mec_kp"],
        })

    candidatos_otimos = [res for res in resultados if res["aprovado"] and res["eficiencia_24h"] >= 0.40]
    if not candidatos_otimos:
        candidatos_otimos = [res for res in resultados if res["aprovado"]]
    otimo = max(candidatos_otimos, key=lambda x: x["score_clinico"]) if candidatos_otimos else resultados[0]

    # -----------------------------------------------------------------
    # SIMULAÇÃO DE MONTE CARLO VETORIZADA (N = 250 PACIENTES) NO ÓTIMO
    # -----------------------------------------------------------------
    Vd_mc = Vd * MC_VD
    k_el_mc = k_el * MC_CL
    F_bio_mc = np.clip(F_bio_patch * MC_BIO, 0.70, 0.99)

    decay_mc = np.exp(-k_el_mc * DT_PK)
    ganho_mc = (dose_patch_mg * F_bio_mc / (Vd_mc * k_el_mc)) * (1.0 - decay_mc) * UI_por_mg
    taxa_otima = otimo["taxa_72h_raw"]

    axa_mc = np.zeros((N_MC, n_72))
    for k in range(1, n_72):
        axa_mc[:, k] = axa_mc[:, k - 1] * decay_mc + ganho_mc * taxa_otima[k]

    mc_p2_5 = np.percentile(axa_mc, 2.5, axis=0)
    mc_p97_5 = np.percentile(axa_mc, 97.5, axis=0)

    tempos_alvo_mc = np.sum((axa_mc >= j_min) & (axa_mc <= j_max), axis=1) * (DT_PK / 3600.0)
    mc_t_alvo_p2_5 = float(np.percentile(tempos_alvo_mc, 2.5))
    mc_t_alvo_p97_5 = float(np.percentile(tempos_alvo_mc, 97.5))

    picos_mc = np.max(axa_mc, axis=1)
    # Sucesso mecânico (FS >= 1.25 contra pele variável) e segurança clínica (sem pico hemorrágico > 1.15*j_max)
    sucesso_mec_mc = float(np.mean(otimo["F_buck"] >= 1.25 * (F_ins * MC_PELE)) * 100.0)
    seguranca_pk_mc = float(np.mean((picos_mc <= 1.15 * j_max) & (tempos_alvo_mc >= 24.0)) * 100.0)

    return {
        "idade": idade,
        "peso": peso,
        "renal_pct": renal_pct,
        "dose_patch_mg": dose_patch_mg,
        "area_cm2": area_cm2,
        "regime": regime,
        "F_ins": F_ins,
        "F_ins_mc_p975": F_ins_mc_p975,
        "j_min": j_min,
        "j_max": j_max,
        "N_agulhas": N_agulhas,
        "conc_hidrogel": conc_hidrogel,
        "conc_agulha": conc_agulha,
        "viavel": viavel,
        "tempo_72h": tempo_72h,
        "anti_xa_sc": anti_xa_sc,
        "dose_sc_12h": dose_sc_12h,
        "t_alvo_sc": t_alvo_sc,
        "pico_sc": pico_sc,
        "resultados": resultados,
        "otimo": otimo,
        "mc_p2_5": mc_p2_5,
        "mc_p97_5": mc_p97_5,
        "mc_t_alvo_p2_5": mc_t_alvo_p2_5,
        "mc_t_alvo_p97_5": mc_t_alvo_p97_5,
        "sucesso_mec_mc": sucesso_mec_mc,
        "seguranca_pk_mc": seguranca_pk_mc,
    }


# =====================================================================
# 6. INTERFACE GRÁFICA COM MONTE CARLO (IC 95%) E CORES DO PEG
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.3))
plt.subplots_adjust(left=0.06, right=0.96, top=0.91, bottom=0.28, hspace=0.44, wspace=0.22)
ax1, ax2, ax3, ax4 = axes.flatten()
cores = ["#7F8C8D", "#2980B9", "#27AE60", "#E67E22", "#C0392B"]
mapa_cores_peg = {p: c for p, c in zip(lista_peg, cores)}

for ax in (ax1, ax2, ax3):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

ultimo_estado = avaliar_cenario_72h(6.0, 20.0, 100.0, 18.0, 6.0, "Profilaxia")

# --- Painel 1: Mecânica + Limite P97.5 Monte Carlo da Pele ---
pegs = [res["pct_peg"] for res in ultimo_estado["resultados"]]
f_bucks = [res["F_buck"] for res in ultimo_estado["resultados"]]
ax1.plot(pegs, f_bucks, "o-", color="#2C3E50", linewidth=2.4, label="Flambagem (PCL/PEG)")
linha_ins = ax1.axhline(ultimo_estado["F_ins"], color="#C0392B", linestyle="--", linewidth=1.8, label="Inserção Pele (Média)")
linha_seg = ax1.axhline(1.5 * ultimo_estado["F_ins_mc_p975"], color="#E67E22", linestyle=":", linewidth=1.7, label="Seguro P97.5 MC (1.5x)")
rect_flamb = Rectangle((0, 0), 40, 1.5 * ultimo_estado["F_ins_mc_p975"], color="#E74C3C", alpha=0.07)
ax1.add_patch(rect_flamb)
ax1.set_title("1. Resistência Mecânica vs. % de PEG (c/ Variação Pele ±20%)", fontweight="bold", fontsize=10.5, pad=8)
ax1.set_xlabel("Concentração de PEG (% m/m)", fontsize=9.5)
ax1.set_ylabel("Força por Agulha (N)", fontsize=9.5)
ax1.set_xlim(0, 40)
ax1.set_ylim(0, max(f_bucks) * 1.15)
ax1.grid(True, linestyle=":", alpha=0.45)
ax1.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.9)

# --- Painel 2: Liberação Cumulativa + Korsmeyer-Peppas ---
for res, cor in zip(ultimo_estado["resultados"], cores):
    lbl_kp = f"{res['pct_peg']}% PEG ({res['lib_pct_24h'][-1]:.0f}% | n={res['n_kp']:.2f}, R²={res['r2_kp']:.2f})"
    ax2.plot(res["tempo_24h"], res["lib_pct_24h"], color=cor, linewidth=2.1, label=lbl_kp)
ax2.set_title("2. Liberação Cumulativa 24h e Cinética de Korsmeyer-Peppas", fontweight="bold", fontsize=10.5, pad=8)
ax2.set_xlabel("Tempo após aplicação (horas)", fontsize=9.5)
ax2.set_ylabel("Fármaco Liberado (%)", fontsize=9.5)
ax2.set_xlim(0, 24)
ax2.set_ylim(0, 105)
ax2.grid(True, linestyle=":", alpha=0.45)
ax2.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.9)

# --- Painel 3: Todas as Cores do PEG + Banda IC 95% de Monte Carlo ---
rect_janela = Rectangle((0, ultimo_estado["j_min"]), 72, ultimo_estado["j_max"] - ultimo_estado["j_min"], color="#27AE60", alpha=0.13)
ax3.add_patch(rect_janela)

for h_troca in (24, 48):
    ax3.axvline(h_troca, color="#95A5A6", linestyle=":", alpha=0.7, linewidth=1.1)

# Polígono da Banda de Confiança de 95% (Monte Carlo N=250)
t72 = ultimo_estado["tempo_72h"]
verts_init = np.column_stack([
    np.concatenate([t72, t72[::-1]]),
    np.concatenate([ultimo_estado["mc_p2_5"], ultimo_estado["mc_p97_5"][::-1]]),
])
poly_mc = Polygon(
    verts_init,
    closed=True,
    facecolor=mapa_cores_peg[ultimo_estado["otimo"]["pct_peg"]],
    edgecolor="none",
    alpha=0.22,
    zorder=2,
    label="IC 95% MC (±20%)",
)
ax3.add_patch(poly_mc)

(linha_sc,) = ax3.plot(
    t72, ultimo_estado["anti_xa_sc"], color="#111111", linestyle="--", linewidth=1.9, alpha=0.88, zorder=3
)

linhas_axa = []
for res, cor in zip(ultimo_estado["resultados"], cores):
    (ln,) = ax3.plot(t72, res["anti_xa_72h"], color=cor, linewidth=1.8, zorder=4)
    linhas_axa.append(ln)

ax3.set_title("3. Farmacocinética 72h e Banda IC 95% de Monte Carlo (N = 250)", fontweight="bold", fontsize=10.5, pad=8)
ax3.set_xlabel("Tempo de Tratamento (horas) — Troca de Patch em 24h e 48h", fontsize=9.5)
ax3.set_ylabel("Atividade Anti-Xa (UI/mL)", fontsize=9.5)
ax3.set_xlim(0, 72)
ax3.set_xticks([0, 12, 24, 36, 48, 60, 72])
ax3.grid(True, linestyle=":", alpha=0.45)

# --- Painel 4: Perfil 2D em t = 6h ---
C_init = np.vstack((ultimo_estado["otimo"]["snap_6h"][::-1, :], ultimo_estado["otimo"]["snap_6h"])).T
im = ax4.imshow(
    C_init,
    extent=[-R_base * 1e4, R_base * 1e4, H * 1e4, 0],
    aspect="auto",
    cmap="viridis",
    origin="upper",
)
ax4.set_xlabel("Posição Radial r (μm)", fontsize=9.5)
ax4.set_ylabel("Profundidade z (μm)", fontsize=9.5)
cbar = plt.colorbar(im, ax=ax4)
cbar.set_label("Concentração (mg/cm³)", fontsize=9)

titulo_geral = fig.suptitle("", fontsize=11.5, fontweight="bold")

# Controles Interativos
cor_sl = "#D6EAF8"
s_idade = Slider(plt.axes([0.11, 0.17, 0.28, 0.022], facecolor=cor_sl), "Idade (anos)", 0.5, 18.0, valinit=6.0, valstep=0.5)
s_peso = Slider(plt.axes([0.11, 0.12, 0.28, 0.022], facecolor=cor_sl), "Peso (kg)", 5.0, 80.0, valinit=20.0, valstep=0.5)
s_renal = Slider(plt.axes([0.11, 0.07, 0.28, 0.022], facecolor=cor_sl), "Função Renal (%)", 10.0, 100.0, valinit=100.0, valstep=5.0)
s_dose = Slider(plt.axes([0.52, 0.17, 0.24, 0.022], facecolor=cor_sl), "Dose por Patch (mg)", 2.0, 100.0, valinit=18.0, valstep=1.0)
s_area = Slider(plt.axes([0.52, 0.12, 0.24, 0.022], facecolor=cor_sl), "Área Patch (cm²)", 1.0, 25.0, valinit=6.0, valstep=0.5)

radio_regime = RadioButtons(plt.axes([0.80, 0.11, 0.085, 0.09], facecolor="#F8F9F9"), ("Profilaxia", "Tratamento"), active=0)

btn_auto = Button(plt.axes([0.895, 0.155, 0.085, 0.042]), "Auto-Ajustar", color="#D4EFDF", hovercolor="#A9DFBF")
btn_export = Button(plt.axes([0.895, 0.105, 0.085, 0.042]), "Exportar CSV", color="#D6EAF8", hovercolor="#AED6F1")
btn_reset = Button(plt.axes([0.895, 0.055, 0.085, 0.042]), "Resetar", color="#EAECEE", hovercolor="#D5D8DC")

texto_status = fig.text(
    0.48, 0.022, "", ha="center", va="center", fontsize=8.4, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.38", facecolor="#EAFAF1", edgecolor="#27AE60", linewidth=1.4),
)


def atualizar(val=None):
    global ultimo_estado
    idade, peso, renal = s_idade.val, s_peso.val, s_renal.val
    dose, area, regime = s_dose.val, s_area.val, radio_regime.value_selected

    d = avaliar_cenario_72h(idade, peso, renal, dose, area, regime)
    ultimo_estado = d
    otimo = d["otimo"]

    # Painel 1
    linha_ins.set_ydata([d["F_ins"], d["F_ins"]])
    linha_seg.set_ydata([1.5 * d["F_ins_mc_p975"], 1.5 * d["F_ins_mc_p975"]])
    rect_flamb.set_height(1.5 * d["F_ins_mc_p975"])

    # Painel 3 + Banda de Confiança de 95% de Monte Carlo
    rect_janela.set_y(d["j_min"])
    rect_janela.set_height(d["j_max"] - d["j_min"])

    t_arr = d["tempo_72h"]
    verts = np.column_stack([
        np.concatenate([t_arr, t_arr[::-1]]),
        np.concatenate([d["mc_p2_5"], d["mc_p97_5"][::-1]]),
    ])
    poly_mc.set_xy(verts)
    poly_mc.set_facecolor(mapa_cores_peg[otimo["pct_peg"]])
    poly_mc.set_label(f"IC 95% MC ({otimo['pct_peg']}% PEG)")

    linha_sc.set_ydata(d["anti_xa_sc"])
    linha_sc.set_label(f"SC 12/12h ({d['dose_sc_12h']:.0f}mg | {d['t_alvo_sc']:.0f}h)")

    max_axa = max(d["pico_sc"], float(np.max(d["mc_p97_5"])))
    for ln, res in zip(linhas_axa, d["resultados"]):
        ln.set_ydata(res["anti_xa_72h"])
        eh_otimo = res["pct_peg"] == otimo["pct_peg"]
        ln.set_linestyle("-" if res["aprovado"] else ":")
        ln.set_linewidth(3.0 if eh_otimo else 1.6)
        ln.set_alpha(1.0 if eh_otimo else 0.78)
        ln.set_zorder(5 if eh_otimo else 4)

        if eh_otimo:
            tag = " [ÓTIMO]"
        elif not res["aprovado"]:
            tag = " [FLAMBA]"
        elif res["eficiencia_24h"] < 0.40:
            tag = " [RETIDO]"
        else:
            tag = ""

        ln.set_label(f"{res['pct_peg']}% PEG ({res['t_alvo_72h']:.0f}h){tag}")
        max_axa = max(max_axa, res["pico_72h"])

    ax3.set_ylim(0, max(d["j_max"] * 1.50, max_axa * 1.36))
    ax3.legend(
        loc="upper center",
        fontsize=7.1,
        ncol=4,
        frameon=True,
        framealpha=0.92,
        columnspacing=0.8,
        handlelength=1.6,
    )

    # Painel 4
    C_2d = np.vstack((otimo["snap_6h"][::-1, :], otimo["snap_6h"])).T
    im.set_data(C_2d)
    im.set_clim(vmin=0, vmax=max(1.0, float(np.max(C_2d))))
    ax4.set_title(
        f"4. Perfil 2D em t = 6h — Ótimo: {otimo['pct_peg']}% PEG (FS={otimo['SF']:.2f}x)",
        fontweight="bold", fontsize=10.5, pad=8,
    )

    titulo_geral.set_text(
        f"Simulador 72h GRAACC (Monte Carlo N={N_MC}) — {idade:.1f} anos, {peso:.1f} kg, Renal {renal:.0f}% | "
        f"Patch: {dose:.0f} mg ({area:.1f} cm²) vs. SC: {d['dose_sc_12h']:.1f} mg"
    )

    alerta_acumulo = otimo["pico_72h"] > d["j_max"]
    if not d["viavel"]:
        texto_status.set_text(
            f"ALERTA DE FABRICAÇÃO: Patch pequeno para {dose:.0f} mg!  |  "
            f"Hidrogel: {d['conc_hidrogel']:.0f} mg/mL | Agulha: {d['conc_agulha']:.0f} mg/cm³ (Limite: 250) -> Clique em 'Auto-Ajustar'"
        )
        texto_status.get_bbox_patch().set_facecolor("#FDEDEC")
        texto_status.get_bbox_patch().set_edgecolor("#C0392B")
    elif alerta_acumulo:
        texto_status.set_text(
            f"ALERTA CLÍNICO (ACÚMULO EM 72H): Pico ({otimo['pico_72h']:.2f} UI/mL) > {d['j_max']} UI/mL! "
            f"Segurança Populacional MC: {d['seguranca_pk_mc']:.0f}% -> Clique em 'Auto-Ajustar'"
        )
        texto_status.get_bbox_patch().set_facecolor("#FEF9E7")
        texto_status.get_bbox_patch().set_edgecolor("#F39C12")
    else:
        texto_status.set_text(
            f"ROBUSTEZ MONTE CARLO (N={N_MC}, ±20%): Sucesso Mecânico {d['sucesso_mec_mc']:.0f}% | Segurança Clínica {d['seguranca_pk_mc']:.0f}%  |  "
            f"IC 95% Alvo: [{d['mc_t_alvo_p2_5']:.0f}h – {d['mc_t_alvo_p97_5']:.0f}h]  |  Peppas: n={otimo['n_kp']:.2f}"
        )
        texto_status.get_bbox_patch().set_facecolor("#EAFAF1")
        texto_status.get_bbox_patch().set_edgecolor("#27AE60")

    fig.canvas.draw_idle()


def auto_ajustar(event):
    """Encontra a Dose (mg) e Área (cm²) ótimas maximizando a robustez de Monte Carlo."""
    d_atual = ultimo_estado
    candidatos = [res for res in d_atual["resultados"] if res["aprovado"] and res["eficiencia_24h"] >= 0.40]
    if not candidatos:
        candidatos = [res for res in d_atual["resultados"] if res["aprovado"]]

    j_min, j_max = d_atual["j_min"], d_atual["j_max"]
    melhor_score = -1e9
    melhor_dose = 18.0

    for dose_teste in np.arange(2.0, 101.0, 1.0):
        for res in candidatos:
            axa = res["anti_xa_unit"] * dose_teste
            t_in = float(np.sum((axa >= j_min) & (axa <= j_max))) * (DT_PK / 3600.0)
            # Margem extra de 12% no topo para que a banda P97.5 de Monte Carlo caiba dentro da janela
            t_over_mc = float(np.sum(axa * 1.12 > j_max)) * (DT_PK / 3600.0)
            pico_mc_est = float(np.max(axa)) * 1.15
            penalidade_pico = max(0.0, pico_mc_est - j_max) * 160.0
            penalidade_dose = 0.28 * dose_teste

            score = (t_in * res["eficiencia_24h"]) - 3.5 * t_over_mc - penalidade_pico - penalidade_dose
            if score > melhor_score:
                melhor_score = score
                melhor_dose = float(dose_teste)

    area_min_agulha = (0.08 * melhor_dose) / (190.0 * V_1_agulha * densidade_agulhas)
    area_min_gel = (0.92 * melhor_dose) / (190.0 * H_res)
    melhor_area = float(np.clip(np.ceil(max(area_min_agulha, area_min_gel, 2.0) * 2.0) / 2.0, 1.0, 25.0))

    s_dose.eventson = False
    s_area.eventson = False
    s_dose.set_val(melhor_dose)
    s_area.set_val(melhor_area)
    s_dose.eventson = True
    s_area.eventson = True
    atualizar()


def exportar_dados(event):
    """Exporta planilha CSV (incluindo bandas P2.5 e P97.5 de Monte Carlo) e laudo técnico em TXT."""
    d = ultimo_estado
    ot = d["otimo"]
    nome_csv = "dados_simulacao_72h_graacc.csv"
    nome_txt = "relatorio_prescricao_graacc.txt"

    with open(nome_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        cabecalho = (
            ["Tempo_h", "Injecao_SC_UI_mL"]
            + [f"Patch_{r['pct_peg']}pct_PEG_UI_mL" for r in d["resultados"]]
            + ["MonteCarlo_Otimo_P2.5_UI_mL", "MonteCarlo_Otimo_P97.5_UI_mL"]
        )
        writer.writerow(cabecalho)
        for i in range(len(d["tempo_72h"])):
            linha = (
                [f"{d['tempo_72h'][i]:.2f}", f"{d['anti_xa_sc'][i]:.4f}"]
                + [f"{r['anti_xa_72h'][i]:.4f}" for r in d["resultados"]]
                + [f"{d['mc_p2_5'][i]:.4f}", f"{d['mc_p97_5'][i]:.4f}"]
            )
            writer.writerow(linha)

    with open(nome_txt, mode="w", encoding="utf-8") as f:
        f.write("=====================================================================\n")
        f.write("LAUDO TÉCNICO DE SIMULAÇÃO — PATCH MICROAGULHAS PCL/PEG + PVA (GRAACC)\n")
        f.write("=====================================================================\n")
        f.write(f"Paciente: Idade {d['idade']:.1f} anos | Peso {d['peso']:.1f} kg | Função Renal {d['renal_pct']:.0f}%\n")
        f.write(f"Regime Clínico: {d['regime']} (Janela Alvo: {d['j_min']:.1f} a {d['j_max']:.1f} UI/mL)\n")
        f.write(f"Prescrição Patch (24/24h): {d['dose_patch_mg']:.0f} mg em {d['area_cm2']:.1f} cm² ({d['N_agulhas']} microagulhas)\n")
        f.write(f"Comparativo Injeção SC (12/12h): {d['dose_sc_12h']:.1f} mg por aplicação (6 picadas em 72h)\n\n")
        f.write("--- RESULTADO DA FORMULAÇÃO ÓTIMA SELECIONADA ---\n")
        f.write(f"Formulação Recomendada: {ot['pct_peg']}% PEG na matriz PCL + Hidrogel PVA/PEG\n")
        f.write(f"Eficiência de Liberação em 24h: {ot['lib_pct_24h'][-1]:.1f}%\n")
        f.write(f"Fator de Segurança Mecânico Médio: {ot['SF']:.2f}x (Força Crítica: {ot['F_buck']:.3f} N)\n")
        f.write(f"Tempo na Janela Terapêutica (72h): {ot['t_alvo_72h']:.1f} h (Patch) vs. {d['t_alvo_sc']:.1f} h (Injeção SC)\n")
        f.write(f"Cinética de Korsmeyer-Peppas: Expoente n = {ot['n_kp']:.3f} | K = {ot['k_kp']:.3f} h^-n | R² = {ot['r2_kp']:.4f} ({ot['mec_kp']})\n\n")
        f.write(f"--- ANÁLISE DE ROBUSTEZ ESTOCÁSTICA DE MONTE CARLO (N = {N_MC} PACIENTES VIRTUAIS, ±20%) ---\n")
        f.write(f"Probabilidade de Sucesso Mecânico na Inserção (sem flambagem): {d['sucesso_mec_mc']:.1f}%\n")
        f.write(f"Probabilidade de Segurança Farmacocinética Populacional: {d['seguranca_pk_mc']:.1f}%\n")
        f.write(f"Intervalo de Confiança de 95% (P2.5 - P97.5) de Tempo na Janela: [{d['mc_t_alvo_p2_5']:.1f} h a {d['mc_t_alvo_p97_5']:.1f} h]\n")
        f.write(f"Pico Plasmático P97.5 (Pior Caso de Acúmulo): {float(np.max(d['mc_p97_5'])):.3f} UI/mL\n")

    texto_status.set_text(f"EXPORTADO COM MONTE CARLO: '{nome_csv}' e '{nome_txt}' salvos na pasta do projeto!")
    texto_status.get_bbox_patch().set_facecolor("#EBF5FB")
    texto_status.get_bbox_patch().set_edgecolor("#2980B9")
    fig.canvas.draw_idle()


def resetar(event):
    for s in (s_idade, s_peso, s_renal, s_dose, s_area):
        s.reset()
    radio_regime.set_active(0)


for s in (s_idade, s_peso, s_renal, s_dose, s_area):
    s.on_changed(atualizar)
radio_regime.on_clicked(atualizar)
btn_auto.on_clicked(auto_ajustar)
btn_export.on_clicked(exportar_dados)
btn_reset.on_clicked(resetar)

atualizar()
plt.show()