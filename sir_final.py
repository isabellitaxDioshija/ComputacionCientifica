"""
Modelo SIR: propagación de epidemias y malware

Parte A. Adaptación del Programa 2.1 de Keeling & Rohani (2011) a Python 3, con Euler y RK4
         propios comparados contra una solución de referencia.
Parte B. Ajuste de beta y gamma por mínimos cuadrados con datos reales (gripe en un
         internado inglés, 1978) y efecto del método numérico sobre la estimación.

Uso:  python sir_final.py (imprime resultados y guarda las figuras en la carpeta figuras/)
Requiere: numpy, scipy, matplotlib.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, brentq

os.makedirs("figuras", exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                     "legend.fontsize": 11, "lines.linewidth": 2.4, "figure.dpi": 100})
C_S, C_I, C_R = "#1f77b4", "#d62728", "#444444"

# PARTE A. Programa 2.1 del libro: Euler vs RK4 (variables en proporciones, S+I+R = 1)
BETA, GAMMA = 1.4247, 0.14286      # por día (parámetros del libro)
S0, I0 = 1 - 1e-6, 1e-6
T = 70.0
Y0 = np.array([S0, I0, 0.0])

def sir(t, y, beta, gamma):
    S, I, R = y
    return np.array([-beta*S*I, beta*S*I - gamma*I, gamma*I])

def euler(f, y0, T, h, *args):
    n = int(round(T/h)); t = h*np.arange(n+1); y = np.zeros((n+1, len(y0))); y[0] = y0
    for i in range(n):
        y[i+1] = y[i] + h*f(t[i], y[i], *args)
    return t, y

def rk4(f, y0, T, h, *args):
    n = int(round(T/h)); t = h*np.arange(n+1); y = np.zeros((n+1, len(y0))); y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i], *args)
        k2 = f(t[i]+h/2, y[i]+h/2*k1, *args)
        k3 = f(t[i]+h/2, y[i]+h/2*k2, *args)
        k4 = f(t[i]+h,   y[i]+h*k3, *args)
        y[i+1] = y[i] + h/6*(k1 + 2*k2 + 2*k3 + k4)
    return t, y

def referencia(beta, gamma):
    return solve_ivp(sir, (0, T), Y0, args=(beta, gamma), method="DOP853",
                     rtol=1e-12, atol=1e-14, dense_output=True)

print("=" * 70, "\nPARTE A: escenario del libro\n" + "=" * 70)
ref = referencia(BETA, GAMMA)
tt = np.linspace(0, T, 70001); Ir = ref.sol(tt)[1]; k = Ir.argmax()
yT = ref.sol(T)
print(f"R0 = beta/gamma = {BETA/GAMMA:.2f}   (periodo infeccioso 1/gamma = {1/GAMMA:.1f} dias)")
print(f"Pico: I = {Ir[k]:.4f} en t = {tt[k]:.2f} dias; S en el pico = {ref.sol(tt[k])[0]:.4f} (gamma/beta = {GAMMA/BETA:.4f})")
print(f"Dia {T:.0f}: S = {yT[0]:.6f}  I = {yT[1]:.6f}  R = {yT[2]:.6f}")
Sinf = brentq(lambda s: np.log(s/S0) - (BETA/GAMMA)*(s - 1), 1e-12, 0.5)
print(f"Tamano final (relacion implicita ln(S_inf/S0) = R0 (S_inf - 1)): S_inf = {Sinf:.6f}")

print("\nmetodo    h      error_max   orden   desvio(S+I+R)   minimo")
hs = [1.0, 0.5, 0.25, 0.125]; errs = {"Euler": [], "RK4": []}
for nombre, met in (("Euler", euler), ("RK4", rk4)):
    prev = None
    for h in hs:
        t, y = met(sir, Y0, T, h, BETA, GAMMA)
        e = np.max(np.abs(y - ref.sol(t).T)); errs[nombre].append(e)
        o = np.log2(prev/e) if prev else float("nan"); prev = e
        print(f"{nombre:6s} {h:6.3f} {e:11.3e} {o:7.2f} {np.max(np.abs(y.sum(1)-1)):12.1e} {y.min():10.1e}")

print("\nEscenario                    R0     pico I    dia del pico   R(dia 70)")
esc = [("Base", BETA, GAMMA), ("beta a la mitad", BETA/2, GAMMA), ("gamma al doble", BETA, GAMMA*2)]
fig3, ax3 = plt.subplots(figsize=(6.4, 4.2))
cols = [C_I, "#ff7f0e", "#2ca02c"]
for (nombre, b, g), c in zip(esc, cols):
    r = referencia(b, g); Ii = r.sol(tt)[1]; j = Ii.argmax()
    print(f"{nombre:26s} {b/g:6.2f} {Ii[j]:9.4f} {tt[j]:12.1f} {r.sol(T)[2]:10.4f}")
    ax3.plot(tt, Ii, color=c, label=f"{nombre} (R0 = {b/g:.1f})")
ax3.set_xlabel("días"); ax3.set_ylabel("infectados (proporción)"); ax3.legend(frameon=False)
ax3.set_title("Efecto de la contención")
fig3.tight_layout(); fig3.savefig("figuras/fig3_contencion.png", dpi=300)

fig1, ax = plt.subplots(figsize=(6.4, 4.2))
t, y = rk4(sir, Y0, T, 0.25, BETA, GAMMA)
for j, (n, c) in enumerate((("Susceptibles", C_S), ("Infectados", C_I), ("Removidos", C_R))):
    ax.plot(t, y[:, j], color=c, label=n)
ax.set_xlabel("días"); ax.set_ylabel("proporción de la población"); ax.legend(frameon=False, loc="center right")
ax.set_title("SIR con parámetros del libro (RK4, h = 0.25)")
fig1.tight_layout(); fig1.savefig("figuras/fig1_curvas.png", dpi=300)

fig2, ax2 = plt.subplots(figsize=(6.4, 4.2))
for n, m, c in (("Euler", "o-", "#d95f02"), ("RK4", "s-", "#1b9e77")):
    ax2.loglog(hs, errs[n], m, color=c, label=n)
ax2.set_xlabel("paso h (días)"); ax2.set_ylabel("error máximo"); ax2.legend(frameon=False)
ax2.set_title("Error frente al tamaño del paso")
ax2.set_xticks(hs); ax2.set_xticklabels([str(h) for h in hs]); ax2.minorticks_off()
fig2.tight_layout(); fig2.savefig("figuras/fig2_error.png", dpi=300)

# PARTE B. Ajuste por mínimos cuadrados con datos reales
# Gripe A(H1N1) en un internado inglés, 1978: 763 estudiantes, 512 enfermos.
# Datos: número de estudiantes en cama cada día (Anonymous, 1978; valores del paquete 'outbreaks'
# de R / De Vries et al.; los valores exactos varían según la fuente porque se leyeron de una figura).

print("\n" + "=" * 70, "\nPARTE B: ajuste a datos reales (internado, 1978)\n" + "=" * 70)
N = 763
dias = np.arange(1, 15)
cama = np.array([3, 8, 28, 75, 221, 291, 255, 235, 190, 125, 70, 28, 12, 5], float)

def sir_n(t, y, b, g):                    # forma en número de personas: beta*S*I/N
    S, I, R = y
    return np.array([-b*S*I/N, b*S*I/N - g*I, g*I])

def grid(b, g, h, metodo, T=14.0):
    y0 = np.array([N - 1.0, 1.0, 0.0])    # un infectado al inicio (t = 0)
    if metodo == "ref":
        s = solve_ivp(sir_n, (0, T), y0, args=(b, g), method="DOP853", rtol=1e-10, atol=1e-10, dense_output=True)
        return s.sol(np.arange(0, T + 1e-9, 1.0)).T, 1.0
    f = euler if metodo == "euler" else rk4
    return f(sir_n, y0, T, h, b, g)[1], h

def ajustar(metodo, h=None):
    def res(p):
        y, hh = grid(p[0], p[1], h, metodo)
        return y[np.round(dias/hh).astype(int), 1] - cama
    r = least_squares(res, x0=[1.5, 0.5], bounds=([0.01, 0.01], [10, 10]))
    n, p = len(cama), 2
    sse = np.sum(r.fun**2); s2 = sse/(n - p)
    se = np.sqrt(np.diag(s2*np.linalg.inv(r.jac.T @ r.jac)))
    return r.x, se, np.sqrt(sse/n)

print("\nmétodo              beta (± error est.)   gamma (± error est.)    R0    1/gamma   RMSE (personas)")
resultados = {}
for nombre, met, h in [("Referencia DOP853", "ref", None), ("RK4  h = 0.1", "rk4", 0.1), ("RK4  h = 1", "rk4", 1.0),
                       ("Euler h = 0.1", "euler", 0.1), ("Euler h = 0.5", "euler", 0.5), ("Euler h = 1", "euler", 1.0)]:
    x, se, rmse = ajustar(met, h); resultados[nombre] = (x, se, rmse)
    print(f"{nombre:18s} {x[0]:.3f} ± {se[0]:.3f}       {x[1]:.3f} ± {se[1]:.3f}        {x[0]/x[1]:.2f}   {1/x[1]:.2f}     {rmse:.1f}")

xb, seb, rmseb = resultados["RK4  h = 0.1"]
yf, _ = grid(xb[0], xb[1], 0.1, "ref", T=60)
yg, _ = grid(xb[0], xb[1], 0.1, "ref", T=14)
print(f"\nAjuste elegido (RK4, h = 0.1): beta = {xb[0]:.3f}, gamma = {xb[1]:.3f}, R0 = {xb[0]/xb[1]:.2f}")
print(f"Pico del modelo: {yg[1:,1].max():.0f} estudiantes en el día {1 + yg[1:,1].argmax()} (datos: {cama.max():.0f} en el día {1 + cama.argmax()})")
print(f"Tasa de ataque final del modelo: {1 - yf[-1,0]/N:.1%}  |  observada: {512/N:.1%} (512 de {N})")

# Figura 4: datos y ajustes
fig4, ax4 = plt.subplots(figsize=(6.4, 4.2))
td = np.linspace(0, 14, 400)
sol = solve_ivp(sir_n, (0, 14), [N-1, 1, 0], args=tuple(xb), method="DOP853", rtol=1e-10, atol=1e-10, dense_output=True)
ax4.plot(dias, cama, "ko", ms=7, label="datos (estudiantes en cama)")
ax4.plot(td, sol.sol(td)[1], color=C_I, label=f"ajuste con RK4 (β = {xb[0]:.2f}, γ = {xb[1]:.2f})")
xe, _, rmse_e = resultados["Euler h = 1"]
ye, he = grid(xe[0], xe[1], 1.0, "euler")
ax4.plot(np.arange(0, 15), ye[:, 1], "--", color="#ff7f0e", label=f"ajuste con Euler h = 1 (β = {xe[0]:.2f}, γ = {xe[1]:.2f})")
ax4.set_xlabel("día del brote"); ax4.set_ylabel("estudiantes infectados (en cama)")
ax4.set_title("Ajuste del SIR a un brote real de gripe (1978)"); ax4.set_ylim(-10, 480); ax4.legend(frameon=False, fontsize=10, loc="upper right")
fig4.tight_layout(); fig4.savefig("figuras/fig4_ajuste.png", dpi=300)

# Figura 5: superficie del error (valle de mínimos cuadrados), RK4 vectorizado h = 0.1
bs = np.linspace(1.2, 2.4, 80); gs = np.linspace(0.25, 0.75, 80)
B, G = np.meshgrid(bs, gs)
h = 0.1; nsteps = int(round(14/h))
S_ = np.full_like(B, N - 1.0); I_ = np.ones_like(B); R_ = np.zeros_like(B)
def d(S, I, R): return -B*S*I/N, B*S*I/N - G*I, G*I
sse = np.zeros_like(B)
for i in range(nsteps):
    k1 = d(S_, I_, R_); k2 = d(S_+h/2*k1[0], I_+h/2*k1[1], R_+h/2*k1[2])
    k3 = d(S_+h/2*k2[0], I_+h/2*k2[1], R_+h/2*k2[2]); k4 = d(S_+h*k3[0], I_+h*k3[1], R_+h*k3[2])
    S_ += h/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); I_ += h/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1]); R_ += h/6*(k1[2]+2*k2[2]+2*k3[2]+k4[2])
    day = (i + 1)*h
    if abs(day - round(day)) < 1e-9 and 1 <= round(day) <= 14:
        sse += (I_ - cama[int(round(day)) - 1])**2
rmse_map = np.sqrt(sse/len(cama))
fig5, ax5 = plt.subplots(figsize=(6.4, 4.2))
cs = ax5.contourf(B, G, np.log10(rmse_map), levels=18, cmap="viridis_r")
cb = fig5.colorbar(cs, ax=ax5); cb.set_label("log₁₀(error RMSE)")
ax5.plot(xb[0], xb[1], "r*", ms=16, label="mínimo (ajuste)")
ax5.set_xlabel("β (por día)"); ax5.set_ylabel("γ (por día)"); ax5.set_title("Error del ajuste según β y γ")
ax5.legend(frameon=True, loc="upper left")
fig5.tight_layout(); fig5.savefig("figuras/fig5_superficie.png", dpi=300)

# Prueba adicional: ajuste con 3 parámetros (beta, gamma y población susceptible inicial S0)
def res3(p):
    b, g, s0 = p
    f = lambda t, y: [-b*y[0]*y[1]/N, b*y[0]*y[1]/N - g*y[1], g*y[1]]
    sol = solve_ivp(f, (0, 14), [s0, 1.0, 0.0], method="DOP853", rtol=1e-9, atol=1e-9, dense_output=True)
    return sol.sol(dias)[1] - cama
r3 = least_squares(res3, x0=[1.5, 0.5, 500.0], bounds=([0.01, 0.01, 100.0], [10, 10, float(N)]))
print(f"\nAjuste con 3 parametros: beta = {r3.x[0]:.3f}, gamma = {r3.x[1]:.3f}, S0 = {r3.x[2]:.0f} (limite superior = {N}), RMSE = {np.sqrt(np.mean(r3.fun**2)):.1f}")

print("\nFiguras guardadas en la carpeta figuras/")
