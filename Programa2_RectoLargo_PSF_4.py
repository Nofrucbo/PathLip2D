# -*- coding: utf-8 -*-
"""
PSF Simulation with Local Fine Grid + Global Coarse Grid
Based on original code by Noel F.Bonet & Julia Rubio-Loscertales

Modifications:
- Local fine grid: 40x40 px, 1 nm/px, centered on trajectory center
- Global coarse grid: 100 nm/px, 15 um total size
- PSF is placed at its real position in the global grid
"""

import h5py
import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
import os
import imageio.v2 as imageio
from scipy.special import jv
from scipy.ndimage import zoom
from PIL import Image


# ======================= FUNCIONES AUXILIARES =======================

def Separar_Trayectorias(lengths, trajectories):
    X = []; Y = []; tiempo = []
    contador = 0
    for i in range(0, len(lengths[0])):
        length = int(lengths[1][i])
        X_trajectory = []; Y_trajectory = []; time_trajectory = []
        for j in range(0, length):
            X_trajectory.append(trajectories[2][contador])
            Y_trajectory.append(trajectories[3][contador])
            time_trajectory.append(trajectories[1][contador])
            contador += 1
        X.append(X_trajectory)
        Y.append(Y_trajectory)
        tiempo.append(time_trajectory)
return X, Y, tiempo


def Leer_Archivo_h5(File):
    with h5py.File(File, 'r') as f:
        table_lengths = f['lengths'][:]
        table_trajectories = f['trajectories'][:]
        vectores_lengths = [fila.astype(float) for fila in table_lengths]
        vectores_trajectories = [fila.astype(float) for fila in table_trajectories]
return vectores_lengths, vectores_trajectories


def Obtener_Direcciones(x, y):
origen = [np.mean(x), np.mean(y)]
dx = np.diff(x)
dy = np.diff(y)
for i in range(len(dx)):
if dx[i] < 0:
dx[i] = -dx[i]
dy[i] = -dy[i]
desplazamiento_medio_x = np.mean(dx)
desplazamiento_medio_y = np.mean(dy)
direccion_media = np.arctan2(desplazamiento_medio_y, desplazamiento_medio_x)
return direccion_media, origen


def rotar_puntos(x, y, A, oo, t):
theta = -1.0 * A
tx, ty = oo
x_tras = np.array(x) - tx
y_tras = np.array(y) - ty
matriz_rotacion = np.array([[np.cos(theta), -np.sin(theta)],
[np.sin(theta),  np.cos(theta)]])
puntos_originales = np.vstack((x_tras, y_tras))
puntos_rotados = matriz_rotacion @ puntos_originales
x_rotado, y_rotado = puntos_rotados[0], puntos_rotados[1]
return x_rotado, y_rotado


def calcular_MSD(trayectorias, tiempos):
posiciones_x, posiciones_y = trayectorias
trayectorias_x = [np.array(trayectoria) for trayectoria in posiciones_x]
trayectorias_y = [np.array(trayectoria) for trayectoria in posiciones_y]
tiempos = [np.array(tiempo) for tiempo in tiempos]
msd_dict = {}
error_dict = {}

for i in range(len(tiempos)):
N = len(tiempos[i])
tiempo = tiempos[i]
trayectoria_x = trayectorias_x[i]
trayectoria_y = trayectorias_y[i]
max_lag = min(len(trayectoria_x), len(trayectoria_y)) - 1

for lag in range(1, max_lag + 1):
trayectoria_actual = np.column_stack((trayectoria_x, trayectoria_y))
desplazamiento_cuadrado = np.sum((trayectoria_actual[lag:] - trayectoria_actual[:-lag])**2, axis=1)
diferencia_tiempo = tiempo[lag:] - tiempo[:-lag]

if len(diferencia_tiempo) > 0:
tiempo_promedio = np.round(np.mean(diferencia_tiempo), decimals=3)
msd_promedio = np.mean(desplazamiento_cuadrado)
sigma_promedio = np.std(desplazamiento_cuadrado)
if tiempo_promedio in msd_dict:
msd_dict[tiempo_promedio].append(msd_promedio)
error_dict[tiempo_promedio].append(sigma_promedio)
else:
msd_dict[tiempo_promedio] = [msd_promedio]
error_dict[tiempo_promedio] = [sigma_promedio]

for tiempo in list(msd_dict.keys()):
msd_dict[tiempo] = np.mean(msd_dict[tiempo])
error_dict[tiempo] = np.mean(error_dict[tiempo]) / np.sqrt(N)

return msd_dict, error_dict


def simulate_BD(D, dt, x0, y0, x_f, y_f, Nsteps, tu, kx=0.10, ky=0.10):
lu = 100.0
MS_Time = []
x_old = x0 / lu
y_old = y0 / lu
xpos = [x_old]
ypos = [y_old]
time = []
x_f = [i / lu for i in x_f]
y_f = [i / lu for i in y_f]

for i in range(Nsteps):
disMin = 200000
for bead in range(len(x_f)):
dist = np.sqrt((x_old - x_f[bead])**2 + (y_old - y_f[bead])**2)
if dist < disMin:
disMin = dist
beadmin = bead

fx = -(kx * (x_old - x_f[beadmin])) * lu
fy = -(ky * (y_old - y_f[beadmin])) * lu
time.append(i * dt)
noise_x = float(np.random.normal(loc=0.0, scale=np.sqrt(2.0 * D * dt), size=1)[0])
noise_y = float(np.random.normal(loc=0.0, scale=np.sqrt(2.0 * D * dt), size=1)[0])

x_new = x_old + dt * fx + noise_x
y_new = y_old + dt * fy + noise_y
x_old = x_new
y_old = y_new

time_ms = dt * i * tu
xpos.append(x_new)
ypos.append(y_new)
MS_Time.append(time_ms)

return xpos, ypos, MS_Time


def EcuacionD_Exp(x, D):
texp = 20.0
sigma = 40.0
return 4.0 * D * x - (4.0 * D * texp / 3.0) + 4.0 * sigma * sigma


def EcuacionD_Comp(x, D):
return 4.0 * D * x


def AjustarD_Experimental(X, Y, t, texp=20.0, tau=21.743, sigma=40.0):
Trayectorias = X, Y
msd_dict, error = calcular_MSD(Trayectorias, t)
dt = list(msd_dict.keys())
msd = list(msd_dict.values())
dtFit = dt[:2]
msdFit = msd[:2]
popt, pcov = curve_fit(EcuacionD_Exp, dtFit, msdFit)
print(f"D_Exp_Fit: {popt[0]}")
return popt[0]


# ======================= FUNCION PSF LOCAL + GLOBAL =======================

def compute_psf_local_global(cMol_nm, local_size_px=40, local_res_nm=1.0,
global_res_nm=100.0, global_size_um=15.0):
"""
Genera PSF en mallado local fino y lo inserta en mallado global grueso.

Parametros:
-----------
cMol_nm : array (2, N)
Coordenadas de la molecula en nm
local_size_px : int
Tamano del mallado local en pixeles (40x40)
local_res_nm : float
Resolucion del mallado local en nm/pixel (1 nm)
global_res_nm : float
Resolucion del mallado global en nm/pixel (100 nm)
global_size_um : float
Tamano total del mallado global en um (15 um)

Returns:
--------
global_grid : array
Imagen del mallado global con PSF insertada
local_grid : array
Imagen del mallado local (40x40)
center_nm : tuple
Centro de la trayectoria en nm (x, y)
"""

# --- Parametros opticos ---
lambda_um = 0.5  # longitud de onda en um
NA = 1.47

# --- Calcular centro de la trayectoria del snapshot ---
center_x_nm = np.mean(cMol_nm[0, :])
center_y_nm = np.mean(cMol_nm[1, :])
center_nm = (center_x_nm, center_y_nm)

# --- MALLADO LOCAL FINO ---
local_size_nm = local_size_px * local_res_nm  # 40 nm total
local_cell_um = local_res_nm * 1e-3  # convertir nm a um

# Coordenadas del grid local (centrado en 0)
xc_local = (np.arange(local_size_px) - local_size_px // 2) * local_cell_um
yc_local = (np.arange(local_size_px) - local_size_px // 2) * local_cell_um
X_local, Y_local = np.meshgrid(xc_local, yc_local)
R_local = np.sqrt(X_local**2 + Y_local**2)

# PSF Bessel
k = 2 * np.pi / lambda_um
with np.errstate(divide='ignore', invalid='ignore'):
PSF_template = (2 * jv(1, k * NA * R_local) / (k * NA * R_local)) ** 2
PSF_template[np.isnan(PSF_template)] = 1.0
PSF_template /= np.max(PSF_template)

# Grid local para acumular PSFs
local_grid = np.zeros((local_size_px, local_size_px), dtype=np.float64)
local_center = local_size_px // 2

# Convertir coordenadas de molecula a pixeles locales (relativas al centro)
cMol_local_px = np.zeros_like(cMol_nm)
cMol_local_px[0, :] = (cMol_nm[0, :] - center_x_nm) / local_res_nm + local_center
cMol_local_px[1, :] = (cMol_nm[1, :] - center_y_nm) / local_res_nm + local_center

# Acumular PSF para cada posicion
half_psf = local_size_px // 2
for frame in range(cMol_nm.shape[1]):
x = int(np.round(cMol_local_px[0, frame]))
y = int(np.round(cMol_local_px[1, frame]))

# Limites en el grid local
x0 = max(x - half_psf, 0)
x1 = min(x + half_psf, local_size_px)
y0 = max(y - half_psf, 0)
y1 = min(y + half_psf, local_size_px)

# Limites en la PSF template
psf_x0 = half_psf - (x - x0)
psf_x1 = psf_x0 + (x1 - x0)
psf_y0 = half_psf - (y - y0)
psf_y1 = psf_y0 + (y1 - y0)

if x1 > x0 and y1 > y0 and psf_x1 > psf_x0 and psf_y1 > psf_y0:
local_grid[y0:y1, x0:x1] += PSF_template[psf_y0:psf_y1, psf_x0:psf_x1]

# Normalizar grid local
if np.max(local_grid) > 0:
local_grid /= np.max(local_grid)

# --- MALLADO GLOBAL GRUESO ---
global_size_nm = global_size_um * 1000  # convertir um a nm
global_size_px = int(global_size_nm / global_res_nm)

# Grid global
global_grid = np.zeros((global_size_px, global_size_px), dtype=np.float64)
global_center_nm = global_size_nm / 2  # centro del grid global en nm

# Calcular posicion del mallado local en el global
# El centro del mallado local (center_nm) debe ir en su posicion real
local_center_in_global_x = int((center_x_nm + global_center_nm) / global_res_nm)
local_center_in_global_y = int((center_y_nm + global_center_nm) / global_res_nm)

# Reescalar mallado local al tamano correcto en el global
# El mallado local tiene local_size_nm de lado, que en el global son:
local_size_in_global_px = max(1, int(local_size_nm / global_res_nm))

# Hacer zoom del mallado local para que quepa en el espacio del global
if local_size_in_global_px > 0:
# Escala para el zoom
scale = local_size_in_global_px / local_size_px
if scale < 1:
local_scaled = zoom(local_grid, scale, order=1)
else:
local_scaled = local_grid.copy()

scaled_h, scaled_w = local_scaled.shape

# Posicion de insercion
insert_x0 = local_center_in_global_x - scaled_w // 2
insert_y0 = local_center_in_global_y - scaled_h // 2
insert_x1 = insert_x0 + scaled_w
insert_y1 = insert_y0 + scaled_h

# Ajustar si se sale del grid
src_x0, src_y0 = 0, 0
src_x1, src_y1 = scaled_w, scaled_h

if insert_x0 < 0:
src_x0 = -insert_x0
insert_x0 = 0
if insert_y0 < 0:
src_y0 = -insert_y0
insert_y0 = 0
if insert_x1 > global_size_px:
src_x1 -= (insert_x1 - global_size_px)
insert_x1 = global_size_px
if insert_y1 > global_size_px:
src_y1 -= (insert_y1 - global_size_px)
insert_y1 = global_size_px

# Insertar
if insert_x1 > insert_x0 and insert_y1 > insert_y0:
global_grid[insert_y0:insert_y1, insert_x0:insert_x1] = \
local_scaled[src_y0:src_y1, src_x0:src_x1]

return global_grid, local_grid, center_nm


def plot_snapshot(global_grid, local_grid, center_nm, snapshot_num,
global_res_nm=100.0, global_size_um=15.0,
local_res_nm=1.0, local_size_px=40):
"""
Genera figura con mallado global y local side-by-side.
"""
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# --- MALLADO GLOBAL ---
ax1 = axes[0]
half_size = global_size_um / 2
extent_global = [-half_size, half_size, -half_size, half_size]

im1 = ax1.imshow(global_grid, extent=extent_global, origin='lower',
cmap='viridis', aspect='equal')

# Marcar posicion del centro de la trayectoria
center_um = (center_nm[0] / 1000, center_nm[1] / 1000)
ax1.scatter(center_um[0], center_um[1], c='red', marker='+', s=100,
linewidths=2, label=f'Centro: ({center_um[0]:.2f}, {center_um[1]:.2f}) um')

ax1.set_xlabel(r'x ($\mu$m)', fontsize=12)
ax1.set_ylabel(r'y ($\mu$m)', fontsize=12)
ax1.set_title(f'Mallado Global (100 nm/px)')

Snapshot ('{snapshot_num}', fontsize=12)
ax1.grid(True, linestyle='--', linewidth=0.5, alpha=0.6, color='white')
ax1.legend(loc='upper right', fontsize=9)

cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
cbar1.set_label('Intensidad (norm.)', fontsize=10)

# --- MALLADO LOCAL ---
ax2 = axes[1]
half_local = (local_size_px * local_res_nm) / 2  # en nm
extent_local = [-half_local, half_local, -half_local, half_local]

im2 = ax2.imshow(local_grid, extent=extent_local, origin='lower',
cmap='hot', aspect='equal')

ax2.set_xlabel('x (nm)', fontsize=12)
ax2.set_ylabel('y (nm)', fontsize=12)
ax2.set_title(f'Mallado Local (1 nm/px), (40x40) Centrado en trayectoria', fontsize=12)
ax2.grid(True, linestyle='--', linewidth=0.5, alpha=0.6, color='white')

cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
cbar2.set_label('Intensidad (norm.)', fontsize=10)

plt.tight_layout()
return fig


# ======================= PROGRAMA PRINCIPAL =======================

if __name__ == "__main__":

# Carpeta temporal para frames
tmp_folder = "tmp_frames"
os.makedirs(tmp_folder, exist_ok=True)
frame_files = []

# Unidades
lu = 100.0  # nm
tu = 5.0    # ms

# Variables
Sim_x = []; Sim_y = []; Sim_t = []

# Lectura del Archivo
Archivo = '73_01_1-1_trajectories.h5'

if os.path.exists(Archivo):
print(f"Leyendo archivo: {Archivo}")
vectores_lengths, vectores_trajectories = Leer_Archivo_h5(Archivo)
TrayectoriasX, TrayectoriasY, tiempos = Separar_Trayectorias(vectores_lengths, vectores_trajectories)

# Rotar puntos
XTratadas = []; YTratadas = []; TTratadas = []
for i in range(len(vectores_lengths[1])):
X_traj = TrayectoriasX[i]
Y_traj = TrayectoriasY[i]
Direc, OO = Obtener_Direcciones(X_traj, Y_traj)
X, Y = rotar_puntos(X_traj, Y_traj, Direc, OO, tiempos[i])

Aux_X = []; Aux_Y = []; Aux_T = []
for l in range(len(Y)):
if -200.0 < Y[l] < 200.0:
Aux_X.append(X[l])
Aux_Y.append(Y[l])
Aux_T.append(tiempos[i][l])

XTratadas.append(Aux_X)
YTratadas.append(Aux_Y)
TTratadas.append(Aux_T)

# Ajustar D
AjustarD_Experimental(XTratadas, YTratadas, TTratadas)

# Concatenar todas las trayectorias
XTodas = [x for traj in XTratadas for x in traj]
YTodas = [y for traj in YTratadas for y in traj]

# Ajuste polinomico
Coeficientes = np.polyfit(XTodas, YTodas, 1)
Polinomio = np.poly1d(Coeficientes)
x_fit = np.linspace(np.mean(XTodas) - 2.0 * np.std(XTodas),
np.mean(XTodas) + 2.0 * np.std(XTodas), 100)
y_fit = Polinomio(x_fit)
else:
print(f"Archivo {Archivo} no encontrado. Usando simulacion de prueba...")
# Simulacion de prueba sin archivo
x_fit = np.linspace(-500, 500, 100)
y_fit = 0.1 * x_fit + np.random.randn(100) * 10

# --- Simulacion Dinamica ---
D = 1.0
dt = 0.01
print("Realizando Simulacion Browniana...")
BD_x, BD_y, time_Sim = simulate_BD(D, dt, 0.0, 0.0, x_fit, y_fit, 40000, tu)
print("Simulacion Completada")

BD_x = [i * lu for i in BD_x]
BD_y = [i * lu for i in BD_y]

# --- Generacion de Snapshots ---
print("Generando snapshots con mallado local/global...")

s = 0
cmol = []
t = []
snapshot_count = 0

# Parametros de los grids
LOCAL_SIZE_PX = 40      # pixeles
LOCAL_RES_NM = 1.0      # nm/pixel
GLOBAL_RES_NM = 100.0   # nm/pixel
GLOBAL_SIZE_UM = 15.0   # um

for stepin range(len(time_Sim)):
aux = [BD_x[step], BD_y[step]]
cmol.append(aux)
t.append(time_Sim[step])
s += 1

if s % 400 == 0 or step == len(time_Sim) - 1:
cmol_array = np.array(cmol, dtype=float).T

# Calcular PSF local y global
global_grid, local_grid, center_nm = compute_psf_local_global(
cmol_array,
local_size_px=LOCAL_SIZE_PX,
local_res_nm=LOCAL_RES_NM,
global_res_nm=GLOBAL_RES_NM,
global_size_um=GLOBAL_SIZE_UM
)

snapshot_count += 1

# Crear figura
fig = plot_snapshot(
global_grid, local_grid, center_nm, snapshot_count,
global_res_nm=GLOBAL_RES_NM,
global_size_um=GLOBAL_SIZE_UM,
local_res_nm=LOCAL_RES_NM,
local_size_px=LOCAL_SIZE_PX
)

# Guardar frame
frame_path = os.path.join(tmp_folder, f"frame_{snapshot_count:04d}.png")
fig.savefig(frame_path, dpi=120, bbox_inches='tight',
facecolor='white', edgecolor='none')
plt.close(fig)

frame_files.append(frame_path)
print(f"  Snapshot {snapshot_count} completada - Centro: ({center_nm[0]:.1f}, {center_nm[1]:.1f}) nm")

# Reset
cmol = []
t = []
s = 0

# --- Generar GIF ---
print(f"Generando GIF con {len(frame_files)} frames...")

# Cargar imagenes y asegurar mismo tamano
images = []
target_size = None
for f in frame_files:
img = Image.open(f)
if target_size is None:
target_size = img.size
else:
img = img.resize(target_size, Image.Resampling.LANCZOS)
images.append(np.array(img))

gif_path = "animation_local_global.gif"
imageio.mimsave(gif_path, images, duration=0.3, loop=0)
print(f"GIF generado: {gif_path}")

# Guardar ultimo frame como preview
print("Guardando ultimo frame como preview...")
if frame_files:
last_img = imageio.imread(frame_files[-1])
plt.figure(figsize=(14, 6))
plt.imshow(last_img)
plt.axis('off')
plt.title('Preview: Ultimo frame del GIF')
plt.tight_layout()
plt.savefig("preview_last_frame.png", dpi=100, bbox_inches='tight')
plt.close()

print("=== Proceso completado ===")
print(f"Frames guardados en: {tmp_folder}/")
print(f"GIF final: {gif_path}")
print(f"Preview: preview_last_frame.png")