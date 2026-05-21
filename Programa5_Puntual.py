# -*- coding: utf-8 -*-
"""
Created on Thu Oct  2 11:31:13 2025

@author: hp
"""

import h5py
import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit

def simulate_BD(D,dt,x0,y0,x_f,y_f,Nsteps,tu,kx=1.0,ky=1.0):
    lu=100.0; MS_Time=[]
    x_old = x0/lu; y_old = y0/lu; xpos =[];xpos.append(x_old); ypos=[];ypos.append(y_old); time =[]
    x_f =[i/lu for i in x_f]
    y_f =[i/lu for i in y_f]
    for i in range(0,Nsteps):
        disMin =200000
        for bead in range(0, len(x_f)):
            #if x_old > x_f[0] and x_old < x_f[-1]:
            dist = np.sqrt((x_old-(x_f[bead]))**2+(y_old-(y_f[bead]))**2)
            if dist < disMin:
                   disMin = dist
                   beadmin = bead
            #elif x_old < x_f[0]:
            #       fx = 1000
            #elif x_old > x_f[-1]:
            #        fx = -1000
        fx =   - (kx*(x_old - (x_f[beadmin])))*lu
        fy =   - (ky*(y_old - (y_f[beadmin])))*lu
        time.append(i * dt); 
        noise_x =np.random.normal(loc=0.0,scale=np.sqrt(2.0*D*dt),size=1);
        noise_y =np.random.normal(loc=0.0,scale=np.sqrt(2.0*D*dt),size=1);
        
        noise_x=float(noise_x[0]);
        noise_y=float(noise_y[0]);
        
        x_new = x_old + dt * fx + noise_x
        y_new = y_old + dt * fy + noise_y
        
        x_old = x_new;
        y_old = y_new;
        
        time_ms= dt*i*tu;
        if i % 400.0 == 0:
            xpos.append(x_new); ypos.append(y_new); MS_Time.append(time_ms)
    return xpos, ypos, MS_Time






#Función Principal

#nanometros
lu=100.0;
#milisegundos
tu=5.0;
L=100.0; Nx=1; Ny=1;
#Variables a iniciar
Sim_x=[];Sim_y=[];Sim_t=[]; T=[]; x_fit=[];y_fit=[];

#Adaptacion programa defecto cuadrado a un unico punto
for i in range(0,Nx):
    for j in range(0,Ny):
        x_fit.append(0.0)
        y_fit.append(0.0)
#Simulación Dinamica
D=1.0; dt=0.01;
BD_x , BD_y, time_Sim = simulate_BD(D,dt,0.0,0.0,x_fit,y_fit,100000,tu)
BD_x=[i*lu for i in BD_x]
BD_y=[i*lu for i in BD_y]
Delta_X=[np.sqrt((BD_x[l+1]-BD_x[l])**2) for l in range(0,len(BD_x)-1)];
Delta_Y=[np.sqrt((BD_y[l+1]-BD_y[l])**2) for l in range(0,len(BD_y)-1)];
Delta_R=[np.sqrt(Delta_X[m]**2+Delta_Y[m]**2)for m in range(0,len(Delta_X))];
Sim_x.append(BD_x)
Sim_y.append(BD_y)
Sim_t.append(time_Sim)



#Movimiento de la particula en el plano
plt.plot(BD_x,BD_y,'-',color='blue',label='Simulation',linewidth=2.0)
plt.plot(x_fit,y_fit,'o',markersize=2.0,color='red',label='Defect Points')
plt.legend()
plt.grid()
plt.show()

#Desplazamiento en x en funcion de la posicion inicial en la direccion x
lastpos = BD_x.pop()
plt.plot(BD_x, Delta_X,'ok',markersize=2.0)
plt.grid()
plt.xlabel("BD_x (nm) SIMULATION")
plt.ylabel("$\Delta$x (nm)")
plt.show()

#Calculo del desplazamiento medio e impresion por pantalla
BD_x=np.array(BD_x)
Delta_X=np.array(Delta_X);
Delta_Y=np.array(Delta_Y);
Delta_R=np.array(Delta_R);

print("Delta X, Y, R")
print(np.mean(Delta_X));
print(np.mean(Delta_Y));
print(np.mean(Delta_R));
print("\n")

#Formar la matriz

nbins=50;
x_edges=np.linspace(BD_x.min(),BD_x.max(),nbins+1);
ix = np.digitize(BD_x,x_edges)-1

# Arrays para acumular suma y cuenta
dx_sum = np.zeros(nbins)
dx_count = np.zeros(nbins)
dy_sum = np.zeros(nbins)
dy_count = np.zeros(nbins)


for i, d in zip(ix, Delta_X):
    if 0 <= i < nbins:
        dx_sum[i] += d
        dx_count[i] += 1
for j, dy in zip(ix,Delta_Y):
    if 0 <= j < nbins:
        dy_sum[j] += dy 
        dy_count[j] += 1
# Calcular desplazamiento medio en cada bin
with np.errstate(invalid='ignore'):
    dx_mean = np.where(dx_count > 0, dx_sum / dx_count, np.nan)
    dy_mean = np.where(dy_count > 0, dy_sum / dy_count, np.nan)

#Arreglada!
dr_mean=[np.sqrt(dx_mean[i]**2+dy_mean[i]**2) for i in range(0,len(dx_mean))];
# Para la gráfica, podemos usar los centros de cada bin
x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])

# Graficar
plt.figure(figsize=(6,4))
plt.plot(x_centers, dx_mean, marker='o')
plt.xlabel('Posición inicial')
plt.ylabel('Desplazamiento medio')
plt.title('Desplazamiento medio vs posición inicial')
plt.grid(True)
plt.show()


#Escribir archivo
import csv
with open("Pos_Despx_Despy_DespR_100M.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["X_Center", "dx", "dy", "dr"])   # Header
    for xi, yi, yii, ri in zip(x_centers, dx_mean, dy_mean, dr_mean):
        writer.writerow([xi, yi, yii, ri])
        
#Si quisieras escribir la posicion y el tiempo unicamente deberias cambiar
#las variables

#with open("ArchivoPos_t.csv", "w", newline="") as f:
#    writer = csv.writer(f)
#    writer.writerow(["X", "Y", "t"])   # Header
#    for xi, yi, ti in zip(BD_x, BD_y, time_Sim):
#        writer.writerow([xi, yi, ti])


        
