# -*- coding: utf-8 -*-
"""
Created on Tue Oct 22 16:27:34 2024

@author: Noel F.Bonet & Julia Rubio-Loscertales
"""
#Módulos importados para el programa
import h5py
import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit


#Función para separar todas las trayectorias del archivo leido
def Separar_Trayectorias(lengths, trajectories):
    X =[];Y=[];tiempo=[];
    contador = 0;
    for i in range(0,len(lengths[0])): #Hay tantas componentes en la lista lengths como trayectorias totales
        length=lengths[1][i];
        length=int(length)
        X_trajectory = [];Y_trajectory = []; time_trajectory = [];

        for j in range(0,length): #Volcar la trayectoria leida en el vector auxiliar correspondiente
            
            X_trajectory.append(trajectories[2][contador]);
            Y_trajectory.append(trajectories[3][contador]);
            time_trajectory.append(trajectories[1][contador])
            contador = contador + 1;
        #El vector auxiliar se vuelca en la variable de salida de la funcion
        X.append(X_trajectory);
        Y.append(Y_trajectory);
        tiempo.append(time_trajectory)
    return X,Y,tiempo
            
#Función para leer el archivo h5 de entrada en el código
def Leer_Archivo_h5(File):
    # Ruta al archivo .h5
    archivo_h5 = File

    # Leer las tablas dentro del archivo .h5
    with h5py.File(archivo_h5, 'r') as f:
        # Leer tabla1 y tabla2
        table_lengths = f['lengths'][:] #Volcar los datos en cada vector segun corresponda
        table_trajectories = f['trajectories'][:]

    # Convertir cada fila de la tabla1 a un vector de floats
    vectores_lengths = [fila.astype(float) for fila in table_lengths];

    # Convertir cada fila de la tabla2 a un vector de floats
    vectores_trajectories = [fila.astype(float) for fila in table_trajectories]
    
    return vectores_lengths, vectores_trajectories

#Función para obtener el vector dirección preferencial de cada trayectoria 'cruda'
def Obtener_Direcciones(x,y): #Función creada para devolver el vector dirección preferencial dado un movimiento bidimensional
    origen = [np.mean(x),np.mean(y)];
    dx = np.diff(x);
    dy = np.diff(y);
    
    for i in range(0,len(dx)): #Si el vector dirección está definido como negativo en el eje x se reescribe con su complementario
        if dx[i]<0:
            dx[i]=-1.0*dx[i];
            dy[i]=-1.0*dy[i];
    
    desplazamiento_medio_x = np.mean(dx);
    desplazamiento_medio_y = np.mean(dy);
    
    direccion_media = np.arctan2(desplazamiento_medio_y,desplazamiento_medio_x)
    
    return direccion_media, origen

#Función para relocalizar los puntos de cada trayectoria para que su dirección preferencial coincida con el eje x 
# y su centro de movimiento coincida con el origen de coordenadas
def rotar_puntos(x, y, A,oo,t):
    # Convertir el ángulo de grados a radianes
    theta = -1.0 * A;
    
    tx, ty = oo;
    
    #Se aplica una traslación de cada punto para centrarlo en el origen
    x_tras = np.array(x) - tx;
    y_tras = np.array(y) - ty;
    # Crear la matriz de rotación
    matriz_rotacion = np.array([[np.cos(theta), -np.sin(theta)],
                                [np.sin(theta),  np.cos(theta)]])

    # Aplicar la rotación a cada punto
    puntos_originales = np.vstack((x_tras, y_tras))  # Combinar x e y en una matriz 2xN
    puntos_rotados = matriz_rotacion @ puntos_originales  # Producto matricial
    

    # Separar los resultados en x' y y'
    x_rotado, y_rotado = puntos_rotados[0], puntos_rotados[1]; 
    #for i in range(0,len(x_rotado)):
    #    if y_rotado[i]>100.0:
    #        x_rotado=np.delete(x_rotado,i)
    #        y_rotado=np.delete(y_rotado,i)
    #        t = np.delete(t,i)
    return x_rotado, y_rotado,


#Funcion para calcular el desplazamiento cuadrático medio de todas las trayectorias en función del número de steps transcurridos
def calcular_MSD(trayectorias, tiempos):
 
    # Desempaquetamos las posiciones x e y
    posiciones_x, posiciones_y = trayectorias

    # Convertimos las listas de posiciones a arrays de numpy
    trayectorias_x = [np.array(trayectoria) for trayectoria in posiciones_x]
    trayectorias_y = [np.array(trayectoria) for trayectoria in posiciones_y]
    tiempos = [np.array(tiempo) for tiempo in tiempos]
    msd_dict = {};
    error_dict={};

    # Iteramos sobre cada trayectoria
    for i in range(len(tiempos)):
        N=len(tiempos[i]);
        tiempo = tiempos[i]
        trayectoria_x = trayectorias_x[i]
        trayectoria_y = trayectorias_y[i]
        
        # Aseguramos que la trayectoria actual tiene suficiente longitud
        max_lag = min(len(trayectoria_x), len(trayectoria_y)) - 1  # máximo lag posible para esta trayectoria

        # Iteramos sobre cada lag time (step temporal) hasta max_lag
        for lag in range(1, max_lag + 1):
            # Creamos la matriz de posiciones (x, y) para la trayectoria actual
            trayectoria_actual = np.column_stack((trayectoria_x, trayectoria_y))

            # Calculamos el desplazamiento cuadrado para cada lag en la trayectoria actual
            desplazamiento_cuadrado = np.sum((trayectoria_actual[lag:] - trayectoria_actual[:-lag])**2, axis=1)
            if lag ==4:
                dr2 = (trayectoria_actual[lag:]-trayectoria_actual[:-lag]);
                
                dx = [dr2[i][0] for i in range(0,len(dr2))];
                dy = [dr2[i][1] for i in range(0,len(dr2))];
                plt.hist(dr2,bins=50,density=True);
                sigmax= np.std(dx);
                sigmay=np.std(dy);
                #print(hist)
                #print(bins)
                sigma = np.std(dr2);
                print("Valores de Sigma en X e Y: \n")
                print(sigmax)
                print(sigmay)
                sigma = np.mean(sigma);

             
            
            # Calculamos la diferencia de tiempos para cada par de puntos separados por "lag"
            diferencia_tiempo = tiempo[lag:] - tiempo[:-lag]

            # Guardamos el resultado en el diccionario, utilizando el tiempo promedio como clave
            if len(diferencia_tiempo) > 0:  # Solo si hay diferencias de tiempo
                tiempo_promedio = np.round(np.mean(diferencia_tiempo), decimals=3)  # Redondeamos a 3 decimales
                msd_promedio = np.mean(desplazamiento_cuadrado)
                sigma_promedio = np.std(desplazamiento_cuadrado)
                # Si ya existe el tiempo promedio en el diccionario, promediamos los MSD
                if tiempo_promedio in msd_dict:
                    msd_dict[tiempo_promedio].append(msd_promedio)  # Agregamos a la lista
                    error_dict[tiempo_promedio].append(sigma_promedio)
                else:
                    msd_dict[tiempo_promedio] = [msd_promedio]  # Inicializamos la lista
                    error_dict[tiempo_promedio]=[sigma_promedio]
                    

    # Promediamos los MSD por cada tiempo promedio
    for tiempo in list(msd_dict.keys()):  # Usamos list() para evitar modificar el dict mientras iteramos
        msd_dict[tiempo] = np.mean(msd_dict[tiempo]);  # Promediamos los MSD para cada tiempo
        error_dict[tiempo]=np.mean(error_dict[tiempo])/np.sqrt(N);
    # Inspeccionar el contenido de msd_dict para entender la cantidad de entradas
    #print(f"Número de entradas en msd_dict: {len(msd_dict)}")
    #print("Ejemplos de tiempos y MSD promedios:")
    #for k, v in list(msd_dict.items())[:5]:  # Imprimir los primeros 5
    #    print(f"Tiempo: {k}, MSD promedio: {v}")

    return msd_dict, error_dict





def simulate_BD(D,dt,x0,y0,x_f,y_f,Nsteps,tu,kx=0.015,ky=0.015):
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
        
def DescomponerTN(x,y,polinomio):
    
    x = np.array(x,dtype=float)
    y = np.array(y,dtype=float)
    
    # Evaluamos la curva ajustada
    y_fit = np.polyval(polinomio, x)

    # Calculamos la derivada del polinomio
    derivada_polinomio = np.polyder(polinomio)
    f_prime = np.polyval(derivada_polinomio, x)

    # Base tangencial (sin normalizar)
    T_x = np.ones_like(x)
    T_y = f_prime

    # Normalización
    T_norm = np.sqrt(T_x**2 + T_y**2)
    T_x /= T_norm
    T_y /= T_norm

    # Base normal (perpendicular a T)
    N_x = -T_y
    N_y = T_x

    # Proyección en (T, N)
    dx = x;   # Desplazamiento respecto al primer punto
    dy = y - y_fit  # Diferencia con la curva ajustada

    s = dx * T_x + dy * T_y  # Posición tangencial 
    n = dx * N_x + dy * N_y  # Posición normal

    return s, n
            
def Separado_MSD(trayectoria,t):
    x,y = trayectoria;
    N = len(x)
    t = np.array(t)
    
    dt_v = np.zeros(N-1)
    msd_x = np.zeros(N-1)
    msd_y = np.zeros(N-1)
    
    for dt in range(1,N):
        dt_v[dt-1] = np.mean(t[dt:] - t[:-dt]);
        desp_x = x[dt:] - x[:-dt]
        desp_y = y[dt:] - y[:-dt]
        
        msd_x[dt-1] = np.mean(desp_x**2)
        msd_y[dt-1] = np.mean(desp_y**2)
    return msd_x, msd_y, dt_v
        
def EcuacionD_Exp(x,D):
    texp=20.0;
    tau=21.743;
    sigma=40.0;
    return 4.0*D*x-(4.0*D*texp/3.0)+4.0*sigma*sigma;
def EcuacionD_Comp(x,D):
    return 4.0*D*x;
def AjustarD_Experimental(X,Y,t,texp=20.0,tau=21.743,sigma=40.0):
    Trayectorias=X,Y;
    msd_dict,error=calcular_MSD(Trayectorias,t);
    #print(msd_dict)
    dt = list(msd_dict.keys());
    msd = list(msd_dict.values());
    errores = list(error.values());
    dtFit=[];msdFit=[];
    for i in range(0,2):
        dtFit.append(dt[i]);
        msdFit.append(msd[i]);
    popt, pcov = curve_fit(EcuacionD_Exp,dtFit,msdFit);
    print("D_Exp_Fit: \t")  
    print(popt[0])
    
    #plt.plot(dt,msd)
    #plt.errorbar(dt,msd,yerr=errores,fmt='o',markersize=0.7);
    #plt.xscale('log');
    #plt.yscale('log');
    plt.show()
    y=[4.0*popt[0]*i - (4.0*popt[0]*texp/3.0) + 4.0 * sigma*sigma for i in dtFit];
    plt.plot(dt,msd,color='blue',label='Experimental MSD: fit: D=%5.2f %popt[0]')
    plt.plot(dtFit,y,color='red',label='Fitted D')
    plt.legend()
    plt.grid()
    plt.xscale('log')
    plt.yscale('log')
    plt.title("Experimental Fit")
    plt.xlabel("dt (ms)")
    plt.ylabel("MSD (nm^2/ms)")
    plt.show()
def AjustarD_Computacional(X,Y,t):
    #Trayectorias=[];
    Trayectorias =X,Y;
    #Trayectorias.append(Trayectoria);
    msd_dict,error=calcular_MSD(Trayectorias,t);
    dt = list(msd_dict.keys());
    msd = list(msd_dict.values());
    dtFit=[];msdFit=[];
    for i in range(0,5):
        dtFit.append(dt[i]);
        msdFit.append(msd[i]);
    popt,pcov = curve_fit(EcuacionD_Comp,dtFit,msdFit);
    print("D_Comp_Fit:");
    print(popt[0]);
    y=[4.0*popt[0]*i for i in dtFit];
    plt.plot(dt,msd,color='blue',label='Computational MSD: fit')
    plt.plot(dtFit,y,color='red',label='Fitted D')
    plt.legend()
    plt.grid()
    plt.title("Computational Fit:")
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel("dt (ms)")
    plt.ylabel("MSD (nm^2/ms)")
    plt.show()
            
        
#Función Principal

#nanometros
lu=100.0;
#milisegundos
tu=5.0;

#Variables a iniciar
Sim_x=[];Sim_y=[];Sim_t=[]; T=[];

#Lectura del Archivo
Archivo = '73_01_1-1_trajectories.h5'; #Nombre del Archivo
vectores_lengths, vectores_trajectories = Leer_Archivo_h5(Archivo); #Leer el Archivo
TrayectoriasX,TrayectoriasY, tiempos = Separar_Trayectorias(vectores_lengths,vectores_trajectories); #Separar las Trayectorias Registradas


#Rotar los puntos según el sentido preferencial de movimiento y su centro de movimiento
Direcciones=[]; Origenes=[];XTratadas=[];YTratadas=[]; TTratadas=[];
for i in range(0,len(vectores_lengths[1])):
    X_traj= TrayectoriasX[i]; Y_traj=TrayectoriasY[i];
    Direc, OO = Obtener_Direcciones(X_traj, Y_traj); #Obtener el vector dirección preferencial del movimiento
    Direcciones.append(Direc);Origenes.append(OO);
    X,Y = rotar_puntos(X_traj, Y_traj, Direc, OO,tiempos[i])#Rotar los puntos para que la dirección preferencial coincida con el eje de abscisas

    plt.plot(X,Y, label = f"Trayectoria {i}");
    
    Aux_X=[]; Aux_Y=[]; Aux_T=[]
    for l in range(0,len(Y)):
         if Y[l] > -200.0 and Y[l] < 200.0:
             Aux_X.append(X[l])
             Aux_Y.append(Y[l])
             Aux_T.append(tiempos[i][l])
            
             #tiempos=np.delete(tiempos[i],l)
    
    XTratadas.append(Aux_X);YTratadas.append(Aux_Y); TTratadas.append(Aux_T)
    Direccion_Rotada, oo = Obtener_Direcciones(X, Y);  
plt.grid()
plt.xlabel("nm")
plt.ylabel("nm")
#plt.legend()
plt.show()

#Con los resultados Experimentales obtenemos el coeficiente de difusión experimental
AjustarD_Experimental(XTratadas, YTratadas, TTratadas);

XTodas=[]
YTodas=[]
TTodas=[]
for i in range(0,len(XTratadas)):
    for j in range(0,len(XTratadas[i])):
        XTodas.append(XTratadas[i][j])
        YTodas.append(YTratadas[i][j])
        TTodas.append(TTratadas[i][j])

x_fit=[];
y_fit=[];
tiempos = TTratadas;


#Realizar los histogramas de frecuencias teniendo los puntos relocalizados y obtener los parámetros de cada distribución de probabilidad
Histogramas_x=[];Histogramas_y=[];
#for i in range(0,len(XTratadas)):

#1-Obtener Gaussianas preferenciales y constreñidas. 
Hist_x, Hist_x_Pos = np.histogram(XTodas,70,density = True)
Hist_x_Pos = Hist_x_Pos[:-1]
Hist_y, Hist_y_Pos = np.histogram(YTodas[i],70, density = True)
Hist_y_Pos = Hist_y_Pos[:-1]
    
Aux=[];Aux.append(Hist_x);Aux.append(Hist_x_Pos)
Histogramas_x.append(Aux)
mu_x = np.mean(XTodas);sigma_x = np.std(XTodas)
Aux=[];Aux.append(Hist_y);Aux.append(Hist_y_Pos)
Histogramas_y.append(Aux)
mu_y = np.mean(YTodas);sigma_y = np.std(YTodas)
    
#2-Obtener Relacion x-y ajustada a polinomio de tercer grado

Coeficientes = np.polyfit(XTodas, YTodas,1)
print("Coeficientes")
print(Coeficientes)
Polinomio = np.poly1d(Coeficientes)
    
#3-Repartir 100 p a lo largo de y(x) en un rango de 2 sigmas a cada lado de la media
x_fit = np.linspace(np.mean(XTodas)-2.0*np.std(XTodas)*100.0/100.0,np.mean(XTodas)+2.0*np.std(XTodas)*100.0/100.0,100)
y_fit = Polinomio(x_fit)
    
plt.plot(XTodas,YTodas,'ok',label = "Datos Experimentales",markersize=4.0)
plt.plot(x_fit,y_fit, 'bs', label = 'Ajuste Polinómico', markersize =8.0)
plt.xlabel("nm")
plt.ylabel("nm")
plt.grid()
plt.legend()
plt.show()
    
#4-Simulación Dinamica
D=1.0; dt=0.01;
BD_x , BD_y, time_Sim = simulate_BD(D,dt,0.0,0.0,x_fit,y_fit,10000000,tu)
BD_x=[i*lu for i in BD_x]
BD_y=[i*lu for i in BD_y]
Delta_X=[np.sqrt((BD_x[l+1]-BD_x[l])**2) for l in range(0,len(BD_x)-1)];
Delta_Y=[np.sqrt((BD_y[l+1]-BD_y[l])**2) for l in range(0,len(BD_y)-1)];
Delta_R=[np.sqrt(Delta_X[m]**2+Delta_Y[m]**2)for m in range(0,len(Delta_X))];
Sim_x.append(BD_x)
Sim_y.append(BD_y)
Sim_t.append(time_Sim)
#AjustarD_Computacional(Sim_x,Sim_y,Sim_t);



plt.plot(BD_x,BD_y,'-',color='blue',label='Simulation',linewidth=2.0)
plt.plot(X,Y,'o',markersize=2.0,color='red',label='Data')
plt.legend()
plt.grid()
plt.show()

lastpos = BD_x.pop()
plt.plot(BD_x, Delta_X,'ok',markersize=2.0)
plt.grid()
plt.xlabel("BD_x (nm) SIMULATION")
plt.ylabel("$\Delta$x (nm)")
plt.show()


BD_x=np.array(BD_x)
Delta_X=np.array(Delta_X);
Delta_Y=np.array(Delta_Y);
Delta_R=np.array(Delta_R);

print("Delta X, Y, R")
print(np.mean(Delta_X));
print(np.mean(Delta_Y));
print(np.mean(Delta_R));
print("\n")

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

dr_mean=[dx_mean[i]+dy_mean[i] for i in range(0,len(dx_mean))];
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


import csv
with open("Pos_Despx_Despy_DespR_100M.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["X_Center", "dx", "dy", "dr"])   # Header
    for xi, yi, yii, ri in zip(x_centers, dx_mean, dy_mean, dr_mean):
        writer.writerow([xi, yi, yii, ri])
        
