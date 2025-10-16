#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aplicación de escritorio (Tkinter) en **español**, usando **POO**, que incluye:
  1) Generación de variables aleatorias con generador propio (GLC) y 6 distribuciones.
  2) Pruebas de ajuste (bondad) para datos ingresados/cargados: KS (continuas) y Chi² (discretas),
     con tabla de resultados y gráficos comparativos.
  3) Módulo **Método de Monte Carlo** con simulación de una cola **M/M/1** (práctico):
     - Parámetros de llegada (λ) y servicio (μ) exponenciales.
     - Simulación por **N clientes** (eventos), mostrando métricas, IC del 95%,
       gráfico del promedio acumulado de espera y **histograma** de tiempos.
     - Exportación de resultados y de la muestra (opcional, hasta 10k filas por seguridad).

Características:
- Sin usar `random` del lenguaje: se implementa **GLC: Generador Lineal Congruente** con autosemilla.
- Modos de semilla: manual o automática.
- Distribuciones: Bernoulli, Binomial, Poisson, Uniforme, Exponencial, Normal.
- Exportación a .txt de los datos generados y de resultados Monte Carlo.
- GUI con pestañas: "1) Generación", "2) Prueba de ajuste" y "3) Monte Carlo (M/M/1)".

Autor: (Tu nombre)
"""
from __future__ import annotations
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import math
import time
import os
from typing import List, Tuple, Optional, Dict

# ---- Matplotlib para gráficos en Tk ----
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

# =============================
# Núcleo: Generador LCG propio
# =============================
class GeneradorLinealCongruente:
    """Generador Lineal Congruente (GLC) clásico.

    X_{n+1} = (a * X_n + c) mod m

    Parámetros elegidos (32-bit):
    - m = 2**32
    - a = 1664525
    - c = 1013904223

    Fuente: parámetros comunes (Numerical Recipes).
    """

    def __init__(self, semilla: int):
        self.modulo = 2 ** 32
        self.multiplicador = 1664525
        self.incremento = 1013904223
        self.estado = semilla % self.modulo

    @staticmethod
    def semilla_automatica() -> int:
        """Genera una semilla pseudoaleatoria **sin** usar `random` del lenguaje.
        Mezcla timestamp, PID y una permutación xorshift sencilla.
        """
        t = time.time_ns()
        pid = os.getpid()
        x = t ^ (pid << 32)
        x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 7)
        x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
        x ^= id(object())
        return abs(x) & 0xFFFFFFFF

    def siguiente_uint32(self) -> int:
        self.estado = (self.multiplicador * self.estado + self.incremento) % self.modulo
        return self.estado

    def aleatorio(self) -> float:
        """Uniforme en [0,1)."""
        return self.siguiente_uint32() / float(self.modulo)

# ====================================
# Capa de distribuciones sobre el GLC
# ====================================
class Distribuciones:
    def __init__(self, glc: GeneradorLinealCongruente):
        self.glc = glc

    # ------ Continuas ------
    def uniforme(self, a: float = 0.0, b: float = 1.0) -> float:
        u = self.glc.aleatorio()
        return a + (b - a) * u

    def exponencial(self, lam: float = 1.0) -> float:
        u = self.glc.aleatorio()
        while u <= 0.0:
            u = self.glc.aleatorio()
        return -math.log(u) / lam

    def normal(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        u1 = self.glc.aleatorio()
        u2 = self.glc.aleatorio()
        while u1 <= 1e-12:
            u1 = self.glc.aleatorio()
        z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mu + sigma * z0

    # ------ Discretas ------
    def bernoulli(self, p: float = 0.5) -> int:
        return 1 if self.glc.aleatorio() < p else 0

    def binomial(self, n: int = 10, p: float = 0.5) -> int:
        x = 0
        for _ in range(n):
            if self.glc.aleatorio() < p:
                x += 1
        return x

    def poisson(self, lam: float = 5.0) -> int:
        L = math.exp(-lam)
        k = 0
        prod = 1.0
        while True:
            k += 1
            prod *= self.glc.aleatorio()
            if prod <= L:
                return k - 1

# ==============================================
# Pruebas de bondad de ajuste y utilidades
# ==============================================
class PruebasAjuste:
    """Estimación de parámetros y pruebas de ajuste.

    - KS (continuas): ECDF vs CDF teórica (parámetros estimados).
    - Chi-cuadrado (discretas): frecuencias observadas vs esperadas, con
      agrupación automática si E<5 cuando sea posible.
    """

    @staticmethod
    def parsear_serie(texto: str) -> List[float]:
        """Acepta números separados por espacios, comas o saltos de línea."""
        for sep in [',', '\n', '\t']:
            texto = texto.replace(sep, ' ')
        tokens = [v for v in texto.strip().split(' ') if v.strip() != '']
        datos: List[float] = []
        for v in tokens:
            try:
                datos.append(float(v))
            except Exception:
                pass
        return datos

    # ------- ECDF -------
    @staticmethod
    def ecdf(datos: List[float]) -> Tuple[List[float], List[float]]:
        x = sorted(datos)
        n = len(x)
        y = [(i+1)/n for i in range(n)]
        return x, y

    # ------- CDFs teóricas -------
    @staticmethod
    def cdf_uniforme(x: float, a: float, b: float) -> float:
        if x <= a:
            return 0.0
        if x >= b:
            return 1.0
        return (x - a) / (b - a)

    @staticmethod
    def cdf_exponencial(x: float, lam: float) -> float:
        return 0.0 if x < 0 else 1 - math.exp(-lam * x)

    @staticmethod
    def cdf_normal(x: float, mu: float, sigma: float) -> float:
        z = (x - mu) / (sigma * math.sqrt(2))
        # CDF normal mediante erf
        return 0.5 * (1 + math.erf(z))

    # ------- p-valor KS (aprox asintótica) -------
    @staticmethod
    def pvalor_ks(d: float, n: int) -> float:
        if n <= 0:
            return 0.0
        t = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
        s = 0.0
        for j in range(1, 100):
            s += (-1)**(j-1) * math.exp(-2 * (j**2) * (t**2))
        p = max(0.0, min(1.0, 2 * s))
        return p

    # ------- Gamma incompleta regularizada Q(s,x) para cola chi² -------
    @staticmethod
    def gammaincc(s: float, x: float) -> float:
        if x < 0 or s <= 0:
            return 1.0
        ln_gamma_s = math.lgamma(s)

        def serie(a, x):
            gln = ln_gamma_s
            ap = a
            suma = 1.0 / a
            delta = suma
            for _ in range(1, 2000):
                ap += 1
                delta *= x / ap
                suma += delta
                if abs(delta) < abs(suma) * 1e-14:
                    break
            return suma * math.exp(-x + a * math.log(x) - gln)

        def fraccion_continua(a, x):
            gln = ln_gamma_s
            b = x + 1 - a
            c = 1.0 / 1e-30
            d = 1.0 / b
            h = d
            for i in range(1, 2000):
                an = -i * (i - a)
                b += 2.0
                d = an * d + b
                if abs(d) < 1e-30:
                    d = 1e-30
                c = b + an / c
                if abs(c) < 1e-30:
                    c = 1e-30
                d = 1.0 / d
                delta = d * c
                h *= delta
                if abs(delta - 1.0) < 1e-14:
                    break
            return math.exp(-x + a * math.log(x) - gln) * h

        if x < s + 1:
            P = serie(s, x)
            return 1.0 - P
        else:
            return fraccion_continua(s, x)

    @staticmethod
    def pvalor_chi2(chi2: float, gl: int) -> float:
        if gl <= 0:
            return 0.0
        s = gl / 2.0
        x = chi2 / 2.0
        return PruebasAjuste.gammaincc(s, x)

    # ------- Frecuencias para discretas -------
    @staticmethod
    def conteos_discretos(datos: List[int]) -> Dict[int, int]:
        conteos: Dict[int, int] = {}
        for v in datos:
            k = int(round(v))
            conteos[k] = conteos.get(k, 0) + 1
        return dict(sorted(conteos.items()))

    # ------- Chi-cuadrado para discretas -------
    @staticmethod
    def prueba_chi2_discreta(datos: List[int], pmf_func, soporte: List[int]) -> Tuple[float, int, float, Dict[int, Tuple[int, float]]]:
        """Devuelve (chi2, grupos, pvalor(0.0 placeholder), detalle_por_categoria).
        Agrupa colas si esperada < 5, cuando sea posible.
        """
        n = len(datos)
        obs = PruebasAjuste.conteos_discretos(datos)
        detalle: Dict[int, Tuple[int, float]] = {}
        esperados: List[Tuple[int, int, float]] = []  # (k, obs, exp)
        for k in soporte:
            o = obs.get(k, 0)
            e = n * pmf_func(k)
            esperados.append((k, o, e))
            detalle[k] = (o, e)

        agrupados = []  # (categorías, obs_sum, exp_sum)
        acum_o = 0.0
        acum_e = 0.0
        etiqueta = []
        for k, o, e in esperados:
            acum_o += o
            acum_e += e
            etiqueta.append(k)
            if acum_e >= 5.0:
                agrupados.append((tuple(etiqueta), acum_o, acum_e))
                acum_o = 0.0
                acum_e = 0.0
                etiqueta = []
        if acum_e > 0:
            if agrupados:
                ult_cat, ult_o, ult_e = agrupados.pop()
                agrupados.append((ult_cat + tuple(etiqueta), ult_o + acum_o, ult_e + acum_e))
            else:
                agrupados.append((tuple(etiqueta), acum_o, acum_e))

        chi2 = 0.0
        g = 0
        for _, o_sum, e_sum in agrupados:
            if e_sum > 0:
                chi2 += (o_sum - e_sum) ** 2 / e_sum
                g += 1
        return chi2, g, 0.0, detalle  # p-valor se calcula fuera con gl correctos

# ==========================
# Utilidades generales
# ==========================
class Utilidades:
    @staticmethod
    def es_flotante(s: str) -> bool:
        try:
            float(s)
            return True
        except Exception:
            return False

    @staticmethod
    def es_entero(s: str) -> bool:
        try:
            int(float(s))
            return True
        except Exception:
            return False

    @staticmethod
    def exportar_txt(ruta: str, encabezado: str, datos: List[float | int]):
        with open(ruta, 'w', encoding='utf-8') as f:
            f.write(encabezado.strip() + "\n")
            for i, v in enumerate(datos, start=1):
                f.write(f"{i}\t{v}\n")

# ==================================
# Monte Carlo: simulación de M/M/1
# ==================================
class SimuladorMM1:
    """Simula una **cola M/M/1** (llegadas Poisson λ, servicios exp μ).

    - Genera interarribos ~ Exp(λ) y tiempos de servicio ~ Exp(μ) con el **GLC** provisto.
    - Procesa **N clientes** y calcula:
        * Wq: tiempo promedio en cola
        * W: tiempo promedio en el sistema
        * Lq, L (Little) como aproximación por promedios de tiempos
        * Utilización ρ ≈ λ/μ (teórica) y empírica por tiempo ocupado/tiempo total
        * IC del 95% para W y Wq (normal aproximada)
    - Devuelve muestras de Wq y W por cliente para graficar.
    """

    def __init__(self, glc: GeneradorLinealCongruente):
        self.glc = glc
        self.dist = Distribuciones(glc)

    def simular(self, lam: float, mu: float, n_clientes: int):
        if lam <= 0 or mu <= 0:
            raise ValueError("λ y μ deben ser > 0")
        if n_clientes <= 0:
            raise ValueError("N debe ser > 0")
        if lam >= mu:
            # Permitimos simular, pero avisamos que el sistema no es estable en teoría.
            pass

        # Estados
        reloj = 0.0
        prox_llegada = self.dist.exponencial(lam)
        prox_salida = math.inf
        cola = []  # tiempos de llegada de clientes en cola
        servidor_ocupado = False

        # Métricas por cliente
        wq_muestra: List[float] = []
        w_muestra: List[float] = []

        atendidos = 0
        tiempo_ocupado = 0.0
        t_ultima_actualizacion = 0.0

        # Para seguimiento del estado (opcional)
        # eventos = []  # (tiempo, tipo)

        while atendidos < n_clientes:
            # Avanzar al siguiente evento
            t_evento = min(prox_llegada, prox_salida)
            # Actualizar tiempo ocupado del servidor
            if servidor_ocupado:
                tiempo_ocupado += (t_evento - t_ultima_actualizacion)
            t_ultima_actualizacion = t_evento
            reloj = t_evento

            if prox_llegada <= prox_salida:
                # Evento: llegada
                # eventos.append((reloj, 'L'))
                if not servidor_ocupado:
                    # Entra directo a servicio
                    servidor_ocupado = True
                    servicio = self.dist.exponencial(mu)
                    prox_salida = reloj + servicio
                    # Wq = 0 para este cliente; W = servicio
                    wq_muestra.append(0.0)
                    w_muestra.append(servicio)
                else:
                    # Espera en cola; guardamos tiempo de llegada
                    cola.append(reloj)
                # Programar próxima llegada
                prox_llegada = reloj + self.dist.exponencial(lam)
            else:
                # Evento: salida
                # eventos.append((reloj, 'S'))
                atendidos += 1
                if cola:
                    # Pasa el siguiente cliente
                    t_llegada_cliente = cola.pop(0)
                    # Este cliente esperó en cola hasta ahora
                    wq = reloj - t_llegada_cliente
                    servicio = self.dist.exponencial(mu)
                    prox_salida = reloj + servicio
                    # Registrar métricas del cliente que entra ahora
                    wq_muestra.append(wq)
                    w_muestra.append(wq + servicio)
                    servidor_ocupado = True
                else:
                    # Cola vacía
                    servidor_ocupado = False
                    prox_salida = math.inf

        # Métricas finales
        n = len(wq_muestra)
        prom_wq = sum(wq_muestra) / n
        prom_w = sum(w_muestra) / n
        # Little aproximado usando λ efectivo (clientes/tiempo total)
        tiempo_total = reloj if reloj > 0 else 1.0
        tasa_empirica = n / tiempo_total
        Lq_aprox = tasa_empirica * prom_wq
        L_aprox = tasa_empirica * prom_w
        rho_teor = lam / mu
        rho_emp = tiempo_ocupado / tiempo_total

        def ic95(muestra: List[float]):
            n = len(muestra)
            media = sum(muestra) / n
            if n > 1:
                var = sum((x - media) ** 2 for x in muestra) / (n - 1)
                sd = math.sqrt(var)
                half = 1.96 * sd / math.sqrt(n)
                return media - half, media + half
            else:
                return media, media

        ic_wq = ic95(wq_muestra)
        ic_w = ic95(w_muestra)

        resumen = {
            'N': n,
            'λ': lam,
            'μ': mu,
            'ρ_teórico': rho_teor,
            'ρ_empírico': rho_emp,
            'Wq_prom': prom_wq,
            'W_prom': prom_w,
            'IC95_Wq': ic_wq,
            'IC95_W': ic_w,
            'Lq_aprox': Lq_aprox,
            'L_aprox': L_aprox,
            'tiempo_total': tiempo_total,
            'tasa_empírica': tasa_empirica,
        }
        return resumen, wq_muestra, w_muestra

# ======================
# Interfaz de Usuario
# ======================
class Aplicacion(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Simulador y Pruebas de Ajuste — GLC + POO (ES)")
        self.geometry("1200x780")
        self.minsize(1100, 720)

        # Estilo ttk
        self.estilo = ttk.Style(self)
        try:
            self.estilo.theme_use('clam')
        except Exception:
            pass

        # Estado
        self.datos_generados: List[float | int] = []
        self.glc: Optional[GeneradorLinealCongruente] = None
        self.dist: Optional[Distribuciones] = None
        self.montecarlo_resultados = None  # cache último resumen/wq/w

        # Menú
        self._construir_menu()

        # Pestañas
        self.cuaderno = ttk.Notebook(self)
        self.cuaderno.pack(fill=tk.BOTH, expand=True)

        self.pest_gen = ttk.Frame(self.cuaderno)
        self.pest_ajus = ttk.Frame(self.cuaderno)
        self.pest_mc = ttk.Frame(self.cuaderno)
        self.cuaderno.add(self.pest_gen, text="1) Generación")
        self.cuaderno.add(self.pest_ajus, text="2) Prueba de ajuste")
        self.cuaderno.add(self.pest_mc, text="3) Monte Carlo (M/M/1)")

        # Construir cada pestaña
        self._construir_pestana_generacion(self.pest_gen)
        self._construir_pestana_ajuste(self.pest_ajus)
        self._construir_pestana_montecarlo(self.pest_mc)

    # --------- Menú ---------
    def _construir_menu(self):
        barra = tk.Menu(self)

        menu_archivo = tk.Menu(barra, tearoff=0)
        menu_archivo.add_command(label="Exportar datos generados a .txt", command=self.exportar_datos)
        menu_archivo.add_command(label="Exportar resultados Monte Carlo a .txt", command=self.exportar_mc_resumen)
        menu_archivo.add_command(label="Exportar muestra Monte Carlo a .txt", command=self.exportar_mc_muestra)
        menu_archivo.add_separator()
        menu_archivo.add_command(label="Salir", command=self.quit)

        menu_ayuda = tk.Menu(barra, tearoff=0)
        menu_ayuda.add_command(label="Acerca de", command=self.mostrar_acerca_de)

        barra.add_cascade(label="Archivo", menu=menu_archivo)
        barra.add_cascade(label="Ayuda", menu=menu_ayuda)
        self.config(menu=barra)

    # --------- Pestaña 1: Generación ---------
    def _construir_pestana_generacion(self, raiz):
        cont = ttk.Frame(raiz, padding=12)
        cont.pack(fill=tk.BOTH, expand=True)

        # Izquierda: configuración
        izq = ttk.LabelFrame(cont, text="Configuración", padding=12)
        izq.pack(side=tk.LEFT, fill=tk.Y)

        # Semilla
        marco_semilla = ttk.LabelFrame(izq, text="Semilla del generador", padding=8)
        marco_semilla.pack(fill=tk.X, pady=6)

        self.modo_semilla = tk.StringVar(value='auto')
        ttk.Radiobutton(marco_semilla, text="Automática", value='auto', variable=self.modo_semilla, command=self._alternar_semilla).pack(anchor='w')
        ttk.Radiobutton(marco_semilla, text="Definida por el usuario", value='manual', variable=self.modo_semilla, command=self._alternar_semilla).pack(anchor='w')

        fila_semilla = ttk.Frame(marco_semilla)
        fila_semilla.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(fila_semilla, text="Semilla (entero):").pack(side=tk.LEFT)
        self.entrada_semilla = ttk.Entry(fila_semilla, width=18)
        self.entrada_semilla.pack(side=tk.LEFT, padx=(6, 0))
        self.entrada_semilla.configure(state=tk.DISABLED)

        ttk.Button(marco_semilla, text="Inicializar GLC", command=self._inicializar_glc).pack(pady=6, fill=tk.X)

        # Distribución
        marco_dist = ttk.LabelFrame(izq, text="Distribución", padding=8)
        marco_dist.pack(fill=tk.X, pady=6)

        ttk.Label(marco_dist, text="Tipo:").pack(anchor='w')
        self.var_dist = tk.StringVar(value='Bernoulli')
        self.combo_dist = ttk.Combobox(marco_dist, textvariable=self.var_dist,
                                       values=["Bernoulli", "Binomial", "Poisson", "Uniforme", "Exponencial", "Normal"],
                                       state="readonly")
        self.combo_dist.pack(fill=tk.X, pady=4)
        self.combo_dist.bind("<<ComboboxSelected>>", lambda e: self._actualizar_parametros())

        # Parámetros dinámicos
        self.marco_parametros = ttk.Frame(marco_dist)
        self.marco_parametros.pack(fill=tk.X, pady=(6, 0))

        # Muestreo
        marco_muestras = ttk.LabelFrame(izq, text="Muestreo", padding=8)
        marco_muestras.pack(fill=tk.X, pady=6)

        fila_muestras = ttk.Frame(marco_muestras)
        fila_muestras.pack(fill=tk.X)
        ttk.Label(fila_muestras, text="N° de muestras:").pack(side=tk.LEFT)
        self.entrada_n = ttk.Entry(fila_muestras, width=12)
        self.entrada_n.pack(side=tk.LEFT, padx=(6, 0))
        self.entrada_n.insert(0, "100")

        ttk.Button(marco_muestras, text="Generar", command=self.generar).pack(pady=6, fill=tk.X)

        # Derecha: resultados
        der = ttk.LabelFrame(cont, text="Resultados", padding=12)
        der.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(12, 0))

        # Resumen
        marco_resumen = ttk.Frame(der)
        marco_resumen.pack(fill=tk.X)

        self.var_resumen = tk.StringVar(value="Sin datos generados.")
        self.lbl_resumen = ttk.Label(marco_resumen, textvariable=self.var_resumen, font=("TkDefaultFont", 10, "italic"))
        self.lbl_resumen.pack(anchor='w', pady=(0, 8))

        # Tabla
        columnas = ("#", "Valor")
        self.tabla = ttk.Treeview(der, columns=columnas, show='headings', height=18)
        self.tabla.heading("#", text="#")
        self.tabla.heading("Valor", text="Valor")
        self.tabla.column("#", width=60, anchor='center')
        self.tabla.column("Valor", anchor='w')

        barra_v = ttk.Scrollbar(der, orient="vertical", command=self.tabla.yview)
        self.tabla.configure(yscroll=barra_v.set)

        self.tabla.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        barra_v.pack(side=tk.LEFT, fill=tk.Y)

        # Botón exportar
        pie = ttk.Frame(der)
        pie.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(pie, text="Exportar a .txt", command=self.exportar_datos).pack(anchor='e')

        # Inicial por defecto
        self._actualizar_parametros()

    # --------- Pestaña 2: Pruebas de ajuste ---------
    def _construir_pestana_ajuste(self, raiz):
        cont = ttk.Frame(raiz, padding=12)
        cont.pack(fill=tk.BOTH, expand=True)

        # Izquierda: controles
        izq = ttk.LabelFrame(cont, text="Datos y configuración de ajuste", padding=12)
        izq.pack(side=tk.LEFT, fill=tk.Y)

        # Área de datos
        marco_datos = ttk.LabelFrame(izq, text="Datos (pegar o cargar archivo)", padding=8)
        marco_datos.pack(fill=tk.BOTH, pady=6)

        self.txt_datos = tk.Text(marco_datos, width=38, height=14)
        self.txt_datos.pack(fill=tk.BOTH, expand=True)

        fila_btn = ttk.Frame(marco_datos)
        fila_btn.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(fila_btn, text="Cargar archivo...", command=self._cargar_archivo_datos).pack(side=tk.LEFT)
        ttk.Button(fila_btn, text="Usar datos generados (Pestaña 1)", command=self._usar_datos_generados).pack(side=tk.LEFT, padx=6)

        # Distribución para ajuste
        marco_ajuste = ttk.LabelFrame(izq, text="Distribución asumida/indicada", padding=8)
        marco_ajuste.pack(fill=tk.X, pady=6)

        self.var_ajuste = tk.StringVar(value='Normal')
        self.combo_ajuste = ttk.Combobox(marco_ajuste, textvariable=self.var_ajuste,
                                         values=["Bernoulli", "Binomial", "Poisson", "Uniforme", "Exponencial", "Normal"],
                                         state="readonly")
        self.combo_ajuste.pack(fill=tk.X)
        self.combo_ajuste.bind("<<ComboboxSelected>>", lambda e: self._actualizar_parametros_ajuste())

        self.marco_param_ajuste = ttk.Frame(marco_ajuste)
        self.marco_param_ajuste.pack(fill=tk.X, pady=(8, 0))

        # Nivel de significancia
        marco_alpha = ttk.LabelFrame(izq, text="Nivel de significancia (α)", padding=8)
        marco_alpha.pack(fill=tk.X, pady=6)
        self.entrada_alpha = ttk.Entry(marco_alpha, width=10)
        self.entrada_alpha.insert(0, "0.05")
        self.entrada_alpha.pack(side=tk.LEFT)

        ttk.Button(izq, text="Evaluar ajuste", command=self.evaluar_ajuste).pack(fill=tk.X, pady=(10,0))

        # Derecha: resultados + gráfico
        der = ttk.LabelFrame(cont, text="Resultados de la prueba", padding=12)
        der.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(12, 0))

        # Tabla de resultados
        cols = ("Métrica", "Valor")
        self.tabla_res = ttk.Treeview(der, columns=cols, show='headings', height=10)
        self.tabla_res.heading("Métrica", text="Métrica")
        self.tabla_res.heading("Valor", text="Valor")
        self.tabla_res.column("Métrica", width=260)
        self.tabla_res.column("Valor", width=220)
        self.tabla_res.pack(fill=tk.X)

        # Gráfico
        marco_fig = ttk.LabelFrame(der, text="Gráfico de comparación")
        marco_fig.pack(fill=tk.BOTH, expand=True, pady=(10,0))
        self.fig = plt.Figure(figsize=(6,4), dpi=100)
        self.ejes = self.fig.add_subplot(111)
        self.lienzo = FigureCanvasTkAgg(self.fig, master=marco_fig)
        self.lienzo.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._actualizar_parametros_ajuste()

    # --------- Pestaña 3: Monte Carlo (M/M/1) ---------
    def _construir_pestana_montecarlo(self, raiz):
        cont = ttk.Frame(raiz, padding=12)
        cont.pack(fill=tk.BOTH, expand=True)

        # Izquierda (controles)
        izq = ttk.LabelFrame(cont, text="Parámetros de la simulación M/M/1", padding=12)
        izq.pack(side=tk.LEFT, fill=tk.Y)

        # Semilla
        marco_sem = ttk.LabelFrame(izq, text="Semilla", padding=8)
        marco_sem.pack(fill=tk.X)
        ttk.Label(marco_sem, text="Usa el mismo GLC de la app. Si no está inicializado, se usa semilla automática.").pack(anchor='w')

        # Parámetros λ y μ
        def fila_param(lbl, defecto):
            fr = ttk.Frame(izq)
            fr.pack(fill=tk.X, pady=3)
            ttk.Label(fr, text=lbl).pack(side=tk.LEFT)
            e = ttk.Entry(fr, width=10)
            e.insert(0, str(defecto))
            e.pack(side=tk.LEFT, padx=6)
            return e

        self.ent_lam = fila_param("λ (llegadas/tiempo):", 0.8)
        self.ent_mu = fila_param("μ (servicios/tiempo):", 1.0)
        self.ent_N = fila_param("N clientes a simular:", 3000)

        ttk.Button(izq, text="Simular", command=self.simular_mm1).pack(fill=tk.X, pady=(10,0))

        # Derecha (resultados)
        der = ttk.LabelFrame(cont, text="Resultados Monte Carlo", padding=12)
        der.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(12, 0))

        # Tabla resumen
        cols = ("Métrica", "Valor")
        self.tabla_mc = ttk.Treeview(der, columns=cols, show='headings', height=10)
        self.tabla_mc.heading("Métrica", text="Métrica")
        self.tabla_mc.heading("Valor", text="Valor")
        self.tabla_mc.column("Métrica", width=280)
        self.tabla_mc.column("Valor", width=260)
        self.tabla_mc.pack(fill=tk.X)

        # Gráficos: promedio acumulado y histograma
        marco_figs = ttk.Frame(der)
        marco_figs.pack(fill=tk.BOTH, expand=True)

        self.fig_mc1 = plt.Figure(figsize=(5.2,3.4), dpi=100)
        self.ax_mc1 = self.fig_mc1.add_subplot(111)
        self.canvas_mc1 = FigureCanvasTkAgg(self.fig_mc1, master=marco_figs)
        self.canvas_mc1.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0,6))

        self.fig_mc2 = plt.Figure(figsize=(5.2,3.4), dpi=100)
        self.ax_mc2 = self.fig_mc2.add_subplot(111)
        self.canvas_mc2 = FigureCanvasTkAgg(self.fig_mc2, master=marco_figs)
        self.canvas_mc2.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Tabla de primeras filas (muestra Wq/W)
        marco_tbl = ttk.LabelFrame(der, text="Primeras observaciones (Wq y W)")
        marco_tbl.pack(fill=tk.BOTH, expand=False, pady=(8,0))
        cols2 = ("#", "Wq", "W")
        self.tabla_mc_det = ttk.Treeview(marco_tbl, columns=cols2, show='headings', height=8)
        for c, w in zip(cols2, (60, 120, 120)):
            self.tabla_mc_det.heading(c, text=c)
            self.tabla_mc_det.column(c, width=w, anchor='center')
        self.tabla_mc_det.pack(fill=tk.X)

    # --------- Callbacks comunes ---------
    def _alternar_semilla(self):
        if self.modo_semilla.get() == 'manual':
            self.entrada_semilla.configure(state=tk.NORMAL)
        else:
            self.entrada_semilla.configure(state=tk.DISABLED)

    def _inicializar_glc(self):
        modo = self.modo_semilla.get()
        if modo == 'manual':
            s = self.entrada_semilla.get().strip()
            if not s or not Utilidades.es_entero(s):
                messagebox.showerror("Error", "Ingrese una semilla entera válida.")
                return
            semilla = int(s)
        else:
            semilla = GeneradorLinealCongruente.semilla_automatica()
        self.glc = GeneradorLinealCongruente(semilla)
        self.dist = Distribuciones(self.glc)
        messagebox.showinfo("GLC", f"Generador inicializado correctamente.\nSemilla = {semilla}")

    def _limpiar_marco(self, marco):
        for w in marco.winfo_children():
            w.destroy()

    def _actualizar_parametros(self):
        self._limpiar_marco(self.marco_parametros)
        d = self.var_dist.get()

        def agregar_entrada(lbl, defecto=""):
            fila = ttk.Frame(self.marco_parametros)
            fila.pack(fill=tk.X, pady=2)
            ttk.Label(fila, text=lbl).pack(side=tk.LEFT)
            e = ttk.Entry(fila, width=14)
            e.pack(side=tk.LEFT, padx=(6, 0))
            if defecto != "":
                e.insert(0, str(defecto))
            return e

        if d == "Bernoulli":
            self.entradas = {'p': agregar_entrada("p (0-1):", "0.5")}
        elif d == "Binomial":
            self.entradas = {'n': agregar_entrada("n (entero ≥0):", "10"),
                             'p': agregar_entrada("p (0-1):", "0.5")}
        elif d == "Poisson":
            self.entradas = {'lam': agregar_entrada("λ (>0):", "4.0")}
        elif d == "Uniforme":
            self.entradas = {'a': agregar_entrada("a:", "0"),
                             'b': agregar_entrada("b:", "1")}
        elif d == "Exponencial":
            self.entradas = {'lam': agregar_entrada("λ (>0):", "1.0")}
        elif d == "Normal":
            self.entradas = {'mu': agregar_entrada("μ:", "0.0"),
                             'sigma': agregar_entrada("σ (>0):", "1.0")}
        else:
            self.entradas = {}

    def generar(self):
        if self.glc is None or self.dist is None:
            messagebox.showwarning("Atención", "Inicialice el generador primero (defina la semilla).")
            return
        n_str = self.entrada_n.get().strip()
        if not n_str or not Utilidades.es_entero(n_str):
            messagebox.showerror("Error", "Ingrese un número de muestras entero válido.")
            return
        N = int(float(n_str))
        if N <= 0:
            messagebox.showerror("Error", "El número de muestras debe ser > 0.")
            return

        d = self.var_dist.get()
        pars = {k: v.get().strip() for k, v in self.entradas.items()}

        try:
            if d == "Bernoulli":
                p = float(pars['p']); assert 0.0 <= p <= 1.0
                datos = [self.dist.bernoulli(p) for _ in range(N)]
            elif d == "Binomial":
                n = int(float(pars['n'])); p = float(pars['p'])
                assert n >= 0 and 0.0 <= p <= 1.0
                datos = [self.dist.binomial(n, p) for _ in range(N)]
            elif d == "Poisson":
                lam = float(pars['lam']); assert lam > 0
                datos = [self.dist.poisson(lam) for _ in range(N)]
            elif d == "Uniforme":
                a = float(pars['a']); b = float(pars['b']); assert b > a
                datos = [self.dist.uniforme(a, b) for _ in range(N)]
            elif d == "Exponencial":
                lam = float(pars['lam']); assert lam > 0
                datos = [self.dist.exponencial(lam) for _ in range(N)]
            elif d == "Normal":
                mu = float(pars['mu']); sigma = float(pars['sigma']); assert sigma > 0
                datos = [self.dist.normal(mu, sigma) for _ in range(N)]
            else:
                messagebox.showerror("Error", "Distribución no soportada.")
                return
        except AssertionError:
            messagebox.showerror("Parámetros inválidos", "Revise los parámetros de la distribución.")
            return

        self.datos_generados = datos
        self._refrescar_tabla()
        self._actualizar_resumen()

    def _refrescar_tabla(self):
        for fila in self.tabla.get_children():
            self.tabla.delete(fila)
        for i, v in enumerate(self.datos_generados, start=1):
            self.tabla.insert("", tk.END, values=(i, v))

    def _actualizar_resumen(self):
        if not self.datos_generados:
            self.var_resumen.set("Sin datos generados.")
            return
        n = len(self.datos_generados)
        media = sum(self.datos_generados) / n
        if n > 1:
            var = sum((x - media) ** 2 for x in self.datos_generados) / (n - 1)
            sd = math.sqrt(var)
        else:
            sd = 0.0
        vmin = min(self.datos_generados); vmax = max(self.datos_generados)
        self.var_resumen.set(f"N={n} | media={media:.6g} | sd={sd:.6g} | min={vmin:.6g} | max={vmax:.6g}")

    def exportar_datos(self):
        if not self.datos_generados:
            messagebox.showwarning("Atención", "No hay datos para exportar.")
            return
        d = self.var_dist.get()
        ruta = filedialog.asksaveasfilename(
            title="Guardar como",
            defaultextension=".txt",
            filetypes=[("Archivo de texto", "*.txt"), ("Todos los archivos", "*.*")],
            initialfile=f"datos_{d.lower()}_{int(time.time())}.txt",
        )
        if not ruta:
            return
        encabezado = f"Datos generados — Distribución: {d} | Fecha: {time.strftime('%Y-%m-%d %H:%M:%S')}"
        try:
            Utilidades.exportar_txt(ruta, encabezado, self.datos_generados)
            messagebox.showinfo("Éxito", f"Datos exportados en:\n{ruta}")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo exportar: {e}")

    # --------- Pestaña 2: helpers ---------
    def _actualizar_parametros_ajuste(self):
        self._limpiar_marco(self.marco_param_ajuste)
        d = self.var_ajuste.get()

        def agregar(lbl, defecto=""):
            fila = ttk.Frame(self.marco_param_ajuste)
            fila.pack(fill=tk.X, pady=2)
            ttk.Label(fila, text=lbl).pack(side=tk.LEFT)
            e = ttk.Entry(fila, width=14)
            e.pack(side=tk.LEFT, padx=(6, 0))
            if defecto != "":
                e.insert(0, str(defecto))
            return e

        self.entradas_ajuste = {}
        if d == 'Bernoulli':
            ttk.Label(self.marco_param_ajuste, text="p se estima como la media de los datos (automático)").pack(anchor='w')
        elif d == 'Binomial':
            self.entradas_ajuste['n'] = agregar("n (entero, requerido):", "10")
            ttk.Label(self.marco_param_ajuste, text="p se estima como media/n.").pack(anchor='w')
        elif d == 'Poisson':
            ttk.Label(self.marco_param_ajuste, text="λ se estima como la media de los datos.").pack(anchor='w')
        elif d == 'Uniforme':
            ttk.Label(self.marco_param_ajuste, text="a y b se estiman como min y max de los datos.").pack(anchor='w')
        elif d == 'Exponencial':
            ttk.Label(self.marco_param_ajuste, text="λ se estima como 1/media (método de momentos).").pack(anchor='w')
        elif d == 'Normal':
            ttk.Label(self.marco_param_ajuste, text="μ y σ se estiman como media y desviación estándar.").pack(anchor='w')

    def _cargar_archivo_datos(self):
        ruta = filedialog.askopenfilename(title="Abrir datos",
                                          filetypes=[("Texto", "*.txt"), ("CSV", "*.csv"), ("Todos", "*.*")])
        if not ruta:
            return
        try:
            with open(ruta, 'r', encoding='utf-8') as f:
                contenido = f.read()
            self.txt_datos.delete('1.0', tk.END)
            self.txt_datos.insert(tk.END, contenido)
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo leer el archivo: {e}")

    def _usar_datos_generados(self):
        if not self.datos_generados:
            messagebox.showwarning("Atención", "No hay datos generados en la pestaña 1.")
            return
        texto = "\n".join(str(v) for v in self.datos_generados)
        self.txt_datos.delete('1.0', tk.END)
        self.txt_datos.insert(tk.END, texto)

    def evaluar_ajuste(self):
        bruto = self.txt_datos.get('1.0', tk.END)
        datos = PruebasAjuste.parsear_serie(bruto)
        if not datos:
            messagebox.showerror("Error", "Ingrese o cargue datos numéricos.")
            return
        a_str = self.entrada_alpha.get().strip()
        try:
            alpha = float(a_str)
            assert 0 < alpha < 1
        except Exception:
            messagebox.showerror("Error", "α inválido. Use un número entre 0 y 1 (ej: 0.05).")
            return

        d = self.var_ajuste.get()
        self.tabla_res.delete(*self.tabla_res.get_children())
        self.ejes.clear()

        if d in ("Uniforme", "Exponencial", "Normal"):
            self._ajuste_continuo(datos, d, alpha)
        elif d in ("Bernoulli", "Binomial", "Poisson"):
            enteros = [int(round(x)) for x in datos]
            if any(abs(x - r) > 1e-6 for x, r in zip(datos, enteros)):
                messagebox.showwarning("Aviso", "Se redondearán los datos al entero más cercano para prueba discreta.")
            self._ajuste_discreto(enteros, d, alpha)
        else:
            messagebox.showerror("Error", "Distribución no soportada.")
            return

        self.lienzo.draw()

    # ---- Ajuste continuo (KS) ----
    def _ajuste_continuo(self, datos: List[float], dist: str, alpha: float):
        n = len(datos)
        x_ord, ecdf = PruebasAjuste.ecdf(datos)

        # Estimar parámetros y CDF
        if dist == 'Uniforme':
            a = min(datos); b = max(datos)
            def F(x): return PruebasAjuste.cdf_uniforme(x, a, b)
            params = {'a': a, 'b': b}
        elif dist == 'Exponencial':
            media = sum(datos)/n
            lam = 1.0 / media if media > 0 else 1e-9
            def F(x): return PruebasAjuste.cdf_exponencial(x, lam)
            params = {'λ': lam}
        elif dist == 'Normal':
            media = sum(datos)/n
            var = sum((x-media)**2 for x in datos) / n
            sigma = math.sqrt(var) if var > 0 else 1e-9
            def F(x): return PruebasAjuste.cdf_normal(x, media, sigma)
            params = {'μ': media, 'σ': sigma}
        else:
            return

        D = max(abs(Fi_emp - F(xi)) for xi, Fi_emp in zip(x_ord, ecdf))
        pval = PruebasAjuste.pvalor_ks(D, n)
        decision = "Rechazar H0" if pval < alpha else "No rechazar H0"

        filas = [
            ("Distribución", dist),
            *[(f"Parámetro {k}", f"{v:.6g}") for k, v in params.items()],
            ("Estadístico KS (D)", f"{D:.6g}"),
            ("p-valor (aprox)", f"{pval:.6g}"),
            ("Decisión (α={:.3g})".format(alpha), decision)
        ]
        for k, v in filas:
            self.tabla_res.insert("", tk.END, values=(k, v))

        # Gráfico: ECDF vs CDF teórica
        self.ejes.plot(x_ord, ecdf, drawstyle='steps-post', label='ECDF (datos)')
        malla_x = x_ord
        malla_F = [F(x) for x in malla_x]
        self.ejes.plot(malla_x, malla_F, label=f"CDF {dist} ajustada")
        self.ejes.set_title(f"KS: ECDF vs CDF {dist}")
        self.ejes.set_xlabel("x")
        self.ejes.set_ylabel("F(x)")
        self.ejes.legend(loc='best')
        self.ejes.grid(True, alpha=0.3)

    # ---- Ajuste discreto (Chi²) ----
    def _ajuste_discreto(self, datos: List[int], dist: str, alpha: float):
        n = len(datos)
        conteos = PruebasAjuste.conteos_discretos(datos)

        if dist == 'Bernoulli':
            media = sum(datos)/n
            p = max(0.0, min(1.0, media))
            def pmf(k): return p if k == 1 else (1-p if k == 0 else 0.0)
            soporte = [0, 1]
            params = {'p': p}
            num_param = 1
        elif dist == 'Binomial':
            n_str = self.entradas_ajuste.get('n').get().strip() if self.entradas_ajuste.get('n') else '10'
            if not n_str or not Utilidades.es_entero(n_str):
                messagebox.showerror("Error", "En Binomial debe indicar n (entero).")
                return
            n_bin = int(float(n_str))
            if n_bin <= 0:
                messagebox.showerror("Error", "n debe ser > 0")
                return
            media = sum(datos)/n
            p = max(0.0, min(1.0, media / n_bin))
            def combinatoria(N, K):
                if K < 0 or K > N: return 0
                r = 1
                for i in range(1, K+1):
                    r = r * (N - K + i) // i
                return r
            def pmf(k):
                if 0 <= k <= n_bin:
                    return combinatoria(n_bin, k) * (p**k) * ((1-p)**(n_bin-k))
                return 0.0
            soporte = list(range(0, n_bin+1))
            params = {'n': n_bin, 'p': p}
            num_param = 1  # solo p estimado (n dado)
        elif dist == 'Poisson':
            lam = sum(datos)/n
            def pmf(k):
                if k < 0: return 0.0
                return math.exp(-lam) * (lam**k) / math.factorial(k)
            k_max = max(max(conteos.keys()), int(lam + 10*math.sqrt(max(lam,1))))
            soporte = list(range(0, k_max+1))
            params = {'λ': lam}
            num_param = 1
        else:
            return

        chi2, grupos, _, detalle = PruebasAjuste.prueba_chi2_discreta(datos, pmf, soporte)
        gl = max(1, grupos - num_param - 1)
        pval = PruebasAjuste.pvalor_chi2(chi2, gl)
        decision = "Rechazar H0" if pval < alpha else "No rechazar H0"

        filas = [
            ("Distribución", dist),
            *[(f"Parámetro {k}", f"{v:.6g}") for k, v in params.items()],
            ("Estadístico Chi²", f"{chi2:.6g}"),
            ("gl (df)", str(gl)),
            ("p-valor (aprox)", f"{pval:.6g}"),
            ("Decisión (α={:.3g})".format(alpha), decision)
        ]
        for k, v in filas:
            self.tabla_res.insert("", tk.END, values=(k, v))

        # Gráfico: barras observado vs esperado
        ks = sorted(set(list(detalle.keys())))
        obs = [detalle[k][0] if k in detalle else 0 for k in ks]
        esp = [detalle[k][1] if k in detalle else 0.0 for k in ks]
        self.ejes.bar([k-0.2 for k in ks], obs, width=0.4, label='Observado')
        self.ejes.bar([k+0.2 for k in ks], esp, width=0.4, label='Esperado')
        self.ejes.set_title(f"Chi-cuadrado: Observado vs Esperado ({dist})")
        self.ejes.set_xlabel("k")
        self.ejes.set_ylabel("Frecuencia")
        self.ejes.legend(loc='best')
        self.ejes.grid(True, axis='y', alpha=0.3)

    # --------- Monte Carlo actions ---------
    def simular_mm1(self):
        # Inicializar GLC si aún no existe
        if self.glc is None:
            self.glc = GeneradorLinealCongruente(GeneradorLinealCongruente.semilla_automatica())
        sim = SimuladorMM1(self.glc)

        # Validar entradas
        s_lam = self.ent_lam.get().strip()
        s_mu = self.ent_mu.get().strip()
        s_N = self.ent_N.get().strip()
        try:
            lam = float(s_lam)
            mu = float(s_mu)
            N = int(float(s_N))
            assert lam > 0 and mu > 0 and N > 0
        except Exception:
            messagebox.showerror("Error", "Parámetros inválidos. Use λ>0, μ>0, N entero>0.")
            return

        if lam >= mu:
            messagebox.showwarning("Aviso de estabilidad", "λ ≥ μ: el sistema M/M/1 no es estable en teoría (ρ ≥ 1). La simulación puede explotar o dar promedios muy grandes.")

        # Ejecutar simulación
        resumen, wq, w = sim.simular(lam, mu, N)
        self.montecarlo_resultados = (resumen, wq, w)

        # Pinta tabla resumen
        self.tabla_mc.delete(*self.tabla_mc.get_children())
        def fila(k, v):
            if isinstance(v, tuple):
                return f"({v[0]:.6g}, {v[1]:.6g})"
            if isinstance(v, float):
                return f"{v:.6g}"
            return str(v)
        for k in [
            'N','λ','μ','ρ_teórico','ρ_empírico','Wq_prom','W_prom','IC95_Wq','IC95_W','Lq_aprox','L_aprox','tasa_empírica','tiempo_total']:
            self.tabla_mc.insert("", tk.END, values=(k, fila(k and resumen[k], resumen[k]) if False else k))
        # Fix: insert properly
        self.tabla_mc.delete(*self.tabla_mc.get_children())
        for k in ['N','λ','μ','ρ_teórico','ρ_empírico','Wq_prom','W_prom','IC95_Wq','IC95_W','Lq_aprox','L_aprox','tasa_empírica','tiempo_total']:
            self.tabla_mc.insert("", tk.END, values=(k, fila(k, resumen[k]) if isinstance(resumen[k], (float, tuple)) else str(resumen[k])))

        # Graficar promedio acumulado de Wq
        self.ax_mc1.clear()
        acum = 0.0
        y = []
        for i, v in enumerate(wq, start=1):
            acum += v
            y.append(acum / i)
        self.ax_mc1.plot(range(1, len(y)+1), y)
        self.ax_mc1.set_title("Promedio acumulado de Wq")
        self.ax_mc1.set_xlabel("Cliente")
        self.ax_mc1.set_ylabel("Wq promedio")
        self.ax_mc1.grid(True, alpha=0.3)
        self.canvas_mc1.draw()

        # Histograma de W (tiempo total en sistema)
        self.ax_mc2.clear()
        # Construir histograma manual (10 bins) para no depender de numpy
        if w:
            mn, mx = min(w), max(w)
            if mx == mn:
                bins = [mn, mx+1e-9]
            else:
                k = 10
                ancho = (mx - mn) / k
                bins = [mn + i*ancho for i in range(k+1)]
            # Conteos
            conteos = [0]*(len(bins)-1)
            for xi in w:
                if xi == bins[-1]:
                    idx = len(conteos)-1
                else:
                    idx = min(int((xi - bins[0]) / (bins[1]-bins[0])), len(conteos)-1)
                if 0 <= idx < len(conteos):
                    conteos[idx] += 1
            # Barras
            centros = [(bins[i]+bins[i+1])/2 for i in range(len(conteos))]
            self.ax_mc2.bar(centros, conteos, width=(bins[1]-bins[0])*0.9)
        self.ax_mc2.set_title("Histograma de W (tiempo en sistema)")
        self.ax_mc2.set_xlabel("W")
        self.ax_mc2.set_ylabel("Frecuencia")
        self.ax_mc2.grid(True, axis='y', alpha=0.3)
        self.canvas_mc2.draw()

        # Tabla de detalle (primeras 15 filas)
        self.tabla_mc_det.delete(*self.tabla_mc_det.get_children())
        m = min(15, len(w))
        for i in range(m):
            self.tabla_mc_det.insert("", tk.END, values=(i+1, f"{wq[i]:.6g}", f"{w[i]:.6g}"))

        messagebox.showinfo("Monte Carlo", "Simulación finalizada.")

    def exportar_mc_resumen(self):
        if not self.montecarlo_resultados:
            messagebox.showwarning("Atención", "Aún no hay resultados de Monte Carlo.")
            return
        resumen, wq, w = self.montecarlo_resultados
        ruta = filedialog.asksaveasfilename(
            title="Guardar resumen Monte Carlo",
            defaultextension=".txt",
            filetypes=[("Archivo de texto", "*.txt"), ("Todos los archivos", "*.*")],
            initialfile=f"mm1_resumen_{int(time.time())}.txt",
        )
        if not ruta:
            return
        try:
            with open(ruta, 'w', encoding='utf-8') as f:
                f.write("Resumen simulación M/M/1\n")
                for k, v in resumen.items():
                    if isinstance(v, tuple):
                        f.write(f"{k}: ({v[0]:.6g}, {v[1]:.6g})\n")
                    elif isinstance(v, float):
                        f.write(f"{k}: {v:.6g}\n")
                    else:
                        f.write(f"{k}: {v}\n")
            messagebox.showinfo("Éxito", f"Resumen exportado en:\n{ruta}")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo exportar: {e}")

    def exportar_mc_muestra(self):
        if not self.montecarlo_resultados:
            messagebox.showwarning("Atención", "Aún no hay resultados de Monte Carlo.")
            return
        resumen, wq, w = self.montecarlo_resultados
        ruta = filedialog.asksaveasfilename(
            title="Guardar muestra Monte Carlo (Wq y W)",
            defaultextension=".txt",
            filetypes=[("Archivo de texto", "*.txt"), ("Todos los archivos", "*.*")],
            initialfile=f"mm1_muestra_{int(time.time())}.txt",
        )
        if not ruta:
            return
        try:
            limite = min(len(w), 10000)
            with open(ruta, 'w', encoding='utf-8') as f:
                f.write("# i\tWq\tW\n")
                for i in range(limite):
                    f.write(f"{i+1}\t{wq[i]}\t{w[i]}\n")
                if len(w) > limite:
                    f.write(f"... (se truncó a {limite} filas)\n")
            messagebox.showinfo("Éxito", f"Muestra exportada en:\n{ruta}")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo exportar: {e}")

    def mostrar_acerca_de(self):
        messagebox.showinfo(
            "Acerca de",
            "Simulador y Pruebas de Ajuste (ES)\n"
            "- GUI con Tkinter (ttk)\n"
            "- Generador propio GLC (sin random del lenguaje)\n"
            "- Distribuciones: Bernoulli, Binomial, Poisson, Uniforme, Exponencial, Normal\n"
            "- Exportación a .txt\n"
            "- KS (continuas) y Chi² (discretas) con gráficos\n"
            "- **Monte Carlo M/M/1** con métricas e IC\n"
            "- Programación Orientada a Objetos\n"
        )

if __name__ == "__main__":
    app = Aplicacion()
    app.mainloop()
