"""
Simulation d'un régulateur PD initial puis P pour courant avec interface Tkinter
- Onglets (Notebook) : Contrôles, Simulation (tracé), Historique
- Permet de définir Kp (P), Kd initial (D), consigne, durée, période d'échantillonnage (par défaut 26 ms)
- Démarrer / Stopper / Réinitialiser la simulation
- Sauvegarder l'historique CSV
- Le régulateur commence en PD, puis passe automatiquement à P après un temps ou lorsque l'erreur est faible

Usage:
    python3 sim_regulation_courant.py

Dépendances : tkinter, matplotlib, numpy, pandas
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class CurrentRegulatorSimulator:
    def __init__(self, master):
        self.master = master
        master.title("Simulation de régulation courant PD->P")
        master.geometry('1000x700')

        # Variables de simulation
        self.R = tk.DoubleVar(value=1.0)
        self.L = tk.DoubleVar(value=0.5)
        self.Kp = tk.DoubleVar(value=5.0)   # P
        self.Kd = tk.DoubleVar(value=1.0)   # D initial
        self.i_ref = tk.DoubleVar(value=2.0)
        self.dt_ms = tk.IntVar(value=26)
        self.duration = tk.DoubleVar(value=5.0)
        self.u_max = tk.DoubleVar(value=12.0)
        self.noise_std = tk.DoubleVar(value=0.0)
        self.t_switch = tk.DoubleVar(value=1.0)  # temps de passage PD -> P
        self.error_thresh = tk.DoubleVar(value=0.05) # seuil erreur pour couper D

        # Etat interne
        self.running = False
        self.t = 0.0
        self.i = 0.0
        self.prev_error = 0.0

        # Données
        self.times = []
        self.currents = []
        self.controls = []

        # UI
        self.notebook = ttk.Notebook(master)
        self.notebook.pack(fill='both', expand=True)

        self._build_controls_tab()
        self._build_simulation_tab()
        self._build_history_tab()

        self._reset_simulation_data()
        self._draw_plot()

    def _build_controls_tab(self):
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text='Contrôles')

        left = ttk.Frame(frame, padding=10)
        left.pack(side='left', fill='y')
        right = ttk.Frame(frame, padding=10)
        right.pack(side='left', fill='both', expand=True)

        ttk.Label(left, text='Paramètres système', font=('Helvetica', 11, 'bold')).pack(anchor='w', pady=(0,5))
        ttk.Label(left, text='Résistance R (Ohm)').pack(anchor='w')
        ttk.Entry(left, textvariable=self.R).pack(anchor='w', pady=(0,5))
        ttk.Label(left, text='Inductance L (H)').pack(anchor='w')
        ttk.Entry(left, textvariable=self.L).pack(anchor='w', pady=(0,10))

        ttk.Label(left, text='Gains régulateur', font=('Helvetica', 11, 'bold')).pack(anchor='w', pady=(10,5))
        ttk.Label(left, text='Kp (P)').pack(anchor='w')
        ttk.Entry(left, textvariable=self.Kp).pack(anchor='w', pady=(0,5))
        ttk.Label(left, text='Kd initial (D)').pack(anchor='w')
        ttk.Entry(left, textvariable=self.Kd).pack(anchor='w', pady=(0,10))

        ttk.Label(left, text='Consigne i_ref (A)').pack(anchor='w')
        ttk.Entry(left, textvariable=self.i_ref).pack(anchor='w', pady=(0,5))
        ttk.Label(left, text='Saturation u_max (V)').pack(anchor='w')
        ttk.Entry(left, textvariable=self.u_max).pack(anchor='w', pady=(0,10))

        ttk.Label(left, text='Simulation', font=('Helvetica', 11, 'bold')).pack(anchor='w', pady=(10,5))
        ttk.Label(left, text='Période d\'échantillonnage (ms)').pack(anchor='w')
        ttk.Entry(left, textvariable=self.dt_ms).pack(anchor='w', pady=(0,5))
        ttk.Label(left, text='Durée (s)').pack(anchor='w')
        ttk.Entry(left, textvariable=self.duration).pack(anchor='w', pady=(0,5))
        ttk.Label(left, text='Bruit capteur (std dev)').pack(anchor='w')
        ttk.Entry(left, textvariable=self.noise_std).pack(anchor='w', pady=(0,10))

        ttk.Label(left, text='Stratégie PD->P', font=('Helvetica', 11, 'bold')).pack(anchor='w', pady=(10,5))
        ttk.Label(left, text='Temps PD actif (s)').pack(anchor='w')
        ttk.Entry(left, textvariable=self.t_switch).pack(anchor='w', pady=(0,5))
        ttk.Label(left, text='Seuil erreur pour désactiver D').pack(anchor='w')
        ttk.Entry(left, textvariable=self.error_thresh).pack(anchor='w', pady=(0,10))

        btn_frame = ttk.Frame(left)
        btn_frame.pack(anchor='w', pady=(20,0))
        self.btn_start = ttk.Button(btn_frame, text='Démarrer', command=self.start)
        self.btn_start.grid(row=0, column=0, padx=5)
        self.btn_stop = ttk.Button(btn_frame, text='Stopper', command=self.stop, state='disabled')
        self.btn_stop.grid(row=0, column=1, padx=5)
        self.btn_reset = ttk.Button(btn_frame, text='Réinitialiser', command=self.reset_simulation)
        self.btn_reset.grid(row=0, column=2, padx=5)

        ttk.Label(right, text='Instructions', font=('Helvetica', 12, 'bold')).pack(anchor='nw')
        instr = ("Le régulateur commence en PD puis passe automatiquement en P après le temps défini ou lorsque l'erreur devient faible.")
        ttk.Label(right, text=instr, justify='left').pack(anchor='nw', pady=(5,10))

    def _build_simulation_tab(self):
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text='Simulation')

        self.fig = Figure(figsize=(8,5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel('Temps (s)')
        self.ax.set_ylabel('Courant (A)')
        self.ax.grid(True)

        canvas = FigureCanvasTkAgg(self.fig, master=frame)
        canvas.get_tk_widget().pack(fill='both', expand=True)
        self.canvas = canvas

    def _build_history_tab(self):
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text='Historique')
        ttk.Button(frame, text='Enregistrer CSV', command=self._save_csv).pack(pady=10)
        self.history_text = tk.Text(frame, height=20)
        self.history_text.pack(fill='both', expand=True, padx=10, pady=10)

    def _reset_simulation_data(self):
        self.t = 0.0
        self.i = 0.0
        self.prev_error = 0.0
        self.times = [0.0]
        self.currents = [self.i]
        self.controls = [0.0]

    def reset_simulation(self):
        if self.running:
            messagebox.showwarning('Attention', 'Arrêtez la simulation avant de réinitialiser.')
            return
        self._reset_simulation_data()
        self._draw_plot()
        self._update_history_text()

    def start(self):
        if self.running:
            return
        self.running = True
        self.btn_start.config(state='disabled')
        self.btn_stop.config(state='normal')
        self._step_simulation()

    def stop(self):
        if not self.running:
            return
        self.running = False
        self.btn_start.config(state='normal')
        self.btn_stop.config(state='disabled')
        if hasattr(self, '_loop_after_id') and self._loop_after_id:
            self.master.after_cancel(self._loop_after_id)

    def _step_simulation(self):
        dt = self.dt_ms.get() / 1000.0
        t_end = self.duration.get()
        if not self.running:
            return

        error = self.i_ref.get() - self.i
        derivative = (error - self.prev_error) / dt if dt > 0 else 0.0

        # Activation du terme D selon temps ou erreur
        if self.t < self.t_switch.get() and abs(error) > self.error_thresh.get():
            Kd_effectif = self.Kd.get()
        else:
            Kd_effectif = 0.0

        u = self.Kp.get() * error + Kd_effectif * derivative

        umax = self.u_max.get()
        u = max(min(u, umax), -umax)

        R = self.R.get()
        L = self.L.get()
        di = (u - R * self.i) / L
        self.i += di * dt

        noisy_i = self.i + np.random.normal(scale=self.noise_std.get())

        self.t += dt
        self.times.append(self.t)
        self.currents.append(noisy_i)
        self.controls.append(u)
        self.prev_error = error

        self._draw_plot()
        self._update_history_text()

        if self.t < t_end:
            self._loop_after_id = self.master.after(self.dt_ms.get(), self._step_simulation)
        else:
            self.stop()

    def _draw_plot(self):
        self.ax.cla()
        self.ax.grid(True)
        self.ax.set_xlabel('Temps (s)')
        self.ax.set_ylabel('Courant (A)')
        self.ax.plot(self.times, self.currents, label='Courant (A)')
        self.ax.plot(self.times, [self.i_ref.get()]*len(self.times), '--', label='Consigne')
        self.ax.legend()
        self.canvas.draw()

    def _update_history_text(self):
        self.history_text.delete('1.0', tk.END)
        lines = ['t(s), i(A), u(V)']
        for t, i, u in zip(self.times, self.currents, self.controls):
            lines.append(f"{t:.4f}, {i:.6f}, {u:.6f}")
        self.history_text.insert(tk.END, '\n'.join(lines))

    def _save_csv(self):
        if len(self.times) == 0:
            messagebox.showinfo('Info', 'Pas de données à sauvegarder')
            return
        df = pd.DataFrame({'t': self.times, 'i': self.currents, 'u': self.controls})
        path = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV files','*.csv')])
        if not path:
            return
        df.to_csv(path, index=False)
        messagebox.showinfo('Enregistré', f'Données sauvegardées: {path}')

if __name__ == '__main__':
    root = tk.Tk()
    app = CurrentRegulatorSimulator(root)
    root.mainloop()
