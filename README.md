# Xenon TPC Pulse Classification

End-to-end: **simula → visualizza → feature → modelli → risultati** per distinguere impulsi **S1**, **S2** e **SE** in una TPC a xenon.

## Struttura
xenon-tpc-classification/
├─ data/      # waves.npy, labels.npy, features.csv (generati)
├─ figs/      # figure salvate
├─ models/    # modelli .joblib
├─ reports/   # report.txt metriche
├─ notebooks/ # Jupyter che presenti
├─ src/
│  ├─ simulation.py  # generatori + “hard mode” (rumore/artefatti/pile-up)
│  ├─ features.py    # feature interpretabili (NumPy puro)
│  └─ models.py      # utility training/eval/salvataggi
├─ requirements.txt
└─ .gitignore