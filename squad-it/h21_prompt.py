"""OS4IA-S02 H21: prompt dei due modelli (un solo messaggio dell'utente, senza messaggio di sistema)."""
MODELLO = ("Leggi il testo e rispondi alla domanda. Rispondi solo con le parole esatte del testo che contengono la risposta, "
           "senza aggiungere altro.\n\nTesto:\n{contesto}\n\nDomanda: {domanda}")
def costruisci(v):
    return MODELLO.format(contesto=v["contesto"], domanda=v["domanda"])
