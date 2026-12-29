import matplotlib.pyplot as plt
import numpy as np
kategorien = ['Korrekt erkannt', 'Falsch erkannt', 'Nicht erkannt']

llms = ['ChatGPT 5.2', 'Gemini 3', 'Synthetisch + Reale Daten', 'Qwen 3', 'Claude Sonnet 4.6', 'Grok', 'Mistral','Reale Daten', 'Synthetisch Daten']

daten = {
    'Korrekt klassifiziert': [71, 69.7, 68.1, 57.4, 56.9, 50.5, 50.5, 44.1, 12.2],
    'Falsch klassifiziert': [22.5, 21.3, 14.4, 23.9, 29.8, 41.5, 36.7, 34.6, 36.7],
    'Nicht klassifiziert': [6.5, 9, 17.5, 18.7, 13.3, 8, 12.8, 21.3, 51.1]
}

highlight_targets = ['Synthetisch + Reale Daten', 'Reale Daten', 'Synthetisch Daten']

x = np.arange(len(llms))  #Die Positionen der LLM-Gruppen
breite = 0.25  #Breite der einzelnen Balken

fig, ax = plt.subplots(figsize=(16.5, 8)) # 18,8

rects1 = ax.bar(x - breite, daten['Korrekt klassifiziert'], breite, label='Korrekt klassifiziert', color="#085ece")
rects2 = ax.bar(x, daten['Falsch klassifiziert'], breite, label='Falsch klassifiziert', color="#e49216")
rects3 = ax.bar(x + breite, daten['Nicht klassifiziert'], breite, label='Nicht klassifiziert', color="#818181")

ax.set_ylabel('Prozent (%)')
ax.set_title('Duplo-Benchmark mit 188 Duplo-Steinen: Erkennungsraten der LLMs im Vergleich zum Eigenen Modell')
ax.set_xticks(x)
ax.set_xticklabels(llms)
ax.set_ylim(0, 105)
ax.legend()

for label in ax.get_xticklabels():
    if label.get_text() in highlight_targets:
        label.set_fontweight('bold') # Fett drucken
        label.set_color("#000000")   # In auffälligem Rot markieren
        label.set_fontsize(11)       # Optional: Etwas größer machen

def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

plt.grid(axis='y', linestyle='--', alpha=0.7) 
plt.tight_layout()
plt.savefig('duplo_benchmark2.png', dpi=500)
plt.show()