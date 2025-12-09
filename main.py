import cv2
import numpy as np
import requests
import matplotlib.pyplot as plt

# Pobranie obrazu
url = "https://i.gremicdn.pl/image/free/372f563cb2330eb70d3a01aca0a3ebfe/?t=crop:1600:992:nowe:0:77,resize:fill:948:593,enlarge:1"
data = requests.get(url).content
img_array = np.asarray(bytearray(data), dtype=np.uint8)
img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

# RGB histogram
plt.figure(figsize=(10,5))
colors = ("r", "g", "b")
for i, c in enumerate(colors):
    hist = cv2.calcHist([img], [i], None, [256], [0,256])
    plt.plot(hist, color=c)
plt.title("Histogram RGB")
plt.xlabel("Wartość")
plt.ylabel("Liczba pikseli")
plt.show()

# Histogram jasności
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
plt.figure(figsize=(10,5))
plt.hist(gray.ravel(), 256, range=(0,256))
plt.title("Histogram jasności")
plt.xlabel("Jasność")
plt.ylabel("Liczba pikseli")
plt.show()

# Analiza jakości histogramu
hist = cv2.calcHist([gray], [0], None, [256], [0,256]).flatten()
total = hist.sum()

black = hist[0:5].sum() / total * 100
white = hist[251:256].sum() / total * 100

threshold = total * 0.001
left = next(i for i,v in enumerate(hist) if v > threshold)
right = next(i for i in range(255,-1,-1) if hist[i] > threshold)
width = right - left

mean_val = np.sum(np.arange(256) * hist) / total

print("\n--- Podstawowe dane ---")
print(f"Procent bardzo ciemnych pikseli: {black:.2f}%")
print(f"Procent bardzo jasnych pikseli: {white:.2f}%")
print(f"Szerokość histogramu: {width}")
print(f"Średnia jasność: {mean_val:.2f}")

print("\n--- Ocena ekspozycji ---")

if black > 10:
    print("Zdjęcie wyraźnie niedoświetlone.")
elif white > 10:
    print("Zdjęcie wyraźnie prześwietlone.")
elif width < 80:
    print("Obraz ma niski kontrast.")
elif mean_val < 80:
    print("Zdjęcie ogólnie zbyt ciemne.")
elif mean_val > 170:
    print("Zdjęcie ogólnie zbyt jasne.")
else:
    print("Histogram wskazuje poprawną ekspozycję.")