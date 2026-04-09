import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0.0, 0.15, 10)
y = np.arange(len(x))

print(x)

fig, ax = plt.subplots()
ax.plot(x, y, marker='o')
ax.set_xlim(0.0, 0.15)
ax.set_xticks([0.00, 0.03, 0.06, 0.09, 0.12, 0.15])
plt.show()