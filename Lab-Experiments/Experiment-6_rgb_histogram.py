import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the input image
image = cv2.imread("input.jpg")

if image is None:
    print("Error: could not read input.jpg")
    raise SystemExit

# OpenCV stores channels in Blue, Green, Red order
blue, green, red = cv2.split(image)
zero = np.zeros_like(blue)

# Name, channel data, coloured image (BGR) and plot colour
channels = [
    ("Red", red, cv2.merge([zero, zero, red]), "red"),
    ("Green", green, cv2.merge([zero, green, zero]), "green"),
    ("Blue", blue, cv2.merge([blue, zero, zero]), "blue"),
]

plt.figure(figsize=(12, 7))

for i, (name, channel, coloured, colour) in enumerate(channels):
    cv2.imwrite(f"Experiment-6_{name.lower()}.jpg", coloured)

    # Top row: channel image
    plt.subplot(2, 3, i + 1)
    plt.imshow(cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB))
    plt.title(f"{name} Channel")
    plt.axis("off")

    # Bottom row: histogram
    histogram = cv2.calcHist([channel], [0], None, [256], [0, 256])
    plt.subplot(2, 3, i + 4)
    plt.plot(histogram, color=colour)
    plt.title(f"{name} Histogram")
    plt.xlabel("Pixel value")
    plt.ylabel("Number of pixels")
    plt.xlim(0, 255)

plt.tight_layout()
plt.savefig("Experiment-6_histogram.jpg")
plt.show()
