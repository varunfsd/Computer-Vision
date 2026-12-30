import cv2

# Read the input image
image = cv2.imread("input.jpg")

if image is None:
    print("Error: could not read input.jpg")
    raise SystemExit

# Enlarge the image 2 times
scale = 2

methods = [
    ("Nearest Neighbour", cv2.INTER_NEAREST, "resized_nearest.jpg"),
    ("Bilinear", cv2.INTER_LINEAR, "resized_bilinear.jpg"),
    ("Bicubic", cv2.INTER_CUBIC, "resized_bicubic.jpg"),
]

print("Original size:", image.shape[1], "x", image.shape[0])
cv2.imshow("Original Image", image)

for name, method, filename in methods:
    start = cv2.getTickCount()
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=method)
    time_ms = (cv2.getTickCount() - start) / cv2.getTickFrequency() * 1000

    print(f"{name}: {resized.shape[1]} x {resized.shape[0]}, time = {time_ms:.3f} ms")

    cv2.imwrite(filename, resized)
    cv2.imshow(name, resized)

cv2.waitKey(0)
cv2.destroyAllWindows()
