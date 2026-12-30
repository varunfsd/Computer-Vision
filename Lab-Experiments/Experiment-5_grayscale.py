import cv2

# Read the input image
image = cv2.imread("input.jpg")

if image is None:
    print("Error: could not read input.jpg")
    raise SystemExit

# Convert the colour image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Save and display both versions
cv2.imwrite("Experiment-5_grayscale.jpg", gray)
cv2.imshow("Colour Image", image)
cv2.imshow("Grayscale Image", gray)

cv2.waitKey(0)
cv2.destroyAllWindows()
