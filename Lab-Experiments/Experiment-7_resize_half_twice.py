import cv2

# Read the input image
image = cv2.imread("input.jpg")

if image is None:
    print("Error: could not read input.jpg")
    raise SystemExit

# Resize to half and twice the original dimensions
half = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
double = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

print("Original size:", image.shape[1], "x", image.shape[0])
print("Half size    :", half.shape[1], "x", half.shape[0])
print("Twice size   :", double.shape[1], "x", double.shape[0])

# Save and display the results
cv2.imwrite("Experiment-7_half.jpg", half)
cv2.imwrite("Experiment-7_twice.jpg", double)
cv2.imshow("Original Image", image)
cv2.imshow("Half Size", half)
cv2.imshow("Twice Size", double)

cv2.waitKey(0)
cv2.destroyAllWindows()
