import cv2

# Read the input image
image = cv2.imread("input.jpg")

if image is None:
    print("Error: could not read input.jpg")
    raise SystemExit

# Rotate the image by 180 degrees
rotated = cv2.rotate(image, cv2.ROTATE_180)

# Verify the output dimensions
print("Original dimensions:", image.shape[1], "x", image.shape[0])
print("Rotated dimensions :", rotated.shape[1], "x", rotated.shape[0])

if image.shape == rotated.shape:
    print("Verified: the dimensions are the same")
else:
    print("The dimensions are different")

# Save and display the results
cv2.imwrite("Experiment-8_rotated_180.jpg", rotated)
cv2.imshow("Original Image", image)
cv2.imshow("Rotated 180", rotated)

cv2.waitKey(0)
cv2.destroyAllWindows()
