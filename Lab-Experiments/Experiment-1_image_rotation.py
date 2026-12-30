import cv2

# Read the input image
image = cv2.imread("input.jpg")

if image is None:
    print("Error: could not read input.jpg")
    raise SystemExit

# Rotate the image (90 and 270 degrees are measured clockwise)
rotated_90 = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
rotated_180 = cv2.rotate(image, cv2.ROTATE_180)
rotated_270 = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

# Save each result
cv2.imwrite("rotated_90.jpg", rotated_90)
cv2.imwrite("rotated_180.jpg", rotated_180)
cv2.imwrite("rotated_270.jpg", rotated_270)

# Display the original image and each result
cv2.imshow("Original Image", image)
cv2.imshow("Rotated 90", rotated_90)
cv2.imshow("Rotated 180", rotated_180)
cv2.imshow("Rotated 270", rotated_270)

# Wait for a key press, then close all windows
cv2.waitKey(0)
cv2.destroyAllWindows()
