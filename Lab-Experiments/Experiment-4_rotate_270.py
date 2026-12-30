import cv2

# Read the input image
image = cv2.imread("input.jpg")

if image is None:
    print("Error: could not read input.jpg")
    raise SystemExit

# 270 degrees clockwise is the same as 90 degrees counterclockwise
rotated = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

# Save the rotated output
cv2.imwrite("rotated_270_clockwise.jpg", rotated)

# Display the original and rotated images
cv2.imshow("Original Image", image)
cv2.imshow("Rotated 270 Clockwise", rotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
