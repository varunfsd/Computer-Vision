import cv2

# Read the input image
image = cv2.imread("input.jpg")

if image is None:
    print("Error: could not read input.jpg")
    raise SystemExit

# Drag a rectangle with the mouse, then press Enter or Space
x, y, w, h = cv2.selectROI("Select ROI", image)
cv2.destroyAllWindows()

if w == 0 or h == 0:
    print("No region selected")
    raise SystemExit

# Copy the selected region
roi = image[y:y+h, x:x+w].copy()

# Get the paste location from a mouse click
position = []


def get_position(event, mx, my, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        position.append((mx, my))


cv2.imshow("Click where to paste", image)
cv2.setMouseCallback("Click where to paste", get_position)

while not position:
    if cv2.waitKey(20) == 27:  # Esc to quit
        raise SystemExit

cv2.destroyAllWindows()

# Keep the pasted region inside the image
height, width = image.shape[:2]
new_x = min(position[0][0], width - w)
new_y = min(position[0][1], height - h)

# Paste the region at the new location
result = image.copy()
result[new_y:new_y+h, new_x:new_x+w] = roi

# Save and display the results
cv2.imwrite("selected_roi.jpg", roi)
cv2.imwrite("roi_pasted.jpg", result)

cv2.imshow("Original Image", image)
cv2.imshow("Selected ROI", roi)
cv2.imshow("Result", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
