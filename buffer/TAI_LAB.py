

import numpy as np
import cv2


im = cv2.imread("Images/BoatsColor.bmp")
assert im is not None, "You dummy!"

cv2.imshow("Color Image", im)
cv2.waitKey(0)
