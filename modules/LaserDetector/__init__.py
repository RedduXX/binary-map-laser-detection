import numpy as np
import cv2 as cv

def detect(frame,IMAGE_SIZE,debug=False):

	s_min = 20
	s_max = 128
	v_min = 150
	v_max = 255
	HSV_MIN = [0,s_min,v_min]
	HSV_MAX = [5,s_max,v_max]
	HSV_MIN2 = [155,s_min,v_min]
	HSV_MAX2 = [180,s_max,v_max]

	img_hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
	mask1 = cv.inRange(img_hsv, (HSV_MIN[0],HSV_MIN[1],HSV_MIN[2]), (HSV_MAX[0],HSV_MAX[1],HSV_MAX[2]))
	mask2 = cv.inRange(img_hsv, (HSV_MIN2[0],HSV_MIN2[1],HSV_MIN2[2]), (HSV_MAX2[0],HSV_MAX2[1],HSV_MAX2[2]))

	mask = cv.bitwise_or(mask1, mask2)
	cropped = cv.bitwise_and(frame, frame, mask=mask)

	contours = cv.findContours(mask.copy(),cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)[-2]

	if len(contours) > 0:
		red_area = max(contours, key=cv.contourArea)
		x, y, w, h = cv.boundingRect(red_area)    
		if debug==True:
			print(x+int(w/2)-int(IMAGE_SIZE/2),y+int(h/2)-int(IMAGE_SIZE/2))
	else:
		return 0
	if y+int(h/2)-int(IMAGE_SIZE/2)>0 and  x+int(w/2)-int(IMAGE_SIZE/2)>0:
		crop_img = frame[y+int(h/2)-int(IMAGE_SIZE/2):y+int(h/2)+int(IMAGE_SIZE/2), x+int(w/2)-int(IMAGE_SIZE/2):x+int(w/2)+int(IMAGE_SIZE/2)]
	else:
		if  x+int(w/2)-int(IMAGE_SIZE/2)>0:
			crop_img = frame[0:IMAGE_SIZE, x+int(w/2)-int(IMAGE_SIZE/2):x+int(w/2)+int(IMAGE_SIZE/2)]
		else:
			if y+int(h/2)-int(IMAGE_SIZE/2)>0:
				crop_img = frame[y+int(h/2)-int(IMAGE_SIZE/2):y+int(h/2)+int(IMAGE_SIZE/2), 0:IMAGE_SIZE]
			else:
				crop_img = frame[0:IMAGE_SIZE, 0:IMAGE_SIZE]
	return crop_img