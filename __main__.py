import numpy as np
import cv2 as cv
import keyboard
import scipy.misc
import imutils
from modules import LaserDetector
from modules import PatternRecognizer
from modules import Visualizer

table_1 = np.load("tables/220203133653_3_3_6_6_matryca_oryginal_v03_2D_0.npy")
table_2 = np.load("tables/220206144911_3_3_10_10_1_1_e03_matr_orygi_v05_2D_9.npy")

baseTable = np.array(table_2,np.uint8)

cap = cv.VideoCapture(0)
samplePattern = np.array(
    [[0,1,0],
    [0,0,1],
    [1,1,1]]
    ,np.uint8)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    cv.imshow('base',frame)
    gray = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    gray2 = cv.inRange(gray, 120, 255)
    cv.imshow('gray2',gray2)
    
    
    laser = LaserDetector.detect(frame,33)
    
    if isinstance(laser,np.ndarray):
        laserBW = cv.inRange(cv.cvtColor(laser,cv.COLOR_BGR2GRAY),120,255)
        laserPattern = PatternRecognizer.recognize(laserBW,3)
        

        laserVisual = imutils.resize(laserPattern,128,128)

        cv.imshow("Laser frame",laserBW)
        cv.moveWindow("Laser frame",200,20)
        cv.imshow('Detected pattern',laserVisual)

        vTable = PatternRecognizer.find(~laserPattern.astype(bool),table_2)
        print(vTable)

        samplePattern = np.array(table_2,np.uint8)*255
        samplePattern = cv.cvtColor(baseTable,cv.COLOR_GRAY2BGR)*255
        if(type(vTable)!=int):
            samplePattern[vTable[1],vTable[0]] = np.array([255,255,0])
        pattern = imutils.resize(~samplePattern,256,256)
        cv.imshow('pattern',pattern)

    if cv.waitKey(1) == ord('q'):
        break

cap.release()
cv.destroyAllWindows()