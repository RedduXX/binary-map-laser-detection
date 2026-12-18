import numpy as np
import cv2 as cv

def recognize(frame,kernel):
    resultingPattern = np.zeros((kernel,kernel))
    for y in range(0,kernel):
        for x in range(0,kernel):
            resultingPattern[y,x] = np.sum(frame[y*int((frame[y].size)/kernel):((y+1)*int((frame[y].size)/kernel)-1),x*int((frame[x].size)/kernel):((x+1)*int((frame[x].size)/kernel)-1)])
            resultingPattern[y,x] /= int(frame[y*int((frame[y].size)/kernel):((y+1)*int((frame[y].size)/kernel)-1),x*int((frame[x].size)/kernel):((x+1)*int((frame[x].size)/kernel)-1)].size)

            if(resultingPattern[y,x]>=0.5*255):
                resultingPattern[y,x]=1
            else:
                resultingPattern[y,x]=0

    return resultingPattern

def find(pattern, table):
    result = 0
    for y in range(0,table[0].size-pattern[0].size+1):
        for x in range(0,table[0].size-pattern[0].size+1):
            if(np.array_equal(table[y:y+3,x:x+3],pattern)):
                return np.array([x+1,y+1])
            
    return result
