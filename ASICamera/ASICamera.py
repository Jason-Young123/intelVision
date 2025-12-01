import cv2
import numpy as np 
import ctypes
from ctypes import c_ubyte
from ASICamera.ASICameraType import *
ASI_GAIN = 0
ASI_EXPOSURE = 1
ASI_GAMA = 2
ASI_WB_R = 3
ASI_WB_B = 4
ASI_BANDWIDTHOVERLOAD = 6
ASI_FLIP = 9
ASI_AUTO_MAX_GAIN = 10
ASI_AUTO_MAX_EXP = 11
ASI_AUTO_MAX_BRIGHTNESS = 12 # 自动调节时的目标亮度
ASI_HARDWARE_BIN = 13 # 硬件合并
ASI_HIGH_SPEED_MODE = 14 # 高速模式
ASI_TRUE = 1
ASI_FALSE = 0
ASI_IMG_RGB24 = 1  
ASI_IMG_RAW8 = 0

def binning(image,bin_num):

    h,w,c = image.shape
    output = np.zeros((h // bin_num, w // bin_num ,c),np.uint16)
    for i  in range(bin_num):
        for j in range(bin_num):
            output += image[i::bin_num,j::bin_num,:]

    output = output / np.power(bin_num,2)
    output = output.astype(np.uint8)
    return output

def brighten(image,target = 100.):

    image = image.astype(np.float32)
    image = image / (np.mean(image,axis=(0,1)) + 0.5) * target
    image = image.clip(0,255).astype(np.uint8)
    return image



class ASICapture:

    def __init__(self,width=3840,height=2160,bin_num=1,cam_id=0,lib_path='./libASICamera2.so') -> None:
       
        self.width = width
        self.height = height
        self.bin_num = bin_num
        self.cam_id = cam_id
        self.asi_lib = cdll.LoadLibrary(lib_path)

    def open(self,exp=40):
        
        # dll= windll.LoadLibrary('./lib/x64/ASICamera2.dll')
        asi_lib = self.asi_lib
        cam_id  = self.cam_id
        num = asi_lib.ASIGetNumOfConnectedCameras()
        width = self.width
        height = self.height
        bin_num = self.bin_num
        print(num)
        if num==0:
            print('No ASI Camera Connected!')
            return
        ASICameraInfo = ASI_CAMERA_INFO()
        print(ASICameraInfo)
        for i in range(0,num):
            asi_lib.ASIGetCameraProperty(byref(ASICameraInfo),i)
            print(ASICameraInfo.Name,ASICameraInfo.CameraID,\
                ASICameraInfo.MaxHeight,ASICameraInfo.MaxWidth)
        ret = asi_lib.ASIOpenCamera(cam_id)
        #  print('ret:', ret)
        if ret:
            return ret
        ret = asi_lib.ASIInitCamera(cam_id)
        #  print('ret:', ret)

        #  asi_lib.ASISetROIFormat(cam_id,width,height,bin,ASI_IMG_RAW8)#ASI_IMG_RGB24:1  ASI_IMG_RAW8:0
        #  asi_lib.ASISetROIFormat(cam_id,width,height,bin_num,ASI_IMG_RAW8)#ASI_IMG_RGB24:1  ASI_IMG_RAW8:0
        asi_lib.ASISetROIFormat(cam_id,width,height,bin_num,ASI_IMG_RGB24)#ASI_IMG_RGB24:1  ASI_IMG_RAW8:0
        # ASISetControlValue(相机ID，控制类型，值，是否自动调节)
        
        asi_lib.ASISetControlValue(cam_id,ASI_WB_R,100,ASI_TRUE)#ASI_WB_R
        asi_lib.ASISetControlValue(cam_id,ASI_WB_B,100,ASI_TRUE)#ASI_WB_B
        # asi_lib.ASISetControlValue(cam_id,ASI_GAMA,50,ASI_TRUE)#ASI_GAMMA
        asi_lib.ASISetControlValue(cam_id,ASI_GAIN,100,ASI_TRUE)#ASI_GAIN
        if exp==0:
            asi_lib.ASISetControlValue(cam_id,ASI_EXPOSURE,20*1000,ASI_TRUE)#ASI_EXPOSURE
        else:
            asi_lib.ASISetControlValue(cam_id,ASI_EXPOSURE,exp*1000,ASI_FALSE)#ASI_EXPOSURE
        asi_lib.ASISetControlValue(cam_id,ASI_AUTO_MAX_GAIN,570,ASI_FALSE)#ASI_AUTO_GAIN_MAX
        asi_lib.ASISetControlValue(cam_id,ASI_AUTO_MAX_EXP,40,ASI_FALSE)#ASI_AUTO_EXP_MAX
        asi_lib.ASIStartVideoCapture(cam_id)

    def close(self):
        asi_lib = self.asi_lib
        asi_lib.ASICloseCamera(self.cam_id)

    def read(self):

        width = self.width
        height = self.height
        asi_lib = self.asi_lib
        #  asi_lib= cdll.LoadLibrary(lib_path)
        asi_lib.ASIGetVideoData.argtypes = [ctypes.c_int,np.ctypeslib.ndpointer(c_ubyte), ctypes.c_long,  ctypes.c_int]
        asi_lib.ASIGetVideoData.restype = None

        img = np.zeros((height,width,3),dtype=np.uint8)
        img_size = img.size

        ret = asi_lib.ASIGetVideoData(self.cam_id,img,c_long(img_size),60)
        ret = 1 if not ret else 0
        img = binning(img,3)
        # img = brighten(img)
        return ret,img

if __name__ == '__main__':
    max_height = 2160
    max_width = 3840
    bin_num = 4
    width = max_width // bin_num
    height = max_height // bin_num
    cap = ASICapture(width=width,height=height,bin_num=bin_num,lib_path='./libASICamera2.so')
    cap.open(exp=50)
    #  dll= cdll.LoadLibrary('./ASICamera2.dll')
    while True:
        img = cap.read()
        img = binning(img,3)
        img = brighten(img)
        #  img = binning(img,3)
        cv2.imshow('img',img)
        #  print('11111111111')
        key = cv2.waitKey(1)
        if key == ord('q'):
            break
    cv2.destroyAllWindows()
    cap.close()
