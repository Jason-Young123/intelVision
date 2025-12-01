# -*- coding: utf-8 -*-
"""
Created on Thu May 16 21:07:03 2024

@author: LENOVO
"""

import os
import csv
import pickle
import cv2
import numpy as np
from functools import partial
import time
from datetime import datetime
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.dates as mdates
from matplotlib.animation import FuncAnimation
import copy
import threading
import tkinter as tk
from tkinter import scrolledtext, Text, Scrollbar, ttk
from tkinter import filedialog 
import sys
import threading
from PIL import Image, ImageTk
from queue import Queue
from obspy.signal.detrend import polynomial
from scipy import signal
import dlib
import openvino as ov

from ASICamera import ASICamera

from utils.hr_calc import hr_cal

import warnings  
  
# 忽略所有警告  
warnings.filterwarnings("ignore")  
  
# 这里是你的代码，它将不再显示任何警告  
# ...


"""全局变量定义"""

MAX_FRAMES = 150

queue_frame = Queue(maxsize = MAX_FRAMES)
queue_time = Queue(maxsize = MAX_FRAMES)
lst_hr = []
lst_timestamp = []

hr = None
attn_raw = None
wave = None
current_frame_clip = None
current_frame = None
fps = None
hr_train = None
on_going = False
new_wave = False
face_detect = False
local_flag = False
local_file = None
flag_redirect = True
mymatrix = 0

camid = '/dev/mycam'
cap1 = cv2.VideoCapture(0)       #参数0为笔记本自带摄像头
#cap1 = ASICamera.ASICapture(width=960,height=540,bin_num=4,lib_path='./ASICamera/libASICamera2.so')
# cap1.open(exp=50)
 
#cap1 = cv2.VideoCapture(0)
cap1.set(cv2.CAP_PROP_FRAME_WIDTH, 320)  
cap1.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
cap2 = None
correction = 0
first_time = True
second_time = False

mydetector = dlib.get_frontal_face_detector()
mypredictor = dlib.shape_predictor('./shape_predictor_81_face_landmarks.dat')   

core=ov.Core()
xml="./onnxtoov/BYHE_best_GPU0_Ori.xml"
model=core.read_model(xml)
#print(model.inputs)
compiled_model=core.compile_model(model,'CPU')
#input_layer = compiled_model.input(0)
output_layer = compiled_model.output(0)




def brighten_linar(img : np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    ratio = 0.35 * img.max()
    img = img / np.mean(img) * ratio
    #  img = img.clip(0,1)
    return img



def gauss_denoising(img, kernel_size = (5,5)):  
    # 定义高斯核的大小（必须是奇数）和标准差X  
    sigmaX = 0  # 如果 sigmaX 为 0，则根据核函数大小进行计算  
  
    # 使用高斯模糊（即高斯去噪）  
    denoised_img = cv2.GaussianBlur(img, kernel_size, sigmaX)  

    return denoised_img
  


def gamma_correction(image, gamma=1.0):  
    # 确保gamma是正数  
    gamma = max(0.1, gamma)  
    #table = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")  
  
    # 应用查找表进行gamma矫正  
    return ((image.astype('float32')/255.)**gamma * 255).astype('uint8')


def gamma_correction_flexible(img, mean):
    #mean = np.mean(img)
    if mean <= 65:
        gamma = 0.3
    elif mean >= 120:
        gamma = 1
    else:
        gamma = (1 - 0.3) / (120 - 65) * mean + 0.3 - 65 * 0.7/(120-65)
    
    return gamma_correction(img, gamma)


def enhance_saturation(image, factor):
    #image = image.astype('float32')
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    
    saturation = hsv_image[:,:,1]
    
    enhanced_saturation = np.clip(saturation * factor, 0, 255).astype(np.uint8)
    
    hsv_image[:,:,1] = enhanced_saturation
    
    enhanced_image = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2RGB)
    
    return enhanced_image


def local_contrast_enhancement_clahe(img,clipLimit = 2, GridSize=10):
    hsv_img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    
    gray_img = hsv_img[:,:,2]
    
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=(GridSize,GridSize))
    
    enhanced_gray_img = clahe.apply(gray_img.astype(np.uint8))
    
    enhanced_hsv_img = hsv_img.copy()
    enhanced_hsv_img[:,:,2] = enhanced_gray_img
    
    enhanced_rgb_img = cv2.cvtColor(enhanced_hsv_img, cv2.COLOR_HSV2RGB)
    
    return enhanced_rgb_img



def enhance_contrast(img, factor = 1):   
    img = img.astype('float32') / 255.0
    img_out = np.clip((img - 0.5) * factor, -0.5, 0.5) + 0.5
    img_out = (img_out * 255).astype('uint8')
    
    return img_out


def enhance_contrast_flexible(img, mean):
    #mean = np.mean(img_raw)
    if mean <= 65:
        factor = 2
    elif mean >= 95:
        factor = 1
    else:
        factor = (1 - 2)/(95 - 65) * mean + 1 - 95*(-1)/(95 - 65)
    
    #return enhance_contrast(img, 3)
    #print(factor)
    return enhance_contrast(img, factor)



def preprocess_module(img_raw):
    t_0 = time.time()
    mean_raw = np.mean(img_raw)
    global correction
    if mean_raw < 40:
        correction = 5
    t_1 = time.time()
    #img_enhanced0 = gauss_denoising(img_raw, kernel_size=(5,5))
    #cv2.imshow('img_enhanced0', img_enhanced0)
    t_2 = time.time()
    #img_enhanced1 = gamma_correction(img_enhanced0, gamma=0.7)  
    img_enhanced1 = gamma_correction_flexible(img_raw, mean_raw)
    #cv2.imshow('img_enhanced1', img_enhanced1)
    t_3 = time.time()
    img_enhanced2 = enhance_saturation(img_enhanced1, 1.3)
    #cv2.imshow('img_enhanced2', img_enhanced2)
    #t_4 = time.time()
    #img_enhanced3 = enhance_contrast(img_enhanced2, 1.8)
    #img_enhanced3 = enhance_contrast_flexible(img_enhanced2, mean_raw)
    #cv2.imshow('img_enhanced3', img_enhanced3)
    #t_5 = time.time()

    #print('p1:', t_1 - t_0)
    #print('p2:', t_3 - t_2)
    #print('p3:', t_3 - t_2)
    #print('p4:', t_5 - t_4)

    return img_enhanced2




def matrix_process(mat):
    a, b = mat.shape
    mat_ret = np.zeros((a, a))
    for i in range(a):
        tmp_mat = mat[0:a-i, i:a]
        mat_ret[:,i] = np.trace(tmp_mat)/(a - i)


    return mat_ret


def Locate_Face(img):
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = mydetector(img_gray)
    """检测出的人脸数量"""
    if len(faces) == 1:
        face = faces[0]
        landmarks = [[p.x, p.y] for p in mypredictor(img, face).parts()]
    
        landmarks = np.array(landmarks)
        right = np.max(landmarks[:,0])
        left = np.min(landmarks[:,0])
        bottom = np.max(landmarks[:,1])
        top = np.min(landmarks[:,1])
        
        """此后必须返回一个正方形区域"""
        if(bottom - top > right - left):
            left = (right + left) // 2 - (bottom - top) // 2
            right = (right + left) // 2 + (bottom - top) // 2
        else:
            top = (top + bottom) // 2 - (right - left) // 2
            bottom = (top + bottom) // 2 + (right - left) // 2

        if left <= 0 or left >= img.shape[1] or right <= 0 or right >= img.shape[1] or\
            top <= 0 or top >= img.shape[0] or bottom <= 0 or bottom >= img.shape[0]:
            return None,None,None,None
        
        return top,bottom,left,right
    
    else:
        return None,None,None,None
   



def turn_map_into_waves(matin):
    mattmp = matin[0,:,:]
    length = mattmp.shape[0]
    result_list = []

    for i in range(length):
        tmp = mattmp[0:length-i, i:length].trace() / (length - i)
        result_list.append(tmp)

    result = np.array(result_list)
    result = result[np.newaxis, :]
    return result



           
def Thread_Sample():
    #死循环，动态显示
    flag = 0
    global on_going
    while on_going:
        if queue_frame.qsize() < MAX_FRAMES - 5: 
            pass
        
        #队列满了
        if queue_frame.full() or queue_time.full():
            
            global current_frame_clip
            current_frame_clip = queue_frame.get_nowait()
            queue_time.get_nowait()
    
        
        global current_frame, local_flag, cap2
        if local_flag:
            ret, frame = cap2.read()
        else:
            ret, frame = cap1.read()
        current_frame = frame

        
        if ret is not None and frame is not None:
            #dlib定位人脸
            t,b,l,r = Locate_Face(frame)
            global face_detect
            face_detect = t is not None and b is not None and l is not None and r is not None
            if t is None or b is None or l is None or r is None:
                if flag == 0:
                    sys.stderr.flush()
                    print('Face Detection Failure! Data will be RESET!', file = sys.stderr)
                    flag = 1
                queue_frame.queue.clear()
                queue_time.queue.clear()
                continue
            else:
                if flag:
                    sys.stderr.flush()
                    print("Data collecting, please wait...", file = sys.stderr)
                    flag = 0

                #t1 = time.time()
                #frame = preprocess_module(frame)
                #t2 = time.time()
                #print('total: ', t2 - t1)
                frame_crop = cv2.resize(frame[t:b,l:r],(151,151))
                queue_frame.put_nowait(frame_crop)
                queue_time.put_nowait(time.time())
            
        else:
            #print(ret, frame)
            face_detect = False
            print('Cam Failure', file = sys.stderr)
            on_going = False
            break




def Thread_Process():
    hr_previous = 75
    global on_going
    while on_going:
        if queue_frame.full() or queue_time.full():
        
            """汇总最近的150帧图片"""
            input_frame = np.array(queue_frame.queue)
            global fps
            """计算最近150帧图片平均帧率"""
            fps = 1 / np.mean(np.diff(np.array(list(queue_time.queue))))
            print('调用模型中... 当前帧率： ',fps, file = sys.stderr)
            

            input_residual = np.zeros([input_frame.shape[0] - 1, input_frame.shape[1], input_frame.shape[2], input_frame.shape[3]], dtype=np.int16)
            for i in range(input_residual.shape[0]):
                input_residual[i, :, :, :] = input_frame[i+1, :, :, :].astype(np.int16) - input_frame[i, :, :, :].astype(np.int16)
    
            input_residual = input_residual.transpose((3,0,1,2)).astype(np.float32)
            input_frame = input_frame.transpose((3,0,1,2)).astype(np.float32)


            input_residual = input_residual[np.newaxis, :]
            input_frame = input_frame[np.newaxis, :]
    

            t1 = time.time()    
            global attn_raw
            attn_raw = compiled_model([input_residual,input_frame])[output_layer]
            t2 = time.time()
            print("foward_time: ",t2 - t1, file = sys.stderr)
                   
            global wave_of_attn_raw
            wave_of_attn_raw = turn_map_into_waves(attn_raw)

            """注意hr_cal()函数的采样率不能用默认的30，而应该实时更新"""

            global hr_train
            global wave
            global lst_hr
            global hr
            global lst_timestamp
            global new_wave
            hr_train, altered_wave = hr_cal(wave_of_attn_raw.tolist()[0],sr = 8.5 if fps is None else max(8.5, fps))
            #wave = wave_of_attn_raw.tolist()[0]
            wave = altered_wave
            new_wave = True

            lst_hr.append(hr)
            now = datetime.now()  
            timestamp_str = now.strftime("%Y-%m-%d-%H-%M-%S")
            lst_timestamp.append(timestamp_str)

            hr = 0.5 * hr_previous + 0.5 * hr_train
            
            if abs(hr_previous - hr) > 10:
                if hr_previous > hr:
                    hr = hr_previous - min((hr_previous - hr) * 0.6, 8.01)
                else:
                    hr = hr_previous + min((hr - hr_previous) * 0.6, 8.00)
            
            hr = hr + 2
            
            hr_previous = hr
                
            print('当前心率： ',hr, file = sys.stderr)

        #else:
            #print('aaa')
            #attn_raw = None
            
            
class RedirectText(object):  
    def __init__(self, widget, tag="stdout"):  
        self.widget = widget  
        self.tag = tag  
  
    def write(self, text):  
        self.widget.config(state='normal')  
        self.widget.insert(tk.END, text, self.tag)  
        self.widget.see(tk.END)  # Scroll to the bottom  
        self.widget.config(state='disabled')  
  
    def flush(self):  
        self.widget.config(state='normal')  
        self.widget.delete('1.0', tk.END)  # 删除所有内容  
        self.widget.config(state='disabled')  


class GUI(tk.Frame):
    def __init__(self,master=None):
        super().__init__(master)
        self.master=master
        self.pack()
        
        self.icon = Image.open('./pause_icon.png')
        self.icon = ImageTk.PhotoImage(self.icon)

        self.folder = Image.open('./folder.png')
        self.folder = ImageTk.PhotoImage(self.folder)

        self.enable_delete = True

        self.createWidget1()
        #animation = FuncAnimation(self.fig_signals, self.update, interval=33, blit = True)
    
        
    def Start(self):
        global on_going, local_flag, local_file
        global queue_frame, queue_time
        if on_going == False:

            queue_frame.queue.clear()
            queue_time.queue.clear()

            usr_name = self.var_usr_name.get() 
            dir_path = os.path.join('./userdata', usr_name)  # 构建完整的目录路径  
   
            try:
                os.makedirs(dir_path)
            except OSError as e:
                pass
            
            on_going = True
            """开启人脸图像显示刷新线程"""
            self.process_refresh_image_handler = threading.Thread(target=self.process_refresh_image)
            self.process_refresh_image_handler.start()
            #self.process_refresh_waves_handler = threading.Thread(target=self.process_refresh_waves)
            #self.process_refresh_waves_handler.start()
        
            self.thread1 = threading.Thread(target=Thread_Sample)
            self.thread2 = threading.Thread(target=Thread_Process)
        
            self.thread1.start()
            self.thread2.start()        
    

    
    def process_refresh_image(self):
        global on_going
        i = 0
        self.animation = FuncAnimation(self.fig_signals, self.update, interval=33, blit = True)
        while on_going:
            global queue_frame
            self.style = ttk.Style()
            if queue_frame.qsize() <= 145:
                self.style.configure("TProgressbar", background = "red")  # 设置进度条颜色为蓝色
            else:
                self.style.configure("TProgressbar", background = "green")  # 设置进度条颜色为蓝色

            self.progress_bar = ttk.Progressbar(self.panel2, orient = "horizontal", style = "TProgressbar", length = 170, mode = "determinate", variable = self.progress)    
            #self.progress_bar.place(relx = 0.23, rely = 0.1)
    
            self.progress.set(queue_frame.qsize()*100//150)
            

            """显示人脸"""
            global current_frame 
            if current_frame is not None:
               current_frame = cv2.resize(current_frame, (400,320))
               current_from_to_display = cv2.cvtColor(current_frame,cv2.COLOR_RGB2BGR)
               current_from_to_display = Image.fromarray(current_from_to_display)
               current_from_to_display = ImageTk.PhotoImage(current_from_to_display)
               self.canvas_face.create_image(0,0,anchor = "nw", image=current_from_to_display)
               b = current_from_to_display
            

            global attn_raw, mymatrix
            if attn_raw is not None:
                #print(np.min(attn_raw), np.max(attn_raw))
                current_from_to_display1 = Image.fromarray((attn_raw[0,:,:] * 127.5 + 127.5).astype('uint8'))
                current_from_to_display1 = ImageTk.PhotoImage(current_from_to_display1)
                mymatrix = self.canvas_matrix.create_image(0,0,anchor = "nw", image=current_from_to_display1)
                c = current_from_to_display1
            


            """显示波形"""  
            global wave
            global new_wave
            global face_detect

            """显示帧率和心率"""
            global fps
            global hr
            if fps is not None:
                str_fps = "fps：" + format(fps,'.3f')
            else:
                str_fps = "fps: ???"
            
            if hr is not None:
                str_bpm = "bpm：" + format(hr,'.3f')
                if hr > 50 and hr < 95:
                    self.label_bpm.config(fg = 'green')
                else:
                    self.label_bpm.config(fg = 'red')
            else:
                str_bpm = "bpm：???"
                self.label_bpm.config(fg = 'black')
                
            self.text_fps.set(str_fps)
            self.text_bpm.set(str_bpm)


    
    # 更新函数，每一帧更新数据
    def update(self, frame):
        global x, y, wave, on_going, face_detect
        line, = self.ax.plot([],[],color = 'r')
        if frame % 110 == 0 or on_going == False:
            x = []; y = []; frame = 0
        if wave is not None and on_going is True and face_detect is True:
            x.append(frame%110+3)
            y.append(wave[frame%110+3])
            line.set_data(x, y)
            return line,
        else:
            wave = None
            return line,



    

    def createWidget1(self):
        
        self.TableCloth1 = tk.Frame(self.master,width = 1280, height = 800, bg="LightBlue")
        self.TableCloth1.pack(expand='yes')
        

        self.panel1 = tk.Canvas(self.TableCloth1, width = 1280-350, height = 800, bg = "White")
        self.panel1.place(x = 350, y = 0)


        # 加载右侧图片
        self.im = Image.open("./login_right.png")
        self.image_file = ImageTk.PhotoImage(self.im)
        self.image = self.panel1.create_image(465, 400 , image = self.image_file)
        self.panel1.image = self.image

        
        #加载左侧图片
        self.im2 = Image.open('./login_left.png')
        self.image_file2 = ImageTk.PhotoImage(self.im2)


        """login分屏"""
        self.login = tk.Canvas(self.TableCloth1, width = 350, height = 800)
        self.login.place(x = 0, y = 0)
        
        self.image2 = self.login.create_image(175,400, image = self.image_file2)
        self.login.image = self.image2


        """login中的用户名"""
        self.username = tk.Label(self.login,
           text='用户名',
           fg='#204a87',  # 文本颜色
           font=('Helvetica', 10, 'bold'),  # 字体、大小和样式
           bg='lightblue',  # 背景颜色
           borderwidth=2,  # 边框宽度
           relief='groove',  # 边框样式
           padx=4,  # 水平间距
           pady=2,  # 垂直间距
          )
        self.username.place(relx = 0.1, rely = 0.33)

        """login中的密码"""
        self.password = tk.Label(self.login,
           text='密   码',
           fg='#204a87',  # 文本颜色
           font=('Helvetica', 10, 'bold'),  # 字体、大小和样式
           bg='lightblue',  # 背景颜色
           borderwidth=2,  # 边框宽度
           relief='groove',  # 边框样式
           padx=4,  # 水平间距
           pady=2,  # 垂直间距
          )
        self.password.place(relx = 0.1, rely = 0.42)

        self.var_usr_name = tk.StringVar()  # 讲文本框的内容，定义为字符串类型
        self.var_usr_name.set('1')  # 设置默认值
        self.var_usr_pwd = tk.StringVar()
        

        # 第一个输入框-用来输入用户名的。
        # textvariable 获取文本框的内容
        self.entry_usr_name = tk.Entry(self.login, textvariable = self.var_usr_name)
        self.entry_usr_name.place(relx = 0.33, rely = 0.33)
        # 第二个输入框-用来输入密码的。
        self.entry_usr_pwd = tk.Entry(self.login, textvariable = self.var_usr_pwd, show='*')
        self.entry_usr_pwd.place(relx = 0.33, rely = 0.42)



        # 创建登录按钮，应用样式
        self.btn_login = tk.Button(self.login,
                       text='登录',
                       bg='lightblue',  # 设置按钮的背景颜色为浅蓝色
                       borderwidth=4,    # 设置边框的宽度
                       relief='raised',  # 设置边框为凸起效果
                       padx=10,          # 设置按钮内部的水平填充
                       pady=5,           # 设置按钮内部的垂直填充
                       font=('Helvetica', 12),  # 设置按钮上文本的字体和大小
                       command = self.usr_login
                       )
        self.btn_login.place(relx = 0.17, rely=0.6)  # 位置

        # 创建注册按钮，应用样式
        self.btn_sign_up = tk.Button(self.login,
                         text='注册',
                         bg='lightblue',  # 设置按钮的背景颜色为浅蓝色
                         borderwidth=4,    # 设置边框的宽度
                         relief='raised',  # 设置边框为凸起效果
                         padx=10,          # 设置按钮内部的水平填充
                         pady=5,           # 设置按钮内部的垂直填充
                         font=('Helvetica', 12),  # 设置按钮上文本的字体和大小
                         command = self.usr_sign_up
                         )
        self.btn_sign_up.place(relx = 0.58, rely=0.6)  # 位置



    def createWidget2(self): 
        #self.TableCloth1.destroy()
        self.TableCloth1.pack_forget()
        self.TableCloth2 = tk.Frame(self.master,width = 1280, height = 800, bg="LightBlue")
        self.TableCloth2.pack(expand='yes')

        self.place_history()
        self.place_statistics()

        self.enable_delete = True



    def place_history(self):
        self.history = tk.Canvas(self.TableCloth2, width = 350, height = 800, bg = "white")
        self.history.place(x = 0, y = 0)

        self.place_folder()
        """几个文件夹"""

        self.im3 = Image.open("./main_left.png")
        self.image_file3 = ImageTk.PhotoImage(self.im3)
        self.image3 = self.history.create_image(175, 400 , image = self.image_file3)
        self.history.image = self.image3
        

        """logout按钮"""
        self.button_logout = tk.Button(self.history, text="Log out",font=("Calibri",12,"bold","italic"),relief="groove",\
                                     width = 8,command=self.Logout, bg = "white")
        self.button_logout.place(relx=0.12,rely=0.65)


        """delete_all按钮"""
        self.button_delete_all = tk.Button(self.history, text="Delete all",font=("Calibri",12,"bold","italic"),relief="groove",\
                                     width = 8,command=self.Delete_all, bg = "white")
        self.button_delete_all.place(relx=0.55,rely=0.65)

        
        
        """创建滚动文本框"""
        self.text_widget = scrolledtext.ScrolledText(self.history, wrap=tk.WORD, width=50, height=20, font=("Calibri", 11,"italic"))  
        self.text_widget.place(relx = 0.0, rely = 0.7)
        if flag_redirect:
            sys.stderr = RedirectText(self.text_widget, "stderr")  
        print("Welcome to IntelVision for Heart!", file = sys.stderr)
        




    def place_statistics(self):
        try:
            eval(self.panel2)
        except Exception as e:
            self.panel2 = tk.Canvas(self.TableCloth2, width = 1280-350, height = 800, bg = "LightSkyBlue")
            self.panel2.place(x = 350, y = 0)

        self.im4 = Image.open("./main_right.png")
        self.image_file4 = ImageTk.PhotoImage(self.im4)
        self.image4 = self.panel2.create_image(465, 400 , image = self.image_file4)
        self.panel2.image = self.image4

        """人脸图像"""
        self.canvas_face = tk.Canvas(self.panel2, width = 400, height = 320, bg = "white")
        self.canvas_face.place(relx=0.52, rely=0.03)
        self.icon_image = self.canvas_face.create_image(200, 160, image = self.icon)
        self.canvas_face.image = self.icon_image

        """矩阵名称显示"""
        self.matrix_name = tk.Label(self.panel2, width = 15,text="模型输出波形矩阵")
        self.matrix_name.place(relx = 0.302, rely = 0.65)
        """矩阵"""
        self.canvas_matrix = tk.Canvas(self.panel2, width = 125, height = 125, bg = "white")
        self.canvas_matrix.place(relx=0.3, rely=0.68)
        """波形"""
        self.canvas_signals = tk.Canvas(self.panel2, width = 400, height = 300)
        self.canvas_signals.place(relx = 0.52, rely = 0.52)
        
        self.fig_signals = Figure(figsize=(5, 4), dpi=80)
        self.ax = self.fig_signals.add_subplot(111)
        self.ax.plot([])
        self.ax.set_xlim(0,120)
        self.ax.set_ylim(-2, 2)
        self.ax.set_xlabel("frame(s)")
        self.ax.set_ylabel("bvp signal intensity")

        self.panel_signals = FigureCanvasTkAgg(self.fig_signals, master = self.canvas_signals)
        self.panel_signals.draw()
        self.panel_signals.get_tk_widget().pack(anchor="center")
        
        
        """开始按钮"""
        self.im_button_start = Image.open("./button_start.png")
        self.im_button_start = ImageTk.PhotoImage(self.im_button_start)
        self.button_start = tk.Button(self.panel2,command=self.Start,relief = "raised", bg = 'lightblue', image = self.im_button_start)
        self.button_start.place(relx=0.03,rely=0.08)
        self.button_start.image = self.im_button_start
        

        """退出按钮"""
        self.im_button_exit = Image.open("./button_exit.png")
        self.im_button_exit = ImageTk.PhotoImage(self.im_button_exit)
        self.button_exit = tk.Button(self.panel2,command=self.Exit,relief = "raised", bg = 'lightblue', image = self.im_button_exit)
        self.button_exit.place(relx=0.03,rely=0.18)
        self.button_exit.image = self.im_button_exit
        
        """停止按钮"""
        self.im_button_cease = Image.open("./button_cease.png")
        self.im_button_cease = ImageTk.PhotoImage(self.im_button_cease)
        self.button_cease = tk.Button(self.panel2,command=self.Cease,relief = "raised", bg = "lightblue", image = self.im_button_cease)  
        self.button_cease.place(relx=0.03,rely=0.28)
        self.button_cease.image = self.im_button_cease

        
        """恢复按钮"""
        #self.im_button_resume = Image.open("/home/qh/Pictures/button_resume.png")
        #self.im_button_resume = ImageTk.PhotoImage(self.im_button_resume)
        #self.button_resume = tk.Button(self.panel2,command=self.Resume,relief = "raised", bg = "lightblue", image = self.im_button_resume)
        #self.button_resume.place(relx=0.03,rely=0.38)
        #self.button_resume.image = self.im_button_resume
        
        
        
        """显示fps"""
        self.text_fps = tk.StringVar()
        self.text_fps.set("fps：???")
        self.label_fps= tk.Label(self.panel2,font=("Calibri",15,"bold","italic"),fg="black", bg = "white", width = 10,textvariable=self.text_fps)
        self.label_fps.place(relx=0.23,rely=0.2)
        
        
        """显示heart rate"""
        self.text_bpm = tk.StringVar()
        self.text_bpm.set("bpm：???")
        self.label_bpm= tk.Label(self.panel2,font=("Calibri",15,"bold","italic"),fg="black", bg = "white", width = 10,textvariable=self.text_bpm)
        self.label_bpm.place(relx=0.23,rely=0.35)


        """文件上传按钮"""
        self.im_button_upload = Image.open("./button_upload.png")
        self.im_button_upload = ImageTk.PhotoImage(self.im_button_upload)
        self.button_upload = tk.Button(self.panel2,command=self.Upload,relief = "raised", bg = "lightblue", image = self.im_button_upload)
        self.button_upload.place(relx=0.038,rely=0.53)
        self.button_upload.image = self.im_button_upload

        """文件路径显示"""
        self.file_path = tk.Label(self.panel2, width = 35,text="No file uploaded")
        self.file_path.place(relx = 0.15, rely = 0.555)


        """文件删除按钮"""
        self.im_button_delete = Image.open("./button_delete.png")
        self.im_button_delete = ImageTk.PhotoImage(self.im_button_delete)
        self.button_delete = tk.Button(self.panel2,command=self.Delete,relief = "raised", bg = "lightblue", image = self.im_button_delete)
        self.button_delete.place(relx=0.46,rely=0.545)
        self.button_delete.image = self.im_button_delete



        """显示正在采样的进度条"""

        self.style = ttk.Style()
        self.style.configure("TProgressbar", background = "red")  # 设置进度条颜色为蓝色

        self.progress = tk.IntVar()
        self.progress_bar = ttk.Progressbar(self.panel2, orient = "horizontal", style = "TProgressbar", length = 170, mode = "determinate", variable = self.progress)
        self.progress_bar.place(relx = 0.23, rely = 0.1)
        #self.progress.set(queue_frame.qsize()*100//150)
        self.progress.set(0)


    def myfunc(self):
        self.canvas_signals = tk.Canvas(self.panel2, width = 400, height = 300)
        self.canvas_signals.place(relx = 0.52, rely = 0.52)

        self.fig_signals = Figure(figsize=(5, 4), dpi=80)
        self.ax = self.fig_signals.add_subplot(111)
        self.ax.plot([])
        self.ax.set_xlim(0,120)
        self.ax.set_ylim(-2, 2)
        self.ax.set_xlabel("frame(s)")
        self.ax.set_ylabel("bvp signal intensity")

        self.panel_signals = FigureCanvasTkAgg(self.fig_signals, master = self.canvas_signals)
        self.panel_signals.draw()
        self.panel_signals.get_tk_widget().pack(anchor="center")


    
    def createWidget3(self, original_filename):
        self.panel2.destroy()
        self.panel3 = tk.Frame(self.TableCloth2, width = 1280-350, height = 800, bg = "Khaki")
        self.panel3.place(x = 350, y = 0)

        """返回按钮"""
        self.button_return = tk.Button(self.panel3, text="Return", font=("Calibri",12,"bold","italic"),relief="groove",\
                                     width = 8,command=self.Return, bg = "white")
        self.button_return.place(relx=0.83,rely=0.88)


        """显示用户名"""
        usr_name = self.var_usr_name.get()
        self.text_username = tk.StringVar()
        self.text_username.set("用户名: " + usr_name)
        self.label_username= tk.Label(self.panel3,font=("Calibri",15,"bold","italic"),fg="black", bg = "Khaki", width = 20,textvariable=self.text_username)
        self.label_username.place(relx=0.02,rely=0.03)


        """显示年月日"""
        filename, __ = os.path.splitext(original_filename)
        filename = f"{filename[0:4]}年 {filename[5:7]}月 {filename[8:10]}日"
        self.text_date = tk.StringVar()
        self.text_date.set("采样日期: "+filename)
        self.label_date= tk.Label(self.panel3,font=("Calibri",15,"bold","italic"),fg="black", bg = "Khaki", width = 20,textvariable=self.text_date)
        self.label_date.place(relx=0.02,rely=0.07)



        """历史波形"""
        self.canvas_history_signal = tk.Canvas(self.panel3, width = 600, height = 450)
        self.canvas_history_signal.place(relx = 0.12, rely = 0.16)

        self.fig_history_signal = Figure(figsize=(6,4.5), dpi = 120)
        self.history_ax = self.fig_history_signal.add_subplot(111)

        self.panel_history_signal = FigureCanvasTkAgg(self.fig_history_signal, master = self.canvas_history_signal)
        self.panel_history_signal.draw()
        self.panel_history_signal.get_tk_widget().pack(anchor="center")


        usr_name = self.var_usr_name.get()
        dir_path = os.path.join('./userdata', usr_name)
        file_path = os.path.join(dir_path, original_filename)
        df = pd.read_csv(file_path)
        times = df['Time'].tolist()[1:]
        self.hrs = df['HR'].tolist()[1:]
        self.times_dt = [datetime.strptime(time, '%Y-%m-%d-%H-%M-%S') for time in times]


        self.history_ax.plot(self.times_dt, self.hrs, color = 'r', marker = 'o')
        xticks_to_show = [self.times_dt[0], self.times_dt[-1]]
        self.history_ax.set_xticks(xticks_to_show)

        xlabels = [time.strftime('%H:%M:%S') for time in xticks_to_show]
        self.history_ax.set_xticklabels(xlabels)


        self.vline, = self.history_ax.plot([self.times_dt[0], self.times_dt[0]],  self.history_ax.get_ylim(), color = 'blue', lw=1)
        self.annot = self.history_ax.annotate("", xy=(0,0), xytext=(-20,20),
                                             textcoords="offset points",
                                             bbox=dict(boxstyle="round", fc="w"),
                                             arrowprops=dict(arrowstyle="->"))
        self.annot.set_visible(False)
        self.cid = self.panel_history_signal.mpl_connect('motion_notify_event', self.on_move)



    def Upload(self):
        # 打开文件对话框，让用户选择一个视频文件  
        global local_file
        global on_going
        if on_going == False:
            local_file = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4")])  
            if local_file:
                # 显示所选文件的路径  
                global local_flag
                local_flag = True
                self.file_path.config(text = local_file)
                global cap2
                cap2 = cv2.VideoCapture(local_file)
    

    def Delete(self):
        global local_flag
        global local_file, on_going
        if local_flag:
            if on_going:
                tk.messagebox.showerror('错误', '视频文件正在被处理')
            else:
                local_file = None
                local_flag = False
                self.file_path.config(text = "No file uploaded")
        else:
            tk.messagebox.showerror('错误', '尚未上传本地文件')



    def on_move(self, event):  
        if event.inaxes == self.history_ax:
            # 获取鼠标当前位置（x值）  
            x = event.xdata  
            if x is not None:  
                # 更新竖线位
                min_index = min(range(len(self.times_dt)), key=lambda i: abs(self.history_ax.convert_xunits(self.times_dt[i]) - x))
                x_datetime = self.times_dt[min_index]  # 这就是我们要的 datetime 对象
                self.vline.set_data([x_datetime, x_datetime], self.history_ax.get_ylim())  
  
                y = self.hrs[min_index]  
  
                text = f"Time:{self.times_dt[min_index].strftime('%H:%M:%S')}\nHR:{y:.2f}"  
                self.annot.xy = (x_datetime, y)
                self.annot.set_text(text)  
                self.annot.set_visible(True)
                self.panel_history_signal.draw_idle()  
            else:  
                self.annot.set_visible(False)  




    def place_folder(self):
        self.history.destroy()
        self.history = tk.Canvas(self.TableCloth2, width = 350, height = 800, bg = "Azure")
        self.history.place(x = 0, y = 0)

        usr_name = self.var_usr_name.get()
        dir_path = os.path.join('./userdata', usr_name)
        
        if os.path.exists(dir_path):
            total_num = len(os.listdir(dir_path))
            if total_num > 0:
                lst_folder_bg = [0] * total_num
                lst_filename = [0] * total_num
                lst_filename_var = [0] * total_num
                lst_callback = [0] * total_num
                lst_callback2 = [0] * total_num
                for i, filename in enumerate(os.listdir(dir_path)):
                    original_filename = filename
                    filename, __ = os.path.splitext(filename)
                    filename = f"{filename[5:7]}-{filename[8:10]}-{filename[11:13]}:{filename[14:16]}:{filename[17:19]}"
                    lst_folder_bg[i] = tk.Canvas(self.history, width = 77, height = 64, bg = "Azure", highlightthickness=0)
                    lst_filename_var[i] = tk.StringVar(); lst_filename_var[i].set(filename)
                    lst_filename[i] = tk.Label(self.history, width = 15, bg = "Azure", \
                                                font=("Calibri", 8, "bold"), textvariable=lst_filename_var[i])
                    lst_folder_bg[i].place(relx = (i % 3) * 0.3 + 0.08, rely = (i // 3) * 0.15 + 0.02)
                    lst_filename[i].place(relx = (i % 3) * 0.3 + 0.045, rely = (i // 3) * 0.15 + 0.12)
                    folder_img = lst_folder_bg[i].create_image(38,32,image = self.folder)
                    lst_folder_bg[i].image = folder_img

                    """绑定回调函数"""
                    #lst_folder_bg[i].bind("<Double-1>", lambda event: self.display_history_data(event, filename))
                    lst_callback[i] = partial(self.display_history_data, original_filename)  
                    lst_folder_bg[i].bind("<Button-1>", lst_callback[i])
                    lst_callback2[i] = partial(self.ascertain_delete, original_filename)
                    lst_folder_bg[i].bind("<Button-3>", lst_callback2[i])
                
    
    
    def display_history_data(self, original_filename, event):
        self.enable_delete = False
        self.createWidget3(original_filename)


    def ascertain_delete(self, original_filename, event):
        if self.enable_delete:
            filename, __ = os.path.splitext(original_filename)
            filename = f"{filename[5:7]}-{filename[8:10]}-{filename[11:13]}:{filename[14:16]}:{filename[17:19]}"
            result = tk.messagebox.askyesno("确认删除", "确定删除文件 "+filename+" 吗？")
            if result:
                # 用户点击了“是”，执行删除操作
                self.delete_file(original_filename)


    def delete_file(self,original_filename):
        usr_name = self.var_usr_name.get()
        dir_path = os.path.join('./userdata', usr_name)
        file_name = os.path.join(dir_path, original_filename)
        try:
            os.remove(file_name)
        except Exception as e:
            pass

        self.place_history()



    def Delete_all(self):
        usr_name = self.var_usr_name.get()
        dir_path = os.path.join('./userdata', usr_name)

        for file in os.listdir(dir_path):
            try:
                os.remove(os.path.join(dir_path, file))
            except Exception as e:
                pass

        self.place_history()

        

    def usr_login(self):
        usr_name = self.var_usr_name.get()
        usr_pwd = self.var_usr_pwd.get()

        #self.createWidget2()
        #self.Start()
        try:
            with open('usrs_info.pickle', 'rb') as usr_file:
                usrs_info = pickle.load(usr_file)
            #usr_file = open('usrs_info.pickle', 'rb')
            #usrs_info = pickle.load(usr_file)
            
        except FileNotFoundError as e:
            with open('usrs_info.pickle', 'wb') as usr_file:
                usrs_info = {'admin': 'admin'}
                pickle.dump(usrs_info, usr_file)

        if usr_name in usrs_info:
            # if usr_pwd == usrs_info[usr_name]:
            #     tk.messagebox.showinfo(
            #         title='欢迎光临', message=usr_name + '： 请进入个人首页，查看最新资讯')
            if usr_pwd == usrs_info[usr_name]:
                tk.messagebox.showinfo(title='慧眼识心', message='欢迎用户'+usr_name + '： 准备进行心率检测')
                self.createWidget2()
            else:
                tk.messagebox.showinfo(message='错误提示：密码不对，请重试')
        else:
            is_sign_up = tk.messagebox.askyesno('提示', '你还没有注册，请先注册')
            #print(is_sign_up)
            if is_sign_up:
                self.usr_sign_up()




    def usr_sign_up(self):
        def sign_to_Mofan_Python():
            np = new_pwd.get()
            npf = new_pwd_confirm.get()
            nn = new_name.get()
            # 上面是获取数据，下面是查看一下是否重复注册过
            with open('usrs_info.pickle', 'rb') as usr_file:
                exist_usr_info = pickle.load(usr_file)
                if np != npf:
                    tk.messagebox.showerror('错误提示', '密码和确认密码必须一样')
                elif nn in exist_usr_info:
                    tk.messagebox.showerror('错误提示', '用户名早就注册了！')
                else:
                    exist_usr_info[nn] = np
                    with open('usrs_info.pickle', 'wb') as usr_file:
                        pickle.dump(exist_usr_info, usr_file)
                        tk.messagebox.showinfo('欢迎', '你已经成功注册了')
                        window_sign_up.destroy()

        # 点击注册之后，会弹出这个窗口界面。
        window_sign_up = tk.Toplevel(self.TableCloth1)
        window_sign_up.title('欢迎注册')
        window_sign_up.geometry('360x200')  # 中间是x，而不是*号

        # 用户名框--这里输入用户名框。
        new_name = tk.StringVar()
        new_name.set('username')  # 设置的是默认值
        # tk.Label(window_sign_up, text='用户名').place(x=10, y=10)
        label_username = tk.Label(window_sign_up,
                           text='用户名',
                           fg='#204a87',  # 文本颜色
                           font=('Helvetica', 12, 'bold'),  # 字体、大小和样式
                           bg='lightblue',  # 背景颜色
                           borderwidth=2,  # 边框宽度
                           relief='groove',  # 边框样式
                           padx=5,  # 水平间距
                           pady=2,  # 垂直间距
                          )
        
        # 将标签放置到窗口中
        label_username.place(x=10, y=10)
        entry_new_name = tk.Entry(window_sign_up, textvariable=new_name)
        entry_new_name.place(x=100, y=10)

        # 新密码框--这里输入注册时候的密码
        new_pwd = tk.StringVar()
        # tk.Label(window_sign_up, text='密  码').place(x=10, y=50)
        label_username = tk.Label(window_sign_up,
                           text='密码',
                           fg='#204a87',  # 文本颜色
                           font=('Helvetica', 12, 'bold'),  # 字体、大小和样式
                           bg='lightblue',  # 背景颜色
                           borderwidth=2,  # 边框宽度
                           relief='groove',  # 边框样式
                           padx=5,  # 水平间距
                           pady=2,  # 垂直间距
                          )

        # 将标签放置到窗口中
        label_username.place(x=10, y=50)
        entry_usr_pwd = tk.Entry(window_sign_up, textvariable=new_pwd, show='*')
        entry_usr_pwd.place(x=100, y=50)

        # 密码确认框
        new_pwd_confirm = tk.StringVar()
        # tk.Label(window_sign_up, text='确认密码').place(x=10, y=90)
        tk.Label(window_sign_up,
           text='确认密码',
           fg='#204a87',  # 文本颜色
           font=('Helvetica', 10, 'bold'),  # 字体、大小和样式
           bg='lightblue',  # 背景颜色
           borderwidth=2,  # 边框宽度
           relief='groove',  # 边框样式
           padx=4,  # 水平间距
           pady=2,  # 垂直间距
          ).place(x=10, y=90)
        entry_usr_pwd_confirm = tk.Entry(
            window_sign_up, textvariable=new_pwd_confirm, show='*')
        entry_usr_pwd_confirm.place(x=100, y=90)

        btn_confirm_sign_up = tk.Button(
            window_sign_up, text=' 注  册 ', command=sign_to_Mofan_Python)
        btn_confirm_sign_up.place(x=120, y=130)




    
    def Return(self):
        self.panel3.destroy()
        self.place_statistics()
        self.enable_delete = True


    def Logout(self):
        #暂停
        global on_going, local_flag, local_file
        on_going = False
        local_flag = False
        local_file = None
        
        self.TableCloth2.pack_forget()
        self.TableCloth1.pack()



    def Reset(self):
        pass
            
    
    def Cease(self):
        global on_going
        global lst_hr
        global lst_timestamp
        on_going = False
        #self.canvas_face.create_image(0,0,anchor = "nw", image=self.icon)
        #self.canvas_face.image = self.icon
        
        usr_name_ = self.var_usr_name.get()
        dir_path_ = os.path.join('./userdata', usr_name_)  # 构建完整的目录路径

        """创建用户主目录"""
        try:
            os.makedirs(dir_path_)
        except OSError as e:
            pass

        """创建用户文件"""
        if len(lst_hr) < 2:
            tk.messagebox.showerror('错误提示',' 测量时间过短，不予记录!')
        else:
            file_path_ = os.path.join(dir_path_, lst_timestamp[0]+'.csv')
            with open(file_path_, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(['HR', 'Time'])
                for a, b in zip(lst_hr, lst_timestamp):
                    writer.writerow([a, b])
            tk.messagebox.showinfo(message = '数据保存成功!')
            self.place_history()
        
        global queue_frame, queue_time
        queue_frame.queue.clear()
        queue_time.queue.clear()

        global wave
        wave = None
        lst_hr = []
        lst_timestamp = []
        
        global fps, hr, attn_raw
        fps = None; hr = None; attn_raw = None
        self.text_fps.set("fps: ???")
        self.text_bpm.set("bpm: ???")
        global mymatrix
        self.canvas_matrix.delete(mymatrix)
        self.progress.set(0)

        self.canvas_signals.destroy()
        self.myfunc()

        self.canvas_signals.destroy()
        self.myfunc()

    
    
    def Resume(self):
        global on_going
        on_going = True
        self.Start()
    
    def Exit(self):
        global on_going
        on_going = False
        sys.exit()
        root.destroy()
        # cap1.close()

if __name__ == '__main__':
    root = tk.Tk()
    root.title("GUI")
    app = GUI(master=root)
    #app.Start()
    root.mainloop()   
            
