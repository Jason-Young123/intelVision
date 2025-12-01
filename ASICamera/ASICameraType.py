from ctypes import *

class ASI_CAMERA_INFO(Structure):
    _fields_ = [('Name',c_char*64),
                ('CameraID',c_int),
                ('MaxHeight',c_long),
                ('MaxWidth',c_long),
                ('IsColorCam',c_int),
                ('BayerPattern',c_int),
                ('SupportedBins',c_int*16),
                ('SupportedVideoFormat',c_int*8),
                ('PixelSize',c_double),
                ('MechanicalShutter',c_int),
                ('ST4Port',c_int),
                ('IsCoolerCam',c_int),
                ('IsUSB3Host',c_int),
                ('IsUSB3Camera',c_int),
                ('ElecPerADU',c_float),
                ('BitDepth',c_int),
                ('Unused',c_char*20)]

class ASI_CONTROL_CAPS(Structure):
    _fields_ = [('Name',c_char*64),
                ('描述',c_char*128),
                ('MaxValue',c_long),
                ('MinValue',c_long),
                ('DefaultValue',c_long),
                ('IsAutoSupported',c_int),
                ('IsWritable',c_int),
                ('ControlType',c_int),
                ('Unused',c_char*32)]
            
class ASI_ID(Structure):
    _fields_ = [('id',c_ubyte*8)]

class ASI_SUPPORTED_MODE(Structure):
    _fields_ = [('SupportedCameraMode',c_int*16)]