"""Project local ground points onto a front camera and read Cityscapes semantics."""
import cv2
import numpy as np
import onnxruntime as ort


MODEL_SHA256 = "142427caa45a47d57d5bd23b62c3bfc852fa7df0c6c2291c5ef34f581fa406bf"


def ground_pixels(calibration, xy, shape):
    points = np.column_stack((xy,np.zeros(len(xy))))
    local = (points-calibration["sensor2lidar_translation"]) @ np.linalg.inv(calibration["sensor2lidar_rotation"]).T
    projection = local @ calibration["cam_intrinsic"].T
    uv = projection[:,:2] / np.maximum(1e-6,local[:,2:])
    h,w = shape[:2]
    visible = (local[:,2]>0) & (uv[:,0]>8) & (uv[:,0]<w-9) & (uv[:,1]>8) & (uv[:,1]<h-9)
    return visible,uv[visible]


class RoadSemantics:
    def __init__(self, model_path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path),sess_options=opts,providers=["CPUExecutionProvider"])

    def logits(self, rgb):
        img = cv2.resize(rgb, (512,288), interpolation=cv2.INTER_AREA).astype(np.float32)/255.
        img -= np.array([.485,.456,.406],dtype=np.float32)
        img /= np.array([.229,.224,.225],dtype=np.float32)
        return self.session.run(["logits"],{"pixel_values":np.ascontiguousarray(img.transpose(2,0,1)[None])})[0][0]

    @staticmethod
    def features(logits, shape, calibration, xy):
        visible,uv = ground_pixels(calibration,xy,shape)
        h,w = shape[:2]
        _,height,width = logits.shape
        u,v = np.floor(uv * [width/w,height/h]).astype(int).T
        x = logits[:,v,u].T
        probabilities = np.exp(x - x.max(axis=1,keepdims=True))
        probabilities /= probabilities.sum(axis=1,keepdims=True)
        return visible,np.column_stack((xy[visible],probabilities))
