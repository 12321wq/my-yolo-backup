# YOLOv5 🚀 by Ultralytics, AGPL-3.0 license
"""
Run YOLOv5 classification inference on images, videos, directories, globs, YouTube, webcam, streams, etc.

Usage - sources:
    $ python classify/predict.py --weights yolov5s-cls.pt --source 0                               # webcam
                                                                   img.jpg                         # image
                                                                   vid.mp4                         # video
                                                                   screen                          # screenshot
                                                                   path/                           # directory
                                                                   list.txt                        # list of images
                                                                   list.streams                    # list of streams
                                                                   'path/*.jpg'                    # glob
                                                                   'https://youtu.be/LNwODJXcvt4'  # YouTube
                                                                   'rtsp://example.com/media.mp4'  # RTSP, RTMP, HTTP stream

Usage - formats:
    $ python classify/predict.py --weights yolov5s-cls.pt                 # PyTorch
                                           yolov5s-cls.torchscript        # TorchScript
                                           yolov5s-cls.onnx               # ONNX Runtime or OpenCV DNN with --dnn
                                           yolov5s-cls_openvino_model     # OpenVINO
                                           yolov5s-cls.engine             # TensorRT
                                           yolov5s-cls.mlmodel            # CoreML (macOS-only)
                                           yolov5s-cls_saved_model        # TensorFlow SavedModel
                                           yolov5s-cls.pb                 # TensorFlow GraphDef
                                           yolov5s-cls.tflite             # TensorFlow Lite
                                           yolov5s-cls_edgetpu.tflite     # TensorFlow Edge TPU
                                           yolov5s-cls_paddle_model       # PaddlePaddle
"""
# 不将预测结果保存在本地的版本
import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import cv2

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))

from models.common import DetectMultiBackend
from utils.augmentations import classify_transforms
from utils.dataloaders import IMG_FORMATS, VID_FORMATS, LoadImages, LoadScreenshots, LoadStreams
from utils.general import (
    check_file,
    check_img_size,
    check_requirements,
    print_args,
)
from utils.torch_utils import select_device, smart_inference_mode


@smart_inference_mode()
def run(
        weights=ROOT / "yolov5s-cls.pt",
        source=ROOT / "data/images",
        data=ROOT / "data/coco128.yaml",
        imgsz=(224, 224),
        device="",
        half=False,
        dnn=False,
        vid_stride=1,
):
    source = str(source)
    is_file = Path(source).suffix[1:] in (IMG_FORMATS + VID_FORMATS)
    is_url = source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
    webcam = source.isnumeric() or source.endswith(".streams") or (is_url and not is_file)
    screenshot = source.lower().startswith("screen")
    if is_url and is_file:
        source = check_file(source)

    # 加载模型
    device = select_device(device)
    model = DetectMultiBackend(weights, device=device, dnn=dnn, data=data, fp16=half)
    stride, names, pt = model.stride, model.names, model.pt
    imgsz = check_img_size(imgsz, s=stride)

    # Dataloader
    # bs = 1  # batch_size
    if webcam:
        dataset = LoadStreams(source, img_size=imgsz, transforms=classify_transforms(imgsz[0]), vid_stride=vid_stride)
        bs = len(dataset)
    elif screenshot:
        dataset = LoadScreenshots(source, img_size=imgsz, stride=stride, auto=pt)
    else:
        dataset = LoadImages(source, img_size=imgsz, transforms=classify_transforms(imgsz[0]), vid_stride=vid_stride)

    # 进行推测
    model.warmup(imgsz=(1 if pt else bs, 3, *imgsz))
    jx_highest_labels_list = []  # 存储jx对应的图片路径
    jx_highest_probs = []
    jf_highest_labels_list = []  # 存储jf对应的图片路径
    jf_highest_probs = []
    jd_highest_labels_list = []  # 存储jd对应的图片路径
    jd_highest_probs = []
    dk_highest_labels_list = []  # 存储dk对应的图片路径
    dk_highest_probs = []

    for path, im, im0s, vid_cap, s in dataset:
        im = torch.Tensor(im).to(model.device)
        im = im.half() if model.fp16 else im.float()
        if len(im.shape) == 3:
            im = im[None]

        # 推测
        results = model(im)
        pred = F.softmax(results, dim=1)

        for i, prob in enumerate(pred):
            highest_label_index = torch.argmax(prob).item()  # 获取概率最高的标签索引
            highest_label_name = names[highest_label_index]  # 获取概率最高的标签名
            highest_probability = prob[highest_label_index].item()  # 获取概率最高的标签对应的概率值
            # 加载原始图片
            img = cv2.imread(path)
            # 在图片上绘制标签和概率
            label_text = f"{highest_label_name}: {highest_probability:.2f}"
            cv2.putText(img, label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if highest_label_name == "jx" and highest_probability > 0.7:
                update_highest_labels_list(img, highest_probability, jx_highest_labels_list, jx_highest_probs)
            elif highest_label_name == "jf" and highest_probability > 0.7:
                update_highest_labels_list(img, highest_probability, jf_highest_labels_list, jf_highest_probs)
            elif highest_label_name == "jd" and highest_probability > 0.7:
                update_highest_labels_list(img, highest_probability, jd_highest_labels_list, jd_highest_probs)
            elif highest_label_name == "dk" and highest_probability > 0.7:
                update_highest_labels_list(img, highest_probability, dk_highest_labels_list, dk_highest_probs)

    return jx_highest_labels_list, jf_highest_labels_list, jd_highest_labels_list, dk_highest_labels_list


def update_highest_labels_list(img, highest_probability, highest_labels_list, highest_probs, max_count=5):
    if not highest_probs:
        highest_probs.append(highest_probability)
        highest_labels_list.append(img)
        return
    # 如果概率最高的标签数小于5个 或者 当前图片的概率高于最小概率中的最小值
    if len(highest_labels_list) < max_count or highest_probability > min(highest_probs):
        # 如果概率最高的标签数已经达到5个，移除概率最小的图片及其对应概率
        if len(highest_labels_list) == max_count:
            min_prob_index = highest_probs.index(min(highest_probs))
            highest_labels_list.pop(min_prob_index)
            highest_probs.pop(min_prob_index)
        highest_labels_list.append(img)
        highest_probs.append(highest_probability)


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", nargs="+", type=str, default=ROOT / "runs\\train-cls\\exp6\\weights\\best.pt",
                        help="model path(s)")
    parser.add_argument("--source", type=str, default=ROOT / "data/images", help="file/dir/URL/glob/screen/0(webcam)")
    parser.add_argument("--data", type=str, default=ROOT / "data/coco128.yaml", help="(optional) dataset.yaml path")
    parser.add_argument("--imgsz", "--img", "--img-size", nargs="+", type=int, default=[224], help="inference size h,w")
    parser.add_argument("--device", default="", help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--half", action="store_true", help="use FP16 half-precision inference")
    parser.add_argument("--dnn", action="store_true", help="use OpenCV DNN for ONNX inference")
    parser.add_argument("--vid-stride", type=int, default=1, help="video frame-rate stride")
    opt = parser.parse_args()
    opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1
    print_args(vars(opt))
    return opt


def main(opt):
    check_requirements(ROOT / "requirements.txt", exclude=("tensorboard", "thop"))
    return run(**vars(opt))


if __name__ == "__main__":
    opt = parse_opt()
    jx_imgs, jf_imgs, jd_imgs, dk_imgs = main(opt)

    # 简单打印一下结果数量，确认跑通
    print("jx 高置信度图片数量:", len(jx_imgs))
    print("jf 高置信度图片数量:", len(jf_imgs))
    print("jd 高置信度图片数量:", len(jd_imgs))
    print("dk 高置信度图片数量:", len(dk_imgs))
