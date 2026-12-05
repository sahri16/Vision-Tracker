import argparse
from ultralytics import YOLO
p=argparse.ArgumentParser(); p.add_argument('--data',default='coco8.yaml'); p.add_argument('--model',default='yolo11n.pt'); p.add_argument('--device',default='cpu'); a=p.parse_args()
m=YOLO(a.model).val(data=a.data,device=a.device,plots=True)
print(dict(m.results_dict))
